"""Test-time pose alignment on ExTalkBody (Section 6 of the paper).

The avatar is fixed. For every frame, the SMFLIX parameters are optimized so that the rendered avatar matches the
ground-truth frame, starting from the annotation (body stage) or from the body-stage result (head stage). Frames are
independent of each other. The aligned frames are written as a video, which evaluate.py reads.

    loss = 0.8 L1 + 0.2 (1 - SSIM) + 1.0 LPIPS + |alpha - mask|, inside the box of the stage. The rendered person is
           composited over the ground-truth frame, so pixels outside the person contribute no image loss.
"""
import json
import os
import os.path as osp
import shutil
import subprocess
import sys
from fractions import Fraction

import cv2
import numpy as np
import torch
from tqdm import tqdm

REPO = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
os.chdir(osp.join(REPO, 'avatar', 'main'))  # the avatar code uses paths relative to avatar/main
sys.path.insert(0, os.getcwd())
from config import cfg  # noqa: E402
from base import Tester  # noqa: E402
from nets.loss import LPIPS, SSIM  # noqa: E402
from pytorch3d.transforms import (axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_quaternion,  # noqa: E402
                                  matrix_to_rotation_6d, rotation_6d_to_matrix)
from utils.smflix import smflix  # noqa: E402

# ---------------------------------------------------------------- settings ----------------------------------------------------------------
PARAM_KEYS = ['root_pose', 'body_pose', 'lhand_pose', 'rhand_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'expr', 'eyelid', 'trans']
STAGES = {
    # body: every parameter, loss in the person box
    'body': {'keys': PARAM_KEYS, 'joints': [], 'box': 'person_bbox_xywh'},
    # head: global pose, the Neck and Head joints of body_pose and the face parameters, loss in the head box
    'head': {'keys': ['root_pose', 'trans', 'jaw_pose', 'leye_pose', 'reye_pose', 'expr', 'eyelid'], 'joints': ['Neck', 'Head'],
             'box': 'head_bbox_xywh'},
}
STEPS = 40          # Adam steps per frame
LR = 1e-3           # hand poses use LR / 10
LR_DROP_STEP = 28   # from this step on, every learning rate is divided by 10
TEST_EPOCH = 4      # snapshot_4.pth

to_6d = lambda aa: matrix_to_rotation_6d(axis_angle_to_matrix(aa.reshape(-1, 3)))
to_aa = lambda r6: matrix_to_axis_angle(rotation_6d_to_matrix(r6))
to_uint8 = lambda x: (x.clamp(0, 1) * 255).round().byte().cpu().numpy()


# ---------------------------------------------------------------- avatar ----------------------------------------------------------------
class Avatar:
    """A trained avatar, posed and rendered as the Avatar of avatar/main/viewer.py (refined geometry), with gradients
    to the frame parameters."""

    def __init__(self, clip_id, avatar_dir):
        cfg.result_dir, cfg.log_dir = osp.join(cfg.output_dir, 'result'), osp.join(cfg.output_dir, 'log')
        cfg.set_args(clip_id, model_dir=avatar_dir)
        cfg.head_no_pose_offset = True  # no pose-dependent offset on the head, as viewer.py
        tester = Tester(TEST_EPOCH)
        smflix.set_id_info(None, None, None, None)  # identity and textures come from the checkpoint
        smflix.set_texture(None, None, None)
        tester._make_model()
        model = tester.model.module
        for p in model.parameters():
            p.requires_grad_(False)
        self.persona, self.renderer = model.persona, model.gaussian_renderer
        p, n = self.persona, smflix.vertex_num_upsampled
        with torch.no_grad():  # identity-only terms
            vert_neutral_pose, _ = p.get_neutral_pose_human(jaw_zero_pose=True, use_id_info=True)
            self.joint_zero_pose = p.get_zero_pose_human()
            self.scale = torch.exp(p.scale).repeat(1, 3)
            self.mean_3d = vert_neutral_pose + p.mean_offset
            self.tri_feat = p.extract_tri_feature()
            self.joint_idxs = torch.argmax(p.get_skinning_weight(self.mean_3d, self.scale), 1)
            self.rotation = matrix_to_quaternion(torch.eye(3).cuda()[None].repeat(n, 1, 1))
            self.opacity = torch.ones((n, 1)).cuda()
            self.rgb = torch.sigmoid(p.rgb)
        self.black = torch.zeros(3).cuda()

    def render(self, param, cam_param, size, bg=None):
        """-> (image over bg [3, H, W] (black if None), opacity [1, H, W])"""
        p, n = self.persona, smflix.vertex_num_upsampled
        offset = p.get_mean_offset_offset(self.tri_feat, param, self.joint_idxs)
        offset = offset + (param['expr'][None, None] * p.expr_dirs).sum(2) + (param['eyelid'][None, None] * p.eyeliddirs).sum(2)
        mean_3d = self.mean_3d + offset
        joint_mat = p.get_transform_mat_joint(self.joint_zero_pose, param, jaw_zero_pose=True).view(smflix.joint['num'], 16)
        mean_3d = p.lbs(mean_3d, torch.matmul(p.get_skinning_weight(mean_3d, self.scale), joint_mat).view(n, 4, 4))
        asset = {'mean_3d': mean_3d, 'opacity': self.opacity, 'scale': self.scale, 'rotation': self.rotation}
        img = self.renderer({**asset, 'rgb': self.rgb}, size, cam_param, bg=self.black if bg is None else bg)['img']
        alpha = self.renderer({**asset, 'rgb': torch.ones_like(self.rgb)}, size, cam_param, bg=self.black)['img'][:1]
        return img, alpha


# ---------------------------------------------------------------- one frame ----------------------------------------------------------------
def fit_frame(avatar, param0, cam_param, size, img_gt, mask_gt, box, stage, ssim, lpips):
    """img_gt [3, H, W] in 0..1, mask_gt [1, H, W] in {0, 1}, box (x1, y1, x2, y2).
    -> (aligned parameters, {'loss', 'iou'} before the first step, the same after the last step)"""
    x1, y1, x2, y2 = box
    img_gt, mask_gt = img_gt[:, y1:y2, x1:x2], mask_gt[:, y1:y2, x1:x2]
    joint_idx = [smflix.joint['name'].index(j) - 1 for j in stage['joints']]  # body_pose has no root joint

    # the optimized variables: rotations as 6D, a subset of the body_pose joints as 'joints'
    var = {k: (to_6d(param0[k]) if 'pose' in k else param0[k].clone()).requires_grad_() for k in stage['keys']}
    if joint_idx:
        var['joints'] = to_6d(param0['body_pose'].view(-1, 3)[joint_idx]).requires_grad_()
    optimizer = torch.optim.Adam([{'params': [v], 'lr': LR / 10 if 'hand' in k else LR} for k, v in var.items()], eps=1e-15)

    def current():
        param = dict(param0)
        for k, v in var.items():
            if k == 'joints':
                body_pose = param0['body_pose'].view(-1, 3).clone()
                body_pose[joint_idx] = to_aa(v)
                param['body_pose'] = body_pose.view(-1)
            else:
                param[k] = to_aa(v).view(-1) if 'pose' in k else v
        return param

    def forward():
        img, alpha = avatar.render(current(), cam_param, size)
        img, alpha = img[:, y1:y2, x1:x2], alpha[:, y1:y2, x1:x2]
        img = (img + img_gt * (1 - alpha))[None]  # the ground truth outside the rendered person
        loss = 0.8 * torch.abs(img - img_gt[None]).mean() + 0.2 * (1 - ssim(img, img_gt[None])).mean() \
            + lpips(img, img_gt[None]).mean() + torch.abs(alpha - mask_gt).mean()
        fg, gt = alpha.detach() > 0.5, mask_gt > 0.5
        return loss, {'loss': float(loss.detach()), 'iou': float((fg & gt).sum()) / max(float((fg | gt).sum()), 1.0)}

    for step in range(1, STEPS + 1):
        if step == LR_DROP_STEP:
            for group in optimizer.param_groups:
                group['lr'] /= 10
        optimizer.zero_grad()
        loss, state = forward()
        if step == 1:
            start = state
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return {k: v.detach() for k, v in current().items()}, start, forward()[1]


# ---------------------------------------------------------------- one clip ----------------------------------------------------------------
def open_writer(path, width, height, fps, pix_fmt):
    exe = shutil.which('ffmpeg')
    if exe is None:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', pix_fmt, '-s', '%dx%d' % (width, height), '-r', fps, '-i', '-',
           '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def fit_clip(dataset, avatar_dir, clip_id, stage_name, out_dir, start_dir=None, max_frames=None):
    """Aligns every frame of a clip and writes, in out_dir:
        pred.mp4, pred_mask.mp4   the aligned avatar over gray, and its opacity
        frames/<k>.json           the parameters and the loss / IoU of frame k. A frame that has one is not aligned
                                  again, so an interrupted run continues
        params.npz, log.json      the parameters of all frames, and their loss / IoU
    start_dir: the out_dir of the stage to start from (head stage: the body stage). None: the annotation."""
    stage = STAGES[stage_name]
    ann_dir = osp.join(dataset, 'annotations', clip_id)
    ann, boxes = np.load(osp.join(ann_dir, 'smflix_params.npz')), np.load(osp.join(ann_dir, 'regions.npz'))[stage['box']]
    captures = [cv2.VideoCapture(osp.join(dataset, 'videos', clip_id + '.mp4')), cv2.VideoCapture(osp.join(ann_dir, 'mask.mp4'))]
    assert all(c.isOpened() for c in captures), 'Cannot open the video or the mask of ' + clip_id
    width, height = int(captures[0].get(cv2.CAP_PROP_FRAME_WIDTH)), int(captures[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = str(Fraction(captures[0].get(cv2.CAP_PROP_FPS)).limit_denominator(1001))
    num = len(boxes) if max_frames is None else min(len(boxes), max_frames)
    log_path = osp.join(out_dir, 'log.json')
    if osp.isfile(log_path) and osp.isfile(osp.join(out_dir, 'pred.mp4')):
        with open(log_path) as f:
            if len(json.load(f)['frames']) == num:
                return  # done
    os.makedirs(osp.join(out_dir, 'frames'), exist_ok=True)

    avatar = Avatar(clip_id, avatar_dir)
    ssim, lpips = SSIM(), LPIPS()
    gray = torch.full((3,), 0.5).cuda()
    load = lambda values: {k: torch.as_tensor(np.asarray(values[k]), dtype=torch.float32).cuda().view(-1) for k in PARAM_KEYS}
    tmp = osp.join(out_dir, 'pred_tmp.mp4'), osp.join(out_dir, 'pred_mask_tmp.mp4')  # renamed when complete
    writers = open_writer(tmp[0], width, height, fps, 'rgb24'), open_writer(tmp[1], width, height, fps, 'gray')
    records = []
    for k in tqdm(range(num), desc='%s %s' % (stage_name, clip_id)):
        (ok, img), (ok2, mask) = captures[0].read(), captures[1].read()  # read in order: seeking is not exact
        assert ok and ok2, '%s: no frame %d in the video or the mask' % (clip_id, k)
        cam_param = {'R': torch.eye(3).cuda(), 't': torch.zeros(3).cuda(),
                     'focal': torch.as_tensor(ann['focal'][k]).float().cuda(), 'princpt': torch.as_tensor(ann['princpt'][k]).float().cuda()}
        frame_path = osp.join(out_dir, 'frames', '%d.json' % k)
        if osp.isfile(frame_path):
            with open(frame_path) as f:
                record = json.load(f)
            param = load(record['param'])
        else:
            if start_dir is None:
                param0 = load({key: ann[key][k] for key in PARAM_KEYS})
            else:
                with open(osp.join(start_dir, 'frames', '%d.json' % k)) as f:
                    param0 = load(json.load(f)['param'])
            param0['expr'] = param0['expr'][:smflix.expr_param_dim]
            x, y, w, h = boxes[k]
            box = max(round(x), 0), max(round(y), 0), min(round(x + w), width), min(round(y + h), height)
            img_gt = torch.as_tensor(img[:, :, ::-1].copy()).cuda().permute(2, 0, 1).float() / 255
            mask_gt = torch.as_tensor(mask[:, :, 0] >= 128).cuda().float()[None]
            param, start, final = fit_frame(avatar, param0, cam_param, (height, width), img_gt, mask_gt, box, stage, ssim, lpips)
            record = {'frame': k, 'start': start, 'final': final, 'param': {key: v.tolist() for key, v in param.items()}}
            with open(frame_path + '.tmp', 'w') as f:
                json.dump(record, f)
            os.replace(frame_path + '.tmp', frame_path)
        records.append(record)
        with torch.no_grad():
            rgb, alpha = avatar.render(param, cam_param, (height, width), gray)
        writers[0].stdin.write(np.ascontiguousarray(to_uint8(rgb).transpose(1, 2, 0)).tobytes())
        writers[1].stdin.write(np.ascontiguousarray(to_uint8(alpha[0])).tobytes())
    for capture in captures:
        capture.release()
    for writer, path in zip(writers, tmp):
        writer.stdin.close()
        assert writer.wait() == 0, 'ffmpeg failed on ' + path
        os.replace(path, path.replace('_tmp', ''))
    np.savez(osp.join(out_dir, 'params.npz'), **{key: np.asarray([r['param'][key] for r in records], dtype=np.float32) for key in PARAM_KEYS})
    with open(log_path, 'w') as f:
        json.dump({'clip_id': clip_id, 'stage': stage_name, 'frames': [{key: r[key] for key in ('frame', 'start', 'final')} for r in records]}, f, indent=1)
    del avatar
    torch.cuda.empty_cache()
