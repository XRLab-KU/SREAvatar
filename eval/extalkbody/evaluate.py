"""FG / UFG metrics and IoU of the aligned videos (fit.py), and the tables of the paper.

    body stage   whole image                         -> full-body table
    head stage   head box                            -> head table
                 head box, facial-state frames only  -> eye-state and mouth-state tables (UFG)

Frame 0 is the input of the avatar and is not evaluated. A value is the mean over the frames of a clip, then the mean
over the clips; +- is the sample standard deviation over the clips.
"""
import csv
import json
import os.path as osp
import sys

import cv2
import numpy as np
import torch
from torchmetrics import PeakSignalNoiseRatio
from torchmetrics.functional.image.utils import _gaussian_kernel_2d
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from tqdm import tqdm

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..'))  # eval/
from metric_fg import FG  # noqa: E402
from metric_ufg import UFG  # noqa: E402

METRICS = ['psnr', 'ssim', 'lpips', 'gmsm']
STATES = ['eye_closed', 'eye_open', 'lip_closed', 'lip_open']
# the Ours rows of the paper (Tables 7-10), for comparison when all 16 clips are evaluated
PAPER = {'body': {'iou': 0.942, 'fg': [20.13, 0.569, 0.302, 0.840], 'ufg': [19.39, 0.553, 0.317, 0.823]},
         'head': {'iou': 0.945, 'fg': [21.45, 0.637, 0.112, 0.872], 'ufg': [20.45, 0.620, 0.122, 0.856]},
         'eye_closed': [20.31, 0.610, 0.127, 0.850], 'eye_open': [20.59, 0.616, 0.124, 0.855],
         'lip_closed': [20.44, 0.619, 0.120, 0.856], 'lip_open': [20.01, 0.594, 0.132, 0.844]}


def evaluate_clip(dataset, clip_id, stage, pred_dir):
    """-> {'iou': mean IoU after the alignment, 'frames': {k: {'fg': [4], 'ufg': [4]}}}, cached in pred_dir/metrics.json.
    A metric is None when its region has no pixel."""
    save_path = osp.join(pred_dir, 'metrics.json')
    if osp.isfile(save_path) and osp.getmtime(save_path) >= osp.getmtime(osp.join(pred_dir, 'pred.mp4')):
        with open(save_path) as f:
            return json.load(f)
    psnr = PeakSignalNoiseRatio(data_range=1).cuda()
    lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex').cuda()
    kernel = _gaussian_kernel_2d(3, [11, 11], [1.5, 1.5], torch.float64, 'cuda')
    fg, ufg = FG(psnr, lpips, kernel), UFG(psnr, lpips, kernel)

    ann_dir = osp.join(dataset, 'annotations', clip_id)
    head_box = np.load(osp.join(ann_dir, 'regions.npz'))['head_bbox_xywh']
    paths = [osp.join(pred_dir, 'pred.mp4'), osp.join(pred_dir, 'pred_mask.mp4'), osp.join(dataset, 'videos', clip_id + '.mp4'), osp.join(ann_dir, 'mask.mp4')]
    captures = [cv2.VideoCapture(p) for p in paths]
    num = int(captures[0].get(cv2.CAP_PROP_FRAME_COUNT))
    frames = {}
    for k in tqdm(range(num), desc='eval %s %s' % (stage, clip_id)):
        imgs = [c.read()[1] for c in captures]  # read in order: seeking is not exact
        assert all(x is not None for x in imgs), '%s: no frame %d in %s' % (clip_id, k, paths)
        if k == 0:
            continue
        if stage == 'head':  # the head box, cropped without resize
            x, y, w, h = head_box[k]
            height, width = imgs[0].shape[:2]
            imgs = [img[max(round(y), 0):min(round(y + h), height), max(round(x), 0):min(round(x + w), width)] for img in imgs]
        pred, pred_mask, gt, gt_mask = imgs[0], cv2.cvtColor(imgs[1], cv2.COLOR_BGR2GRAY), imgs[2], cv2.cvtColor(imgs[3], cv2.COLOR_BGR2GRAY)
        values = {'fg': fg(pred, gt, gt_mask, METRICS), 'ufg': ufg(pred, gt, gt_mask, pred_mask, METRICS)}
        frames[k] = {kind: None if v is None else [v['%s_%s' % (kind, m)] for m in METRICS] for kind, v in values.items()}
    with open(osp.join(pred_dir, 'log.json')) as f:
        iou = float(np.mean([x['final']['iou'] for x in json.load(f)['frames'] if 0 < x['frame'] < num]))
    result = {'iou': iou, 'frames': frames}
    with open(save_path, 'w') as f:
        json.dump(result, f)
    return json.loads(json.dumps(result))  # frame keys as str, like the cached file


def summarize(dataset, results):
    """results {stage: {clip_id: evaluate_clip()}} -> {name: {'mean', 'std', 'clips'}}; rows of 'body' and 'head' are
    [IoU, FG x 4, UFG x 4], rows of the four states are [UFG x 4]"""
    clip_mean = lambda frames, kind, keep=None: np.mean([v[kind] for k, v in frames.items() if v[kind] is not None and (keep is None or int(k) in keep)], 0)
    rows = {name: {} for name in ['body', 'head'] + STATES}
    for stage in ('body', 'head'):
        for clip_id, r in results.get(stage, {}).items():
            rows[stage][clip_id] = np.concatenate([[r['iou']], clip_mean(r['frames'], 'fg'), clip_mean(r['frames'], 'ufg')])
    with open(osp.join(dataset, 'metadata', 'state_frames.csv')) as f:
        state_frames = [(row['state'], row['clip_id'], int(row['frame'])) for row in csv.DictReader(f)]
    for state in STATES:
        for clip_id, r in results.get('head', {}).items():
            keep = {k for s, c, k in state_frames if s == state and c == clip_id and str(k) in r['frames']}
            if keep:  # a clip without a frame of this state is left out
                rows[state][clip_id] = clip_mean(r['frames'], 'ufg', keep)
    out = {}
    for name, per_clip in rows.items():
        if per_clip:
            values = np.stack(list(per_clip.values()))
            out[name] = {'mean': values.mean(0).tolist(), 'std': (values.std(0, ddof=1) if len(values) > 1 else np.zeros(values.shape[1])).tolist(),
                         'clips': {c: v.tolist() for c, v in per_clip.items()}}
    return out


def write_tables(summary, save_path):
    cols = ['%s-%s' % (kind, m.upper()) for kind in ('FG', 'UFG') for m in METRICS]
    cell = lambda mean, std, i: ('%.2f +- %.2f' if METRICS[i % 4] == 'psnr' else '%.3f +- %.3f') % (mean, std)
    paper = lambda values: ' | '.join(('%.2f' if METRICS[i % 4] == 'psnr' else '%.3f') % v for i, v in enumerate(values))
    lines = ['# ExTalkBody evaluation', '', 'mean +- sample standard deviation over the clips. Paper: the Ours row of the paper (all 16 clips).']
    for name, title in (('body', 'Full body, after the body alignment (Table 7)'), ('head', 'Head box, after the head alignment (Table 8)')):
        if name in summary:
            s = summary[name]
            lines += ['', '## %s: %d clips' % (title, len(s['clips'])), '', '| | IoU | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 2) + '|',
                      '| This run | %.3f +- %.3f | ' % (s['mean'][0], s['std'][0]) + ' | '.join(cell(m, d, i) for i, (m, d) in enumerate(zip(s['mean'][1:], s['std'][1:]))) + ' |',
                      '| Paper | %.3f | ' % PAPER[name]['iou'] + paper(PAPER[name]['fg'] + PAPER[name]['ufg']) + ' |']
    for part, title in (('eye', 'Eye state (Table 9)'), ('lip', 'Mouth state (Table 10)')):
        states = [part + '_closed', part + '_open']
        if all(s in summary for s in states):
            lines += ['', '## %s: UFG in the head box, after the head alignment' % title, '',
                      '| | ' + ' | '.join('%s %s' % (s.split('_')[1], m.upper()) for s in states for m in METRICS) + ' |', '|---' * 9 + '|',
                      '| This run | ' + ' | '.join(cell(m, d, i) for s in states for i, (m, d) in enumerate(zip(summary[s]['mean'], summary[s]['std']))) + ' |',
                      '| Paper | ' + ' | '.join(paper(PAPER[s]) for s in states) + ' |']
    text = '\n'.join(lines) + '\n'
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(text)
    return text
