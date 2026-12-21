"""Reproduces the ExTalkBody numbers of the paper from the dataset and the trained avatars: body pose alignment, head
pose alignment, then the metrics. See EVALUATION.md.

    python eval/extalkbody/run.py --dataset <ExTalkBody_v1.0> --avatars <avatars> --out <out>

    --avatars     <avatars>/<clip_id>/snapshot_4.pth
    --clips       only these clips (default: every clip of metadata/clips.csv)
    --max_frames  only the first N frames of each clip (a quick test)
    --stages      any of body, head, eval (default: all three, in this order)

An interrupted run continues where it stopped when it is started again with the same --out.
"""
import argparse
import csv
import json
import os
import os.path as osp


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--avatars', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--clips', nargs='+')
    parser.add_argument('--max_frames', type=int)
    parser.add_argument('--stages', nargs='+', default=['body', 'head', 'eval'], choices=['body', 'head', 'eval'])
    args = parser.parse_args()
    dataset, avatars, out = (osp.abspath(p) for p in (args.dataset, args.avatars, args.out))  # fit.py changes the working directory

    with open(osp.join(dataset, 'metadata', 'clips.csv')) as f:
        clips = [row['clip_id'] for row in csv.DictReader(f)]
    if args.clips:
        assert set(args.clips) <= set(clips), 'not in clips.csv: %s' % sorted(set(args.clips) - set(clips))
        clips = args.clips
    for clip_id in list(clips):  # the MultiTalk clip has no video until tools/fetch_multitalk_clip.py of the dataset is run
        if not osp.isfile(osp.join(dataset, 'videos', clip_id + '.mp4')):
            print('[skip] %s: no videos/%s.mp4 in the dataset' % (clip_id, clip_id))
            clips.remove(clip_id)

    from fit import fit_clip  # the avatar code (changes the working directory to avatar/main)
    from evaluate import evaluate_clip, summarize, write_tables
    stage_dir = lambda stage, clip_id: osp.join(out, stage, clip_id)
    for stage in ('body', 'head'):
        if stage not in args.stages:
            continue
        for clip_id in clips:
            fit_clip(dataset, osp.join(avatars, clip_id), clip_id, stage, stage_dir(stage, clip_id),
                     start_dir=stage_dir('body', clip_id) if stage == 'head' else None, max_frames=args.max_frames)

    if 'eval' in args.stages:
        results = {stage: {clip_id: evaluate_clip(dataset, clip_id, stage, stage_dir(stage, clip_id)) for clip_id in clips
                           if osp.isfile(osp.join(stage_dir(stage, clip_id), 'pred.mp4'))} for stage in ('body', 'head')}
        summary = summarize(dataset, results)
        os.makedirs(out, exist_ok=True)
        with open(osp.join(out, 'results.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(write_tables(summary, osp.join(out, 'tables.md')))
        print('saved %s and results.json' % osp.join(out, 'tables.md'))


if __name__ == '__main__':
    main()
