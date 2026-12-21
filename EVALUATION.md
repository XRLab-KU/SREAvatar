# ExTalkBody evaluation

Reproduces the ExTalkBody numbers of the [SRE-Avatar paper](https://doi.org/10.3390/app162312073) (Tables 7 to 10, the Ours rows) from the dataset and the 16 trained avatars: test-time pose alignment of the body, then of the head, then the metrics.

## What you need

- The repository installed ([Install](README.md#install)). The full install has everything; after a viewer-only install also run `pip install torchmetrics imageio-ffmpeg`.
- The dataset, `ExTalkBody_v1.0/` ([DATASET.md](DATASET.md)). One clip (`Njz5u6a8aG8_2`) comes without its video: run `tools/fetch_multitalk_clip.py` of the dataset to get it. A clip without a video is skipped.
- The avatars, `ExTalkBody_v1.0_SREAvatars/`: a second zip that comes with the dataset request. It holds one avatar per clip, `<clip_id>/snapshot_4.pth`, each made from frame 0 of its clip.

## Run

```
conda activate sreavatar
python eval/extalkbody/run.py --dataset <ExTalkBody_v1.0> --avatars <ExTalkBody_v1.0_SREAvatars> --out <out>
```

| Option | Meaning |
|---|---|
| `--clips A B ...` | Only these clips. Default: all 16 |
| `--max_frames N` | Only the first N frames of each clip, for a quick test |
| `--stages body head eval` | Only some of the stages. Default: all three |

The alignment takes about 10 s per frame for the body and a few seconds for the head on an RTX 4090, so all 12,832 frames take about two days. A run that was stopped continues where it stopped when it is started again with the same `--out`.

A quick test (a few minutes):

```
python eval/extalkbody/run.py --dataset <ExTalkBody_v1.0> --avatars <ExTalkBody_v1.0_SREAvatars> --out out_test --clips EF2_EF1_2 --max_frames 4
```

## What it does

The avatar is fixed. Each frame is aligned on its own: its SMFLIX parameters are optimized so that the rendered avatar matches the ground-truth frame.

| Stage | Starts from | Optimized | Loss region |
|---|---|---|---|
| `body` | the annotation | every parameter: global rotation and translation, body, hands, jaw, eyes, expression, eyelids | person box |
| `head` | the `body` result | global rotation and translation, the neck and head joints, jaw, eyes, expression, eyelids | head box |

Both stages use the same optimization: 40 Adam steps per frame, learning rate 1e-3 (1e-4 for the hands), divided by 10 from step 28. The loss is `0.8 L1 + 0.2 (1 - SSIM) + LPIPS` on the image plus the L1 distance between the rendered opacity and the ground-truth mask. The settings are at the top of [`fit.py`](eval/extalkbody/fit.py).

`eval` then computes the metrics of [`eval/`](eval) on the aligned videos. Frame 0 is the input of the avatar and is not evaluated.

| Table of the paper | Aligned video | Region | Frames |
|---|---|---|---|
| 7, full body | `body` | whole image | all |
| 8, head | `head` | head box | all |
| 9 and 10, eye and mouth state (UFG) | `head` | head box | the frames of `metadata/state_frames.csv` |

A value is the mean over the frames of a clip, then the mean over the clips; the value after `+-` is the sample standard deviation over the clips. IoU is the overlap of the rendered and the ground-truth mask in the loss region, after the alignment.

## Output

```
<out>/
  tables.md                the tables, next to the numbers of the paper
  results.json             the same numbers, and the values of every clip
  body/<clip_id>/          and head/<clip_id>/
    pred.mp4, pred_mask.mp4    the aligned avatar over gray, and its opacity
    params.npz                 the aligned SMFLIX parameters of every frame
    log.json                   loss and IoU of every frame, before and after the alignment
    frames/<k>.json            the result of frame k (what a stopped run continues from)
    metrics.json               FG and UFG metrics of every frame
```

## Numbers of the paper (Ours, 16 clips)

| | IoU | FG-PSNR | FG-SSIM | FG-LPIPS | FG-GMSM | UFG-PSNR | UFG-SSIM | UFG-LPIPS | UFG-GMSM |
|---|---|---|---|---|---|---|---|---|---|
| Full body (Table 7) | 0.942 | 20.13 | 0.569 | 0.302 | 0.840 | 19.39 | 0.553 | 0.317 | 0.823 |
| Head (Table 8) | 0.945 | 21.45 | 0.637 | 0.112 | 0.872 | 20.45 | 0.620 | 0.122 | 0.856 |

| UFG, head box | PSNR | SSIM | LPIPS | GMSM |
|---|---|---|---|---|
| Eye closed (Table 9) | 20.31 | 0.610 | 0.127 | 0.850 |
| Eye open (Table 9) | 20.59 | 0.616 | 0.124 | 0.855 |
| Mouth closed (Table 10) | 20.44 | 0.619 | 0.120 | 0.856 |
| Mouth open (Table 10) | 20.01 | 0.594 | 0.132 | 0.844 |

The optimization on a GPU is not deterministic, so two runs differ slightly in the last digits.
