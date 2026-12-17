# A 30-second end-to-end demo

The clip follows two deliberately contrasting validation images through a frozen ResNet-18, the bird heads and three routers. The first image shows the value of continuing. The second shows the danger of stopping too soon. These are selected illustrations. Use the full five-seed curves to discuss performance.

## Run from the repository root

Use the [project setup](../README.md) with Waterbirds in `data/raw`, the original weights, and the committed seed 0 checkpoints and reports. No gate training or feature extraction is required. The first run may download the standard pretrained weights into the local cache.

```powershell
.\.venv\Scripts\python.exe -m lwtt.demo
.\.venv\Scripts\python.exe -m lwtt.demo --video
```

The first command runs on CPU and prints the chosen exit, predicted bird class and cumulative arithmetic cost for each policy. It saves the visited stages, scores and thresholds in `logs/demo/validation-75.json`. The second command reruns inference and also exports `logs/demo/validation-75.mp4` using FFmpeg with libx264 on PATH. The silent 1080p clip plays the decisions slowly enough for narration. Its duration does not measure inference speed. The local output directory stays out of Git because the clip includes dataset images.

Optional flags include `--device cuda` and `--cap 90`. Valid caps run from 55 through 100 in five-point increments. Use the default 75 for the narration below.

## Suggested narration

Play the clip full-screen during the recorded presentation and speak over it. The times are relative to the start of the clip.

| Time | Voiceover |
| --- | --- |
| 0–7 s | “Here’s a goldfinch over water. The first head is 95 percent confident it’s a waterbird, so confidence routing stops.” |
| 7–15 s | “Both learned gates keep going. The middle head is still wrong, but the final head correctly identifies a landbird.” |
| 15–22 s | “Now watch this Arctic tern against trees. Both learned gates accept the early landbird prediction and stop.” |
| 22–30 s | “Confidence routing continues and gets it right. Similar average compute can hide very different decisions about which birds deserve another look.” |

## What the clip measures

- Each policy runs on the same two raw JPEGs using the pretrained transform. The clip displays the exact 224 × 224 input crop before channel normalization.
- The columns show confidence, logistic correctness and logistic gain. Each cell compares a stop score with its policy's threshold. Only the confidence column uses the bird head's confidence directly. The gain score is a transformed estimate of improvement per extra operation.
- The [demo](../lwtt/demo.py) records the actual heads and gates called by [conditional inference](../lwtt/routing.py). It verifies all returned exits and predictions against locked validation replay before rendering. The labels and backgrounds are for comparison only.
- The 75% cap applies to the mean over the 600 threshold-selection images for one seed. One image can still cost roughly 100%. The reference is a direct final prediction. A routed final answer includes earlier heads and gates, with the small overhead rounded away at two decimal places.
- The official test split plays no role. Details of the full comparison are in the [gate review](GATE_REVIEW.md).
