# Computer Vision | AI-Powered Defect Detection

**A model that ranked every broken or contaminated bottle above every good bottle still missed two small breaks.** How much does the alert threshold matter, and what happens when the product changes?

After running the reproduction commands, open **index.html** in a browser to explore 183 saved predictions per configuration. Select Transistor → Missed defects and compare the orange heatmap with the green annotation. Try lowering the threshold and watch the false alarms. Everything in the viewer runs offline.

## What the experiment found

All test images from two MVTec AD categories, four normal references per category, plus 20 separate normal images per category for threshold calibration. Higher AUROC indicates better separation across thresholds. The other columns use the fixed calibration threshold except peak hits, which use all defective images.

| Part | Method | Image AUROC | Defects caught | Good parts flagged | Peak hits |
|---|---|---:|---:|---:|---:|
| Bottle | RGB | .928 | 33/63 | 0/20 | 43/63 |
| Bottle | DINOv2 | 1.000 | 61/63 | 0/20 | 51/63 |
| Bottle | DINOv2 + position | .998 | 60/63 | 0/20 | 50/63 |
| Transistor | RGB | .662 | 10/40 | 3/60 | 14/40 |
| Transistor | DINOv2 | .798 | 22/40 | 8/60 | 19/40 |
| Transistor | DINOv2 + position | .760 | 20/40 | 7/60 | 18/40 |

**Failure analysis.** DINOv2 missed 9 of 10 cut leads and 7 of 10 bent leads, compared with just one damaged case and one misplaced transistor. Thin leads may occupy too little of a 14 × 14 patch at 224 px. I tested higher resolution on the same split in the follow-up below.

**A failed hypothesis.** After seeing the initial scores, I tested whether penalizing distant patch matches would help preserve part layout. The penalty reduced transistor AUROC and caught two fewer defects. This exploratory result applies to one penalty strength and one reference set.

**More examples can shift the decision boundary.** On bottles, moving from one to four DINOv2 references improved AUROC from .9984 to 1.000 but reduced detections from 62 to 61. The maximum normal calibration score remained above two defective samples. See [all 12 configurations](metrics.json).

## What does a lower threshold buy?

Allowing two of the 20 normal calibration photos to trigger review caught both previously missed bottle breaks. It also sent three good bottles for review. On transistors, the same allowance caught one more bent lead and one more damaged case. The number of false alarms stayed at eight.

| Calibration alerts allowed | Bottle defects caught | Good bottles flagged | Transistor defects caught | Good transistors flagged |
|---|---:|---:|---:|---:|
| 0 of 20 | 61/63 | 0/20 | 22/40 | 8/60 |
| 1 of 20 | 61/63 | 0/20 | 22/40 | 8/60 |
| 2 of 20 | 63/63 | 3/20 | 24/40 | 8/60 |

Each column uses the same 224 px DINOv2 scores and four references per category. Only the cutoff changes. All three settings missed nine of ten cut leads. The test images have already informed error analysis, so these comparisons are exploratory. The [batch command](BATCH.md) still defaults to zero.

After `python download.py`, run `python compare_alerts.py > calibration.json` to regenerate the [per-class counts and thresholds](calibration.json). Each pair under `alerts` gives the number flagged and the total for that class.

## Does higher resolution catch more damaged leads?

Doubling the image width and height improved ranking but reduced detections at the calibrated threshold. Each row uses the same four references, the same 20 good calibration images and the same 100 test images. Each configuration sets its own threshold to the highest calibration score.

| Input | Patches averaged | AUROC | Defects caught | Bent or cut leads caught | False alarms |
|---|---:|---:|---:|---:|---:|
| 224 × 224 | 3 | .7983 | 22/40 | 4/20 | 8/60 |
| 448 × 448 | 3 | .8842 | 17/40 | 2/20 | 5/60 |
| 448 × 448 | 12 | .9071 | 17/40 | 1/20 | 2/60 |

At 448 px the grid has four times as many patches. Averaging 12 keeps the same fraction of the image as averaging three at 224 px. The best ranking still missed every cut lead. The default stays at 224 px. A next step is to compare recall at a fixed false alarm budget on a separate validation set.

Run `python resolution.py` after `python download.py` to regenerate [the per-class results](resolution.json). Each pair under `alerts` gives the number flagged and the total in that class. The experiment reuses a test split already examined during error analysis, so these findings are exploratory.

## Research behind the implementation

- [AnomalyDINO, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf) motivates frozen visual features and nearest-neighbor patch scoring. This implementation simplifies preprocessing and pooling.
- [UniVAD, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Gu_UniVAD_A_Training-free_Unified_Model_for_Few-shot_Visual_Anomaly_Detection_CVPR_2025_paper.pdf) uses component-aware matching. Here a simple coordinate penalty tests a weaker assumption that similar parts occupy similar locations.
- [FastRef, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_FastRef_Fast_Prototype_Refinement_for_Few-shot_Industrial_Anomaly_Detection_CVPR_2026_paper.pdf) adapts prototypes using query information. This experiment keeps the reference bank fixed so each decision can be traced to the same normal examples.

This is an independent experiment. The metrics above come from local runs and are not paper reproductions.

## Reproduce

Tested on Apple silicon, CPU, Python 3.13.2. Use a recent curl and an internet connection for data and first model download. Run from this folder.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python download.py
python extract.py
python evaluate.py
~~~

Run `node test_viewer.cjs` with Node.js alone to check filtering, score order, navigation and reset across 12 configurations. A fresh checkout uses synthetic scores, including ties at the cutoff. When `index.html` exists the test uses the generated predictions. Use `--fixture` to test the template explicitly or `--generated` to require the evaluation output. Both modes simulate the DOM and skip canvas rendering.

The downloader pins the Voxel51 snapshot. In metadata order, training images 1–4 form the reference pool, 5–24 set thresholds, and all test images are scored. One-shot runs use only image 1 from the reference pool. The extractor caches [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) patch features and RGB means. Set PATCH_MODEL to a local model directory for offline extraction. Evaluation regenerates metrics.json and, when viewer.html is present, builds index.html from that template. Rerun extraction after changing data or preprocessing.

### Inspect your own photos

For a folder of parts, [run batch inspection](BATCH.md) to export a review CSV. You can set a false alarm budget on a separate set of known-good photos with `--max-calibration-alerts`.

~~~sh
python inspect_parts.py query.jpg good1.jpg good2.jpg good3.jpg good4.jpg
~~~

Use similar framing and lighting. The CLI prints a DINOv2 score and saves inspection.png. An overlay highlights relative differences even on normal parts. Calibrate on your own normal photos before interpreting scores.

### Measurement details

Each image becomes a 16 × 16 grid. DINOv2 uses minimum cosine distance to normalized reference tokens. Spatial adds 0.004 times squared grid distance before taking the minimum. RGB computes root mean square color difference against the average reference at each grid location. The image score averages the three highest distances. An alert requires a score strictly above the highest calibration score for that configuration.

A peak hit means the highest-scoring patch center falls inside the resized ground-truth mask. It measures pointing accuracy, not segmentation quality. Display heat is normalized per image. The viewer uses JPEG previews, while scoring uses resized source PNGs.

Only two categories and one deterministic reference selection were tested. Threshold exploration on the viewer is descriptive. Production use would require independent validation, multiple draws, and monitoring of lighting and camera shifts.

## Data and attribution

[Bergmann et al., MVTec AD, CVPR 2019](https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/company/research/datasets/mvtec_ad.pdf). [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) © MVTec Software GmbH, accessed through [Voxel51](https://huggingface.co/datasets/Voxel51/mvtec-ad). Photos and masks were resized, photos compressed, and overlays generated for this viewer. The generated viewer and adapted dataset material are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), for noncommercial use only. Model weights and full-resolution data are excluded.
