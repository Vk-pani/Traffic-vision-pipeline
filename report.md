# Traffic Vision Pipeline — Technical Report
**Vamsi Krishna Panigrahi | 22 December 2026**  
**Repository:** https://github.com/Vk-pani/Traffic-vision-pipeline  
**Submitted revision:** the final Git commit ID is provided separately in the submission form.

## 1. Summary

- Built a pretrained vehicle detection, tracking and plate-reading pipeline that exports estimated unique vehicles to `results.csv`.
- YOLO11s reached 41.72% validation mAP@50 versus 27.16% for YOLO11n.
- Plate detector test mAP@50 was 97.85%; OCR exact match was 23.53% (Indian) and 8.00% (US).
- The final video run produced 59 vehicle estimates in 119.88 s, with only two nonempty plate texts (correctness not verified).

## 2. Data

| Source | Use and preparation | Terms |
|---|---|---|
| [Indian Driving Dataset v1](https://universe.roboflow.com/harsh-dqtnq/indian-driving-dataset-soxev/dataset/1) | 91 validation images and 91 test images; four vehicle categories; class labels remapped to COCO IDs | CC BY 4.0, per source |
| [Indian Number Plate v2](https://universe.roboflow.com/ayan-tvtud/indian-number-plate-vpgcg/dataset/2) | 68 test images; plate bounding-box evaluation; 20 randomly sampled crops for OCR, 17 readable | CC BY 4.0, per source |
| [OpenALPR Benchmark](https://github.com/openalpr/benchmarks) | 100 seeded random US plate crops from the `seg_and_ocr` data and existing reference text | Repository AGPL-3.0; original data terms apply |
| Local sample traffic video | Approximately 21.6 s, 30 fps, 648 frames; development and integration testing only | Original source/usage permission not recorded in the available experiment notes; do not redistribute without verification |

The plate detector is the pretrained [Babblu2821/alpr-plate-detector](https://huggingface.co/Babblu2821/alpr-plate-detector) YOLOv8s checkpoint. Its model card identifies an MIT license and a 3,105-image Indian/European corpus built from Roboflow data. The author reports near-duplicate overlap in the original model's test split; I therefore report my own component evaluation rather than adopting the author's headline accuracy. Cross-source image overlap with the evaluation dataset was not audited. Vehicle weights are pretrained Ultralytics YOLO11 models (COCO); EasyOCR uses its pretrained English reader. No models were trained on the evaluation sets in this project.

For OCR, ground-truth boxes or polygon-enclosing rectangles were used to isolate the reader from detector error. The Indian text references were visually transcribed with AI assistance; three crops were excluded (blur, occlusion or no visible plate), leaving 17 readable examples. The OpenALPR benchmark supplies text references. Both experiments normalize text to uppercase alphanumerics. Raw plates and footage are not included in the public repository.

## 3. Approach

```text
Video -> frames/time -> YOLO vehicle detector -> ByteTrack
      -> vehicle ROI -> YOLOv8s plate detector -> plate crop
      -> EasyOCR -> track-level aggregation -> identity reconciliation
      -> results.csv (+ optional class-count CSV and annotated video)
```

I implemented separate modules so that vehicle detection, tracking, cropping, plate detection, OCR and aggregation can be tested or replaced independently. The vehicle detector produces bounding boxes, class names and confidence values for cars, motorcycles, buses and trucks. ByteTrack associates detections frame by frame. Clipped ROI extraction prevents invalid image slicing, and a second detector locates plates inside vehicle crops. The highest-confidence plate is selected; OCR is attempted periodically (every five frames per active track in the later configuration) rather than redundantly at every observation. Crop padding was also investigated.

A record stores first and last observed times, observation count, class votes, cumulative detector confidence and OCR observations. Class voting reduces transient label changes, and repeated normalized plate evidence contributes to selecting plate text. Reconciliation is conservative: only temporally non-overlapping tracks with strong, compatible plate evidence can be merged. This avoids indiscriminately merging distinct vehicles on noisy OCR. The first confirmed observation supplies the timestamp, and an earlier time is retained if tracks are merged. A separate output module writes the required three columns, optional per-class counts, and an optional diagnostic video.

The baseline was YOLO11n, chosen for low computational cost. I evaluated YOLO11s as an alternative with the same validation setup (640-pixel input, batch 4, four COCO vehicle classes, CPU). The stronger validation recall and mAP justified selecting YOLO11s for the final integration run despite slower inference. Its held-out test performance has not yet been measured in the available results; the YOLO11n test results had already been inspected before the validation comparison.

## 4. Results

**Headline measurements (component-level, not end-to-end accuracy)**

| What you measured | Result | How many items | On which data |
|---|---:|---:|---|
| Vehicle detector YOLO11n test mAP@50 | 25.30% | 91 images | Indian Driving Dataset test |
| Vehicle detector YOLO11s validation mAP@50 | 41.72% | 91 images | Indian Driving Dataset validation |
| Plate detector test mAP@50 | 97.85% | 68 images | Indian Number Plate test |
| OCR exact match | 23.53% (4/17) | 17 readable crops | Indian Number Plate |
| OCR exact match | 8.00% (8/100) | 100 crops | OpenALPR US |
| ROI unit tests | 11 passed | 11 cases | Local test suite |
| Final pipeline estimated vehicle rows | 59 (not counting accuracy) | 648 frames | Local 21.6 s development clip |
| Final pipeline wall-clock time | 119.88 s | 1 short clip | Local CPU, YOLO11s |

**Vehicle/plate detector evaluation**

| Model / split | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| YOLO11n / test | 34.54% | 28.33% | 25.30% | 14.65% |
| YOLO11n / validation | 41.81% | 28.53% | 27.16% | 15.33% |
| YOLO11s / validation | 47.49% | 42.14% | 41.72% | 24.75% |
| YOLOv8s plates / test | 99.49% | 95.59% | 97.85% | 62.39% |

YOLO11s improved validation mAP@50 by 14.56 percentage points and recall by 13.61 percentage points. CPU inference time increased from 20.60 to 47.84 ms/image (model-only, not full pipeline). On the four vehicle classes, motorcycle recall remained particularly weak. Ultralytics precision and recall here are validation summary measurements; they are not fixed-threshold pipeline operating-point measurements.

**OCR evaluation**

| Dataset | Reference count | Exact match | CER | Nonempty recognition |
|---|---:|---:|---:|---:|
| Indian plate crops | 17/20 | 23.53% | 35.15% (58 edits/165 characters) | 100% |
| OpenALPR US crops | 100 | 8.00% | 105.62% (639 edits/605 characters) | 100% |

CER is summed Levenshtein distance divided by summed reference length. It can exceed 100% with insertions. The highest-confidence text candidate was evaluated; OCR returning text does not imply that it recognized the registration number. These isolated OCR tests do not measure final temporal voting accuracy. Cross-dataset differences include format, crop quality and reference-label provenance.

**Video development observations (local CPU)**

| Configuration | Estimated unique vehicles | Accepted plate texts | Wall-clock time |
|---|---:|---:|---:|
| Initial YOLO11n pipeline | 62 | 2 | 346.55 s |
| Periodic OCR / modified reader | 62 | 3 | 115.19 s |
| Modified tracker configuration | 44 | 2 | Not recorded |
| Final run: YOLO11s, vehicle conf. 0.10, plate conf. 0.15 | 59 | 2 | 119.88 s |

Periodic OCR and reader changes reduced wall-clock time by approximately 66.8% on the same sample clip. The later tracker change reduced estimated vehicle rows, but a lower count does not demonstrate improved accuracy without true vehicle identities. The initial and periodic runs had no reconciled track merges. The final YOLO11s run completed with 59 original tracks and 59 exported rows: 40 cars, 3 motorcycles, 13 buses and 3 trucks. Of the 59 tracks, 36 had at least one plate detection, 13 had raw OCR text, and four were observed for five frames or fewer. No tracks were merged. Only two of 59 rows contained accepted plate text (3.39% output coverage, not OCR accuracy). The annotated video was approximately 143 MB and visual inspection still showed incorrect OCR. The final count of 59 is higher than the earlier estimate of 44 and closer to the initial estimate of 62; none has a known ground-truth count. Ground-truth unique vehicle counts and tracking metrics were not available.

## 5. Where it fails

- Tracking fragmentation: an occluded blue bus received a different ID after reappearing, inflating unique-vehicle estimates. Intermittent detection, occlusion and camera motion are plausible contributors.
- Detection generalization: vehicle recall was low on Indian Driving Dataset, especially for motorcycles. A missed vehicle cannot be tracked or cropped reliably. Strong plate-detection performance on its image dataset does not establish recall on small, blurred vehicle ROIs in video.
- Text selection: Indian crop IDs 002 and 009 produced the country mark `IND` instead of the registration text. On US crops the reader often returned state names or slogans. High confidence can reflect readable but irrelevant lettering.
- Multi-line and small plates: crop 020 yielded incomplete OCR; very small crops had character substitutions. Crop 003 was blurred, crop 004 obstructed and crop 016 contained no visible plate. No registration strings are reproduced here for privacy.
- Reconciliation: noisy or missing OCR means fragmented tracks cannot safely be merged by matching plate text. The final integration run exported only two nonempty plate strings and merged no tracks. Camera viewpoint and visual appearance are not yet used for re-identification.

## 6. What I cut / did not finish

I prioritized a working, modular pipeline, reproducible component evaluation and useful diagnostics over fine-tuning. I did not train vehicle or plate detectors, implement a virtual-line/zone counting method, add appearance-based re-identification, implement multi-region plate text reconstruction, or tune OCR beyond the explored preprocessing and temporal sampling. I did not establish ground-truth video identity/count accuracy, nor measure a fresh Colab T4 run against the time budget. These are specific follow-up tasks rather than claims of completed work. The evaluation data were kept out of GitHub because of size and plate privacy.

## 7. How to reproduce

See [setup.md](https://github.com/Vk-pani/Traffic-vision-pipeline/blob/main/setup.md) for the fresh Colab and local commands, pretrained weights, dataset sources and paths. Run `python -m pytest tests/test_roi.py -v` for the ROI suite; `python evaluate.py`, `python compare_vehicle_models.py` and `python evaluate_ocr.py evaluate-us` reproduce the corresponding component measurements following the documented data-preparation steps. The Indian OCR result requires the same private reference labels and is small-sample, AI-assisted evidence. The evaluation CSVs in the repository contain aggregates only. The primary output is `results.csv`, with optional count and annotated-video files enabled by flags.
