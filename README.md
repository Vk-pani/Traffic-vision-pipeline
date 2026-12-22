# Traffic Vision Pipeline

A modular computer-vision pipeline that processes a traffic video, detects and tracks cars, motorcycles, buses and trucks, reads visible vehicle number plates, and exports one row per estimated unique vehicle.

The project was built incrementally, starting with a pretrained vehicle detector and extending the system with tracking, plate detection, OCR, aggregation and output generation.

## Pipeline

```text
Input video
  -> Frame extraction and timestamps
  -> YOLO vehicle detection
  -> ByteTrack tracking
  -> Vehicle ROI extraction
  -> YOLOv8s number-plate detection
  -> Plate crop and EasyOCR
  -> Track-level aggregation
  -> Conservative plate-based track reconciliation
  -> results.csv
     (+ optional vehicle_count.csv and annotated_video.mp4)
```

Vehicle detection and tracking run on video frames. Plate detection and OCR run periodically for each active track to reduce redundant inference. The aggregator collects observations across frames; class votes and OCR observations are used to summarize each track. Strong, repeated plate evidence can support conservative reconciliation of non-overlapping tracks.

## Quick start

See [setup.md](setup.md) for the full installation, fresh Colab workflow, model downloads and evaluation instructions.

```bash
python main.py --video path/to/input.mp4 --vehicle-weights weights/yolo11s.pt --vehicle-confidence 0.1 --plate-confidence 0.15 --output-dir outputs
```

The above command selects YOLO11s, the stronger model in the validation comparison. The original pretrained YOLO11n configuration is also available through `--vehicle-weights weights/yolo11n.pt`.

To save optional count and annotated-video outputs, append:

```bash
--save-counts --save-video
```

Run `python main.py --help` for the command-line interface.

## Output format

By default, the pipeline produces `results.csv` with these columns:

| Column | Description |
|---|---|
| vehicle_class | car, motorcycle, bus or truck |
| plate_text | Recognized plate text; empty if unavailable or rejected |
| first_seen_seconds | Time from the start of the video when the vehicle track was first confirmed |

The result rows estimate unique vehicles; fragmented or lost tracks may cause duplicate estimates. `vehicle_count.csv` summarizes the estimated per-class counts when requested. `annotated_video.mp4` is optional diagnostic output.

## Repository organization

```text
main.py                     CLI entry point
src/
  video.py                  Frame reader and timestamps
  vehicle_detector.py       Vehicle detection
  tracker.py                ByteTrack adapter
  vehicle_roi.py            ROI extraction
  plate_detector.py         Plate detection
  ocr.py                    Plate-text recognition
  aggregator.py             Track-level observation storage
  vehicle_identity.py       Track summarization and reconciliation
  pipeline.py               Pipeline orchestration
  export.py                 CSV export
  visualization.py          Optional annotated video
tests/                      Unit and manual integration tests
evaluate.py                 Detector test-set evaluation
compare_vehicle_models.py   Vehicle model comparison
evaluate_ocr.py             OCR evaluation
evaluation/                 Aggregate evaluation metrics
```

## Evaluation highlights

| Component | Data | Selected result |
|---|---|---:|
| YOLO11n vehicle detector | 91 test images | mAP@50 = 25.30% |
| YOLO11s vehicle detector | 91 validation images | mAP@50 = 41.72% |
| YOLO11n vehicle detector | Same 91 validation images | mAP@50 = 27.16% |
| YOLOv8s plate detector | 68 test images | mAP@50 = 97.85% |
| EasyOCR | 17 readable Indian plate crops | Exact match = 23.53% |
| EasyOCR | 100 OpenALPR US crops | Exact match = 8.00% |

These are component-level measurements; they do not establish full-video counting or OCR accuracy. The system has known weaknesses with distant vehicles, tracking fragmentation, blurred plates, multiple text regions and decorative plate text.

## Responsible use

Use authorized input footage. Keep datasets, readable registration numbers, input videos, generated images and annotated videos out of the public repository. The evaluation directory should contain only aggregate numerical results. Third-party datasets and weights retain their original terms; see setup.md for sources.
