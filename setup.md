# Setup and reproduction

## 1. Requirements

Python 3.11 was used for local development on Windows. The application uses OpenCV, NumPy, Ultralytics, Roboflow trackers, supervision, EasyOCR and PyTorch. PyYAML and pytest are used for evaluation and tests.

Inference supports CPU and CUDA where available. No API keys or Google Drive are required for video processing. A fresh Colab T4 environment is the intended evaluation target; that environment has not been independently verified in the reported local experiments.

## 2. Fresh Google Colab session

Select a T4 GPU runtime (Runtime > Change runtime type). Run the following cells in order.

```python
!git clone https://github.com/Vk-pani/Traffic-vision-pipeline.git
%cd /content/Traffic-vision-pipeline
!python -m pip install -q ultralytics==8.4.251 trackers==2.2.0 supervision easyocr pyyaml pytest
```

Use Colab's existing CUDA-enabled PyTorch installation rather than replacing it with the local Windows CPU build.

Download the public model weights if they are not already present:

```bash
!mkdir -p weights
!test -f weights/yolo11s.pt || wget -q https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt -O weights/yolo11s.pt
!test -f weights/yolo11n.pt || wget -q https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt -O weights/yolo11n.pt
!test -f weights/plate_yolov8s.pt || wget -q https://huggingface.co/Babblu2821/alpr-plate-detector/resolve/main/best.pt -O weights/plate_yolov8s.pt
```

EasyOCR downloads its pretrained language models on first use if they are not cached. Allow time for that initial download.

Check imports and GPU availability:

```python
import torch
import cv2
import easyocr
import supervision
from trackers import ByteTrackTracker
from ultralytics import YOLO
print("CUDA available:", torch.cuda.is_available())
```

Upload an authorized input video using Colab's Files panel (not Google Drive), or:

```python
from google.colab import files
uploaded = files.upload()
video_path = next(iter(uploaded))
```

Run the selected vehicle detector:

```python
!python main.py --video "{video_path}" --vehicle-weights weights/yolo11s.pt --vehicle-confidence 0.1 --plate-confidence 0.15 --output-dir outputs
```

If uploaded via the Files panel instead, replace `"{video_path}"` with the actual video path, e.g. `/content/input.mp4`. The minimal run creates `outputs/results.csv`. To request extra files, add `--save-counts --save-video` to the command.

```python
from google.colab import files
files.download("outputs/results.csv")
```

The optional video and counts can also be downloaded from the Files panel. Remove the optional video flag if the time budget is limited. This is a per-video pipeline; no training is performed. The reported local CPU runs were on a short clip; compliance with the 20-minute runtime target on a fresh T4 has not yet been measured.

## 3. Local Windows environment

From a command prompt:

```cmd
conda create -n traffic_vision python=3.11 -y
conda activate traffic_vision
git clone https://github.com/Vk-pani/Traffic-vision-pipeline.git
cd Traffic-vision-pipeline
python -m pip install ultralytics==8.4.251 trackers==2.2.0 supervision easyocr pyyaml pytest
```

Download the weights using the links in section 2 (save under the same names in `weights/`). Run the command below with an existing input video:

```cmd
python main.py --video data/sample_video1.mp4 --vehicle-weights weights/yolo11s.pt --vehicle-confidence 0.1 --plate-confidence 0.15 --output-dir outputs --save-counts --save-video
```

The video filename is an example; the sample traffic footage and datasets are not required for processing a different authorized video.

## 4. Tests

```bash
python -m pytest tests/test_roi.py -v
```

The ROI test suite exercises valid crops, out-of-bounds coordinates and invalid boxes; 11 tests passed in local development. Manual image and video integration tests were also used during development. These do not require training.

## 5. Reproduce component evaluations

Download the following datasets separately from their source pages, following their terms. For the Roboflow datasets, export the YOLOv8 format. Do not commit images, raw annotations containing readable plate texts or generated image/video outputs.

| Dataset | Source |
|---|---|
| Indian Driving Dataset v1 | https://universe.roboflow.com/harsh-dqtnq/indian-driving-dataset-soxev/dataset/1 |
| Indian Number Plate v2 | https://universe.roboflow.com/ayan-tvtud/indian-number-plate-vpgcg/dataset/2 |
| OpenALPR benchmark | https://github.com/openalpr/benchmarks |

Arrange them as:

```text
data/evaluation/
  vehicles/
    data.yaml
    valid/images/
    valid/labels/
    test/images/
    test/labels/
  plates/
    data.yaml
    test/images/
    test/labels/
  ocr/
    groundtruth.csv
    usimages/
```

The OpenALPR files are from the benchmark's `seg_and_ocr` directory. Run the baseline detector evaluation and the model comparison:

```bash
python evaluate.py
python compare_vehicle_models.py
```

The detector evaluation remaps dataset category IDs to the pretrained model IDs; no training is performed. The comparison uses the same validation images, resolution and settings for both vehicle-weight files. The scripts save aggregate metric CSVs.

The US OCR experiment uses existing labels:

```bash
python evaluate_ocr.py prepare-us
python evaluate_ocr.py evaluate-us
```

The Indian OCR preparation selects 20 crops using a fixed seed:

```bash
python evaluate_ocr.py prepare
```

Fill `outputs/ocr_evaluation/ground_truth.csv` with visually verified plate transcription and status (readable or unreadable), then run:

```bash
python evaluate_ocr.py evaluate
```

The reported experiment used AI-assisted visual transcription for 17 readable crops; the private reference texts are intentionally not in the public repository. Repeating this measurement exactly requires the same reference annotations, which may be made available privately if permitted. Independently transcribed references may change the measured numbers. The US experiment does not require manual transcription.

## 6. Model attribution and privacy

- Ultralytics YOLO11: https://docs.ultralytics.com/models/yolo11/
- Plate detector: https://huggingface.co/Babblu2821/alpr-plate-detector (pretrained YOLOv8s; model card identifies MIT license and Indian/European training sources). Follow Ultralytics' applicable licensing terms.
- ByteTrack implementation: https://github.com/roboflow/trackers
- EasyOCR: https://github.com/JaidedAI/EasyOCR

Original dataset and model licenses apply. Use only footage you are authorized to process. Do not upload readable registration numbers, crop images or annotated footage to the public repository.

## 7. CSV semantics

`results.csv` has `vehicle_class,plate_text,first_seen_seconds`. One row represents an estimated unique vehicle, not necessarily a perfectly reconciled physical vehicle. Unreadable or rejected plate text is blank. The timestamp is measured relative to the beginning of the video, at the earliest confirmed observation for that vehicle estimate.
