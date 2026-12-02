# A2-2 — License Plate Detection and Recognition

This folder contains an earlier data-preparation workflow for the license-plate
assignment. The experiments actually reported are in
[`../A2/notebooks/`](../A2/notebooks/), with results and the final report in
[`../A2/`](../A2/).

## Experimental protocol

- Dataset: a prepared CCPD subset; saved results report 18,000 train, 2,000
  validation and 5,000 test images.
- The original split manifest is intended to be authoritative; do not create a
  new split during training. All test names match the saved detector and
  recognition results after normalization; train/validation membership and
  image contents still require verification against the prepared dataset.
- Detector used in the reported run: pretrained YOLOv5s, fine-tuned on CCPD.
  The earlier YOLO26n proposal was not used for these results; A2.1 now
  reflects YOLOv5s.
- E1 recognizer: CRNN-BiLSTM-CTC.
- E2 recognizer: PDLPR-inspired recognizer, implemented and documented separately.
- E1/E2 are compared using the same recognition crop policy and test split.
  End-to-end evaluation uses detector crops instead of ground-truth crops.
  Existing end-to-end results do not record recognizer checkpoint hashes or
  unique sample IDs, limiting independent verification.

## Data location

The reported notebooks use a prepared `yolo_detection.zip` and Google Drive
for checkpoints and results; paths and execution flags are set in the
notebooks. The original manifest, prepared dataset and trained checkpoints are
not present in this repository. Do not commit dataset images or model weights.

The earlier preparation script expects the original dataset and manifest at
paths such as:

```text
/content/drive/MyDrive/ComputerVision/A2/CCPD_reduced
/content/drive/MyDrive/ComputerVision/A2/CCPD_reduced/manifest.csv
```

The scripts accept explicit paths and never assume that the dataset is inside this Git repository.

## Reported experiments (Colab)

Open [`CCPD_audit_E0_revised.ipynb`](../A2/notebooks/CCPD_audit_E0_revised.ipynb)
for the dataset audit and YOLOv5s run, then
[`CCPD_E1_E2_recognition.ipynb`](../A2/notebooks/CCPD_E1_E2_recognition.ipynb)
for recognition and end-to-end evaluation. Read their setup, data paths and
execution flags before running. End-to-end evaluation requires the detector and
recognizer checkpoints. Consult [`RESULTS_AUDIT.md`](../A2/results/RESULTS_AUDIT.md)
before interpreting or reproducing the saved results.

## Earlier data-preparation workflow

The following script prepares YOLO-format labels from the original dataset and
manifest. It is not evidence that the existing YOLOv5s results were generated
by this script.

```bash
%cd /content
!git clone https://github.com/hoctran19-cyber/deep-learning-computer-vision-co5085.git
%cd deep-learning-computer-vision-co5085/A2-2
!pip install -r requirements.txt
```

Mount Drive, then prepare YOLO detection data:

```bash
!python scripts/prepare_detection_data.py \
  --root /content/drive/MyDrive/ComputerVision/A2/CCPD_reduced \
  --manifest /content/drive/MyDrive/ComputerVision/A2/CCPD_reduced/manifest.csv \
  --output /content/drive/MyDrive/ComputerVision/A2/yolo_detection \
  --link-images
```

The separate [`configs/detection.yaml`](configs/detection.yaml) describes the
earlier YOLO26n proposal; it is not the configuration of the reported YOLOv5s
run.

## Important data rules

- The manifest determines each image's split; do not infer or reshuffle splits.
- Bounding boxes are parsed from CCPD filenames and converted to normalized YOLO format.
- The script validates image readability, bounding-box bounds and split counts before declaring success.
- License-plate text decoding is intentionally separate: use the official CCPD character mapping, do not decode by guessing.
- Test annotations must not be used for model selection.

## Folder map

- `scripts/prepare_detection_data.py`: convert manifest-backed CCPD boxes to YOLO labels.
- `configs/detection.yaml`: earlier YOLO26n proposal, not the reported run.
- `src/data/`: shared detection/recognition data code (to be extended in subsequent steps).
- `notebooks/`: earlier workflow notes; the reported notebooks are in `../A2/notebooks/`.
- `outputs/`: local/Drive run outputs; large artifacts are ignored by Git.
