# Towards Automatic Coding of Pre-Linguistic Multi-Modal Behaviors in Infants

Code for the paper by Levin-Asher\*, Lipsker\*, Shahar and Kishon-Rabin (\* equal contribution).

A hybrid framework that codes infants' gaze, facial expression and hand movement automatically from
video and combines them with manually coded vocal behavior, to describe simultaneous multimodal
behaviors (SMBs) of 3- and 6-month-old infants.

| Channel | Method |
|---|---|
| Gaze | MTCNN face detection, dlib landmarks, head pose (PnP), ETH-XGaze ResNet-18 gaze estimate projected onto the image; "face gaze" if the gaze end point falls in the partner's face ROI; closed eyes from the normalized scleral area |
| Facial expression | Zero-shot CLIP (`openai/clip-vit-large-patch14-336`) smiling score on the MTCNN face crop; smiling / neutral / frowning by two thresholds and temporal smoothing |
| Hand movement | MediaPipe Pose right wrist; mean velocity and movement diameter per 30-frame segment; quartile-based movement magnitude S / M / L / XL |
| Vocal behavior | Manual coding |

**About the data.** This repository documents the method: it contains the complete code that
produced the results in the paper, but no data. The video recordings and the manual annotations
involve infants and caregivers and are not public. Reproducing the results requires the data, which
is available from the corresponding author on request (see [Data availability](#data-availability)).

## Requirements

* Python 3.9
* `ffmpeg` (read by `pydub` and `moviepy` for the audio-based alignment of the manual codes)
* Python packages, with the versions used for the paper (`requirements.txt`):

| Purpose | Packages |
|---|---|
| Analysis and statistics | numpy 1.26.1, pandas 2.1.2, scipy 1.11.4, scikit-learn 1.3.2, matplotlib 3.8.0, openpyxl 3.1.2, tqdm 4.66.1 |
| Video processing | opencv-python 4.8.1.78, torch 2.1.0, torchvision 0.16.0, timm 0.9.12, dlib 19.24.2, facenet-pytorch 2.5.3, transformers 4.34.1, mediapipe 0.10.8, protobuf 3.20.3, Pillow 10.0.1 |
| Alignment of manual codes to video | pydub 0.25.1, moviepy 1.0.3 |

torchvision 0.16 only works with torch 2.1; keep the two versions together. A GPU speeds up the gaze
and face steps but is not required.

Model weights for the gaze step (ETH-XGaze ResNet-18 and the dlib landmark model) are not included;
see [models/README.md](models/README.md). CLIP, MTCNN and MediaPipe download or ship their own
weights.

## Installation

```bash
conda create -n smb python=3.9
conda activate smb
pip install -r requirements.txt
pip install -e .
```

## Input data

Set `SMB_DATA_ROOT` to a folder with:

```
$SMB_DATA_ROOT/
    behavior report.xlsx        manual annotations and per-video metadata (sheets below)
    ep1 3m/ ... ep6 6m/         one folder per episode and age: "sub <ID> ep<N>.mp4"
    splits/                     written by scripts/build_split.py
```

Videos: two-minute recordings at 25 frames/s, one per infant, episode and age.

`behavior report.xlsx` sheets:

| Sheet | Content |
|---|---|
| `sub_ID` | `Sub no` (one infant at one age), `ID` (infant), `Age` (months) |
| `episode 1` ... `episode 6` | manual coding exported from Mangold INTERACT at 30 frames/s: one row per run of identical codes, `Count` = run length in frames, one 0/1 column per code (`SL. SP. NS.` vocal, `FG. GS.` gaze, `NE. SM. FR. OF.` face, `PH. IR. RP. RS. HD.` hand), `sub_no` |
| `baby position` | `Video`, `Baby Position` (right / left / infant / together / adult), `copy_baby_position` (upper_right / upper_left / infant / ...) |
| `talker_region` | `Video`, `Left`, `Top`, `Right`, `Bottom`: ROI of the partner's face in the cropped frame |

The coded part of each video lies between the leading and trailing silence of its audio track. The
manual codes are stretched (nearest frame) onto the video frames of that interval
(`smb/labels.py`).

## Running

```bash
export SMB_DATA_ROOT=/path/to/data
./run_all.sh            # everything except video processing, from the per-frame files
./run_all.sh --videos   # also the video-processing steps (slow)
```

Without `--videos`, the hand step reads the per-video landmark files (`*_pose_landmarks.csv`). To
start instead from the combined landmark table of the original analysis, set
`SMB_LEGACY_POSE_TABLE=/path/to/pose_landmarks_data.csv`.

All scripts are in `scripts/`; `python scripts/<name>.py --help` shows their options. Run
`build_split.py` first: every later step uses its infant-level split. The video-processing scripts
take `--videos "sub <ID> ep<N> <age>m" ...` to process selected videos only, `--max-frames N` for a
quick test and `--overwrite` to replace existing files. Per-frame files are written next to each video;
tables and figures go to `results/` (or `$SMB_RESULTS_ROOT`).

### 0. Dataset and split

```bash
python scripts/build_split.py
```

Lists the usable videos (excluding baby positions `together` and `adult`) and splits the infants 70 /
30 into training and test sets (seed 42), across both ages and all episodes. Output:
`$SMB_DATA_ROOT/splits/` (video list and split; contains participant IDs, not for publication) and
`results/dataset/table1.csv`.

### 1. Gaze

```bash
python scripts/gaze_estimate.py     # per frame: gaze end point and scleral area (video)
python scripts/gaze_tune.py         # closed-eye approach, threshold and smoothing on training infants
python scripts/gaze_table.py        # test results
```

| File | Columns |
|---|---|
| `{video}_gaze_results.csv` | `time_from_start`, `scaled_contour_area` (scleral area / eye area), `end_point_x`, `end_point_y` (gaze end point, pixels in the cropped frame), `y_pred` (raw label), `y_true` (manual: `face_gaze` / `gaze_shift` / `closed_eyes`) |
| `{video}_gaze_results_cleaned.csv` | as above plus `y_pred_cleaned` and `y_true_eval` (final labels of the selected configuration) and the selected configuration |
| `results/gaze/` | `selected_config.json`, threshold and smoothing sweeps, approach comparison, per-video metrics, Table 2 (gaze), results by age, label distribution |

### 2. Facial expression

```bash
python scripts/face_clip_scores.py  # per frame: CLIP smiling score (video)
python scripts/face_tune.py         # thresholds U, L and smoothing on training infants
python scripts/face_eval.py         # training and test results
python scripts/face_calibration.py  # per-video threshold calibration
```

| File | Columns |
|---|---|
| `{video}_results.csv` | `time_from_start`, `smiling_score` (CLIP probability of "smiling" vs "crying"; 0.5 if no face is found), `y_true` (manual: `neutral` / `smiling` / `frowning` / `other`) |
| `results/face/` | `selected_config.json`, `tuning_sweep.csv`, per-video and summary metrics, Table 2 (face), Table 3, Figure 3, calibration results |

Frame label: smiling if score > U, frowning if score < L, otherwise neutral; then smoothing.
`face_clip_scores.py --labels-only` rewrites `y_true` from the workbook without recomputing the scores.

### 3. Hand movement

```bash
python scripts/hand_pose.py         # per frame: right-arm landmarks (video)
python scripts/hand_features.py     # wrist velocity and movement diameter per segment
python scripts/hand_magnitude.py    # S / M / L / XL movement-magnitude classes
python scripts/hand_rf.py           # random forest on held-out infants
```

| File | Columns |
|---|---|
| `{video}_pose_landmarks.csv` | `<landmark>_x`, `_y`, `_z`, `_visibility` for shoulder, elbow, wrist and three hand landmarks (MediaPipe Pose, coordinates normalized to the cropped frame), `frame`, `sub_id`, `y_true` (manual: `rest` / `irregular` / `phasic` / `repetitive` / `hidden`) |
| `results/hand/segment_features.csv` | one row per segment: `mean_velocity_<landmark>`, `movement_diameter_<landmark>`, `sub_id`, `start_frame`, `activity` (manual movement type) |
| `results/hand/segment_magnitude.csv` | `sub_id`, `start_frame`, `q_velocity`, `q_diameter` (quartiles 0–3), `magnitude_class` |
| `results/hand/` | `magnitude_summary.json` (cut-points, class shares, sensitivity check), random-forest metrics, per-class results and confusion matrix |

Frames with hidden hands are excluded.

### 4. Vocal behavior, integration and associations

```bash
python scripts/extract_voice_labels.py   # manual vocal labels per frame (needs the videos for alignment)
python scripts/build_behavioral_data.py  # the four channels in common 30-frame windows
python scripts/build_episode_age_tables.py  # the same windows, one sheet per episode and age group
python scripts/hand_chi2.py              # chi-square tests, Cramer's V, residuals, Figure S1
```

| File | Columns |
|---|---|
| `{video}_voice_labels.csv` | `frame`, `label` (`silence` / `speech_like` / `non_speech`), `time` (s) |
| `results/integration/behavioral_data.csv` | one row per window: `sub_id`, `start_frame`, `voice_true`, `gaze_true`, `gaze_pred`, `face_true`, `face_pred`, `hand_true`, `hand_pred`, `combination_true`, `combination_pred` |
| `results/integration/behavioral_data_by_episodes_and_age_groups.xlsx` | one sheet per episode and age (`ep1_3m` ... `ep6_6m`) with the columns of `behavioral_data.csv` and `hand_pred` (quartile cell `V<velocity quartile>R<diameter quartile>`), `hand_pred_clustered` (S / M / L / XL), `hand_pred&other_true` (manual voice, gaze and face with automated hand) |
| `results/hand_associations/` | `chi2_results.csv` (χ², df, p, Cramér's V, N per test), `residuals.csv` (adjusted standardized residuals), Figure S1 |

## Main parameters

The values used in the paper. Parameters chosen on the training infants are written by the tuning
script to `selected_config.json` and read from there by the later steps; to change the search, edit
the grid in the tuning script.

| Parameter | Value in the paper | Where |
|---|---|---|
| Train / test split | 70 / 30 by infant, seed 42 | `scripts/build_split.py` (`--train-ratio`, `--seed`) |
| Excluded baby positions | `together`, `adult` | `scripts/build_split.py`, `EXCLUDED_POSITIONS` |
| Alignment of manual codes: silence threshold, minimum length | −100 dBFS, 900 ms | `smb/labels.py` |
| Gaze model | ETH-XGaze ResNet-18 | `models/`, `smb/gaze/estimator.py` |
| Gaze: partner-face ROI | per video | sheet `talker_region` |
| Gaze: closed-eye approach | B, closed eyes counted as gaze shift (selected among A / B / C) | `scripts/gaze_tune.py`; result in `results/gaze/selected_config.json` |
| Gaze: scleral-area threshold | 0.26 (searched 0.10–0.60, step 0.02) | `scripts/gaze_tune.py`, `threshold_candidates()` |
| Gaze: smoothing | none (searched: merge short runs, k-in-window) | `scripts/gaze_tune.py`, `smoothing_candidates()` |
| Face: CLIP model and text labels | `openai/clip-vit-large-patch14-336`; "smiling" vs "crying" | `smb/face/clip.py`, `MODEL_NAME`, `CANDIDATE_LABELS` |
| Face: upper / lower threshold U, L | 0.80 / 0.05 | `scripts/face_tune.py`, `GRID`; result in `results/face/selected_config.json` |
| Face: smoothing | merge runs shorter than 9 frames | `scripts/face_tune.py`, `GRID` |
| Hand: pose model | MediaPipe Pose, `static_image_mode=True`, `model_complexity=2` | `smb/hand/pose.py` |
| Hand: landmark used | right wrist (MediaPipe 16) | `smb/hand/__init__.py`, `scripts/hand_magnitude.py` |
| Hand: segment length, step | 30 frames, 10 frames (25 frames/s) | `smb/hand/features.py`, `N_TIME_STEPS`, `STEP`, `FPS` |
| Hand: magnitude classes | quartiles of velocity and diameter; class = floor((q_velocity + q_diameter) / 2) → S / M / L / XL | `scripts/hand_magnitude.py` |
| Random forest | scikit-learn defaults, `random_state=42`; features: wrist velocity and diameter | `scripts/hand_rf.py` (`--seed`), `FEATURES` |
| Integration window | 30 frames, step 10; most frequent label, only windows with 30 labeled frames | `scripts/build_behavioral_data.py`, `N_TIME_STEPS` |

## Paper results and the code that produces them

| Paper | Script | Output (in `results/`) |
|---|---|---|
| Table 1, dataset (228 videos, 14 / 6 infants) | `build_split.py` | `dataset/table1.csv` |
| Gaze: closed-eye approaches, threshold 0.26, no smoothing, training F1 0.59 / 73.1% | `gaze_tune.py` | `gaze/policy_comparison_train_test.csv`, `gaze/selected_config.json`, `gaze/threshold_sweep_train.csv`, `gaze/smoothing_search_train.csv` |
| Gaze test results, Table 2 (gaze columns), gaze shifts by age (22% vs 42%, F1 0.29 vs 0.57), gaze label distribution | `gaze_table.py` | `gaze/table2_gaze.csv`, `gaze/gaze_by_age_classes.csv`, `gaze/gaze_label_distribution.csv` |
| Face thresholds U = 0.80, L = 0.05, merge_short_sequences (9 frames); pooled training macro-F1 | `face_tune.py` | `face/selected_config.json`, `face/tuning_sweep.csv` |
| Face results (train / test per-video means), Table 2 (face columns), Table 3, Figure 3, face label distribution, "other" in 12 of 69 test videos | `face_eval.py` | `face/summary_by_split.csv`, `face/table2_face.csv`, `face/table3_per_class.csv`, `face/fig3_confusion_matrix.*`, `face/label_distribution.csv` |
| Per-video threshold calibration | `face_calibration.py` | `face/calibration_summary.json`, `face/calibration_per_video.csv` |
| Velocity / diameter cut-points, 80.8% on the diagonal, S/M/L/XL shares, 6.9% sensitivity check | `hand_magnitude.py` | `hand/magnitude_summary.json` |
| Random forest on held-out infants (84% vs 84.7% baseline, balanced accuracy 0.31, macro-F1 0.33) | `hand_rf.py` | `hand/rf_metrics.csv`, `hand/rf_per_class.csv`, `hand/rf_confusion_matrix.csv` |
| Automated vs manual movement (χ²(9) = 10,986.36, V = .24); associations with face, gaze, voice; Figure S1 | `hand_chi2.py` | `hand_associations/chi2_results.csv`, `hand_associations/residuals.csv`, `hand_associations/figS1_residuals.*` |
| Integrated 30-frame windows (basis of the multimodal analysis) | `build_behavioral_data.py` | `integration/behavioral_data.csv` |
| Integrated windows by episode and age group (input to Figure 4) | `build_episode_age_tables.py` | `integration/behavioral_data_by_episodes_and_age_groups.xlsx` |

The Supplementary Material, with Figure S1 and its notes, is in `paper/supplementary_material.pdf`;
the figure is regenerated by `hand_chi2.py`.

Figures 1 and 2 are schematic drawings. Figure 4 (multimodal anchors) was prepared separately from
`integration/behavioral_data_by_episodes_and_age_groups.xlsx` and is not produced by this code.

## Implementation notes

* **Leakage.** All tuning (gaze approach, threshold and smoothing; face thresholds and smoothing) uses
  training infants only; the split is by infant across both ages and all episodes. The movement
  magnitude quartiles are descriptive and use all segments (see the sensitivity check).
* **Metrics.** Unless stated otherwise, accuracy and macro-F1 are computed per video and averaged
  across videos. For the face, macro-F1 in a video is over the labels present in the manual or the
  automated labels, with manually coded "other" frames counted as errors. Face threshold selection
  and Table 3 pool frames across videos.
* **Faithful reproduction.** The video-processing code reproduces the computation that generated
  the published per-frame outputs, including two quirks that are kept on purpose: the gaze step draws
  text annotations on the frame before the gaze network sees it (top-left corner,
  `smb/gaze/estimator.py`), and the MediaPipe landmarks 18 / 20 / 22 are named thumb / pinky / index
  although MediaPipe defines them as pinky / index / thumb (only the wrist is used).
* **Reproducibility of the video steps.** Steps that start from the per-frame outputs reproduce the
  published numbers exactly. Re-running the video steps reproduces the pose landmarks and the face
  detections, landmarks and scleral areas exactly and the CLIP scores to within 3e-6. The gaze end
  points are shifted by up to 20 pixels relative to the published per-frame outputs (the original 2024
  code gives the same shift in the current environment, so it comes from library versions or
  hardware, not from this code); in the frames tested, the final gaze labels were identical.
* `hand_features.py --legacy-pose-table` rebuilds the segment features from the combined landmark
  table of the original analysis (bit-for-bit the same segments; feature values equal up to
  floating-point rounding, ≤ 2e-16).

## Data availability

The video recordings and manual annotations are not public, because they involve infants and their
caregivers and are covered by privacy and consent restrictions. This repository documents the method;
reproducing the results requires the data. The data are available from the corresponding author on
request, subject to ethical and institutional approval.

## Citation

> Levin-Asher, B., Lipsker, E., Shahar, S., & Kishon-Rabin, L. (in preparation). Towards automatic
> coding of pre-linguistic multi-modal behaviors in infants.

## License

The original code is licensed under the terms specified in the LICENSE file (see [LICENSE](LICENSE)).

Parts of `smb/gaze/geometry.py` are adapted from
[pytorch_mpiigaze_demo (ptgaze)](https://github.com/hysts/pytorch_mpiigaze_demo) (MIT License); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights listed in
[models/README.md](models/README.md) are not part of this repository and have their own terms.
