#!/usr/bin/env bash
# Reproduce all results of the paper. Requires SMB_DATA_ROOT (see README.md).
#   ./run_all.sh            analysis steps only (from the per-video outputs already in the data folder)
#   ./run_all.sh --videos   also the video-processing steps (slow; a GPU is recommended)
set -euo pipefail
cd "$(dirname "$0")"
: "${SMB_DATA_ROOT:?set SMB_DATA_ROOT to the data folder}"

python scripts/build_split.py                 # Table 1, infant-level split

if [[ "${1:-}" == "--videos" ]]; then
    python scripts/extract_voice_labels.py    # manual vocal labels per frame
    python scripts/gaze_estimate.py           # per-frame gaze end point and scleral area
    python scripts/face_clip_scores.py        # per-frame CLIP smiling score
    python scripts/hand_pose.py               # per-frame right-arm landmarks
fi

python scripts/gaze_tune.py                   # closed-eye approach, threshold, smoothing (train)
python scripts/gaze_table.py                  # Table 2 (gaze), gaze results by age

python scripts/face_tune.py                   # thresholds and smoothing (train)
python scripts/face_eval.py                   # Table 2 (face), Table 3, Figure 3
python scripts/face_calibration.py            # per-video threshold calibration

# wrist velocity and movement diameter per segment; from the per-video landmark files, or from the
# combined landmark table of the original analysis if SMB_LEGACY_POSE_TABLE is set
python scripts/hand_features.py ${SMB_LEGACY_POSE_TABLE:+--legacy-pose-table "$SMB_LEGACY_POSE_TABLE"}
python scripts/hand_magnitude.py              # S/M/L/XL classes, cut-points, sensitivity check
python scripts/hand_rf.py                     # random forest, held-out infants

python scripts/build_behavioral_data.py       # align the four channels in 30-frame windows
python scripts/build_episode_age_tables.py    # integrated windows by episode and age group
python scripts/hand_chi2.py                   # chi-square tests, Cramer's V, Figure S1
