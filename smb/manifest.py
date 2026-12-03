"""Video manifest (one row per coded video) and the per-video files derived from each video."""
from pathlib import Path

import pandas as pd

from . import paths


def load_manifest(usable_only: bool = True, path=None) -> pd.DataFrame:
    """Manifest written by scripts/build_split.py. Adds `sub_id` = 'ep{episode}_sub{child_no:02d}',
    the identifier used for 30-frame segments (child_no = one infant at one age)."""
    m = pd.read_csv(path or paths.manifest_path())
    if usable_only:
        m = m[m['usable']].copy()
    m['sub_id'] = [f'ep{e}_sub{int(c):02d}' for e, c in zip(m.episode, m.child_no)]
    return m.reset_index(drop=True)


def video_path(row) -> Path:
    """mp4 path relative to the data root (the manifest stores the path it was built with)."""
    p = Path(row['mp4_path'])
    return paths.data_root() / p.parent.name / p.name


def video_stem(row) -> Path:
    # keep the exact file spelling, e.g. "sub 1234  ep3" (double space)
    return video_path(row).with_suffix('')


def gaze_results_path(row) -> Path:
    return Path(f'{video_stem(row)}_gaze_results.csv')


def gaze_cleaned_path(row) -> Path:
    return Path(f'{video_stem(row)}_gaze_results_cleaned.csv')


def face_results_path(row) -> Path:
    stem = video_stem(row)
    path = Path(f'{stem}_results.csv')
    if path.exists():
        return path
    # ep5 3m files are named "sub {ID} 3m ep5 - infant_results.csv"
    matches = sorted(stem.parent.glob(
        f"sub {row['raw_subject_id']} {row['age_months']}m ep{row['episode']}*_results.csv"))
    matches = [m for m in matches if not m.name.endswith('_gaze_results.csv')]
    return matches[0] if matches else path


def voice_labels_path(row) -> Path:
    return Path(f'{video_stem(row)}_voice_labels.csv')


def pose_path(row) -> Path:
    return Path(f'{video_stem(row)}_pose_landmarks.csv')
