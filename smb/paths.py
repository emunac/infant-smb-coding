"""
Locations of data, models and results.

The video data and manual annotations are not public. Point SMB_DATA_ROOT at a folder with the
layout described in README.md ("Data layout"):

    $SMB_DATA_ROOT/
        behavior report.xlsx          manual annotations and per-video metadata
        ep{1..6} {3,6}m/*.mp4         videos; per-video outputs are written next to each video
        splits/                       video manifest and infant-level split (scripts/build_split.py)
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Path:
    root = os.environ.get('SMB_DATA_ROOT')
    if not root:
        raise RuntimeError('Set SMB_DATA_ROOT to the data folder (see README.md, "Data layout").')
    return Path(root).expanduser().resolve()


def report_path() -> Path:
    return data_root() / 'behavior report.xlsx'


def splits_dir() -> Path:
    return Path(os.environ.get('SMB_SPLITS_DIR', data_root() / 'splits'))


def manifest_path() -> Path:
    return splits_dir() / 'video_manifest_v2.csv'


def results_dir(name: str) -> Path:
    root = Path(os.environ.get('SMB_RESULTS_ROOT', REPO_ROOT / 'results'))
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    return path


MODELS_DIR = Path(os.environ.get('SMB_MODELS_DIR', REPO_ROOT / 'models'))
