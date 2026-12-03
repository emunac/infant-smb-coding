"""
Wrist movement features per 30-frame segment (paper: "Movement Quantification").

Frames without detected landmarks or without a manual label are dropped; frames manually coded as
hidden are excluded. Segments: 30 frames, step 10, kept only when the 30 frames are
consecutive. For each landmark:
    mean_velocity     mean frame-to-frame displacement x 25 fps (normalized frame units per second)
    movement_diameter maximum distance between any two positions in the segment
The segment's manual movement label is the most frequent label in the segment.
"""
import numpy as np
import pandas as pd

from . import LANDMARKS

N_TIME_STEPS, STEP, FPS = 30, 10, 25


def clean_pose_table(pose: pd.DataFrame) -> pd.DataFrame:
    """pose: one row per video frame with sub_id, frame, y_true and the landmark columns."""
    df = pose.dropna().copy()
    df['frame'] = df['frame'].astype(int)
    df = df.sort_values(['sub_id', 'frame'])
    df = df.drop(columns=[c for c in df.columns if c.endswith('_z') or c.endswith('_visibility')])
    # displacement from the previous detected frame of the same video (computed before removing
    # hidden frames, as in the original analysis)
    for name in LANDMARKS:
        for c in ('x', 'y'):
            df[f'{name}_{c}_prev'] = df.groupby('sub_id')[f'{name}_{c}'].shift(1)
    return df[df['y_true'] != 'hidden']


def max_distance(x: np.ndarray, y: np.ndarray) -> float:
    i, j = np.triu_indices(len(x), k=1)
    return float(np.sqrt((x[j] - x[i]) ** 2 + (y[j] - y[i]) ** 2).max())


def segment_features(clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sub_id, d in clean.groupby('sub_id'):
        frames = d['frame'].to_numpy()
        for i in range(0, len(d) - N_TIME_STEPS, STEP):
            seg = d.iloc[i:i + N_TIME_STEPS]
            if np.diff(frames[i:i + N_TIME_STEPS]).mean() != 1:
                continue
            row = {}
            for name in LANDMARKS:
                x, y = seg[f'{name}_x'].to_numpy(), seg[f'{name}_y'].to_numpy()
                step = np.sqrt((x - seg[f'{name}_x_prev'].to_numpy()) ** 2 + (y - seg[f'{name}_y_prev'].to_numpy()) ** 2)
                row[f'mean_velocity_{name}'] = np.nanmean(step) * FPS
                row[f'movement_diameter_{name}'] = max_distance(x, y)
            row.update(sub_id=sub_id, start_frame=int(frames[i]), activity=seg['y_true'].mode().values[0])
            rows.append(row)
    return pd.DataFrame(rows)
