"""
Step H3 - movement-magnitude classes S/M/L/XL (paper: "Movement Quantification" and "Classification of
Movement Magnitude").

Wrist mean velocity and movement diameter are each split into quartiles over all segments (training
and test infants; the classes are descriptive, not a predictive classifier). A segment's class is the
nearest diagonal cell of the 4x4 quartile grid, ties to the lower class:
    class = floor((q_velocity + q_diameter) / 2)   (0..3 -> S, M, L, XL)
Also: share of segments on / off the diagonal, class distribution, and the sensitivity check of
deriving the cut-points from training infants only.

Input : results/hand/segment_features.csv (scripts/hand_features.py), manifest
Output: results/hand/segment_magnitude.csv, magnitude_summary.json
"""
import json

import numpy as np
import pandas as pd

from smb import manifest, paths

VEL, DIAM = 'mean_velocity_wrist', 'movement_diameter_wrist'
CLASSES = np.array(['S', 'M', 'L', 'XL'])


def cut_points(values):
    return np.quantile(values, [0.25, 0.5, 0.75])


def quartile(values, cuts):
    return np.searchsorted(cuts, values, side='left')  # (-inf, c1], (c1, c2], (c2, c3], (c3, inf)


def classify(df, vel_cuts, diam_cuts):
    qv, qd = quartile(df[VEL].values, vel_cuts), quartile(df[DIAM].values, diam_cuts)
    return qv, qd, CLASSES[(qv + qd) // 2]


def main():
    out = paths.results_dir('hand')
    df = pd.read_csv(out / 'segment_features.csv').dropna(subset=[VEL, DIAM])
    df = df.merge(manifest.load_manifest()[['sub_id', 'split']], on='sub_id', how='left', validate='many_to_one')
    assert df.split.notna().all(), 'segments without a split'

    vel_cuts, diam_cuts = cut_points(df[VEL]), cut_points(df[DIAM])
    qv, qd, cls = classify(df, vel_cuts, diam_cuts)
    gap = np.abs(qv - qd)
    train = df[df.split == 'train']
    _, _, cls_train = classify(df, cut_points(train[VEL]), cut_points(train[DIAM]))

    summary = {
        'n_segments': int(len(df)),
        'velocity_cut_points': np.round(vel_cuts, 3).tolist(),
        'diameter_cut_points': np.round(diam_cuts, 3).tolist(),
        'pct_diagonal': round(100 * np.mean(gap == 0), 2),
        'pct_one_quartile_off': round(100 * np.mean(gap == 1), 2),
        'pct_two_or_more_off': round(100 * np.mean(gap >= 2), 3),
        'class_distribution_pct': {c: round(100 * np.mean(cls == c), 1) for c in CLASSES},
        'sensitivity_train_only_cut_points': {
            'velocity_cut_points': np.round(cut_points(train[VEL]), 3).tolist(),
            'diameter_cut_points': np.round(cut_points(train[DIAM]), 3).tolist(),
            'pct_segments_changing_class': round(100 * np.mean(cls != cls_train), 2),
        },
    }
    pd.DataFrame(dict(sub_id=df.sub_id, start_frame=df.start_frame, q_velocity=qv, q_diameter=qd,
                      magnitude_class=cls)).to_csv(out / 'segment_magnitude.csv', index=False)
    json.dump(summary, open(out / 'magnitude_summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
