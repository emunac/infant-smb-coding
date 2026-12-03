"""
Step F2 - facial-expression thresholds and smoothing (paper: "Hyperparameter Optimization and Temporal
Smoothing").

Grid search on the training videos only: upper threshold U in {0.70, ..., 0.95}, lower threshold L in
{0.05, ..., 0.30}, smoothing merge_short_sequences or k_in_window with window 5-15 frames (432
candidates). Unlabeled frames are dropped before thresholding and smoothing. The score of a candidate
is the macro-F1 over all training frames pooled across videos ('other' frames are kept and count as
errors); ties are broken by accuracy, then by grid order.

Input : {video}_results.csv (scripts/face_clip_scores.py), manifest
Output: results/face/tuning_sweep.csv, selected_config.json
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid

from smb import manifest, paths
from smb.face.classify import normalize_labels, predict

GRID = {
    'upper_bound': [0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
    'lower_bound': [0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
    'smoothing_method': ['merge_short_sequences', 'k_in_window'],
    'window_size': [5, 7, 9, 11, 13, 15],
}
_VIDEOS = []  # (scores, y_true) per training video, shared with worker processes


def load_videos(split):
    out = []
    for _, r in manifest.load_manifest().query('split == @split').iterrows():
        d = pd.read_csv(manifest.face_results_path(r), usecols=['smiling_score', 'y_true']).dropna(subset=['y_true'])
        if len(d):
            out.append((d.smiling_score.values, normalize_labels(d.y_true.values)))
    return out


def pooled_metrics(videos, params):
    y_true, y_pred = [], []
    for scores, truth in videos:
        y_pred.extend(predict(scores, params['upper_bound'], params['lower_bound'],
                              params['smoothing_method'], params['window_size']))
        y_true.extend(truth)
    return {'accuracy': accuracy_score(y_true, y_pred),
            'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0)}


def _evaluate(params):
    return {**params, **{f'train_{k}': v for k, v in pooled_metrics(_VIDEOS, params).items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    out = paths.results_dir('face')

    global _VIDEOS
    _VIDEOS = load_videos('train')
    grid = list(ParameterGrid(GRID))
    print(f'{len(grid)} candidates on {len(_VIDEOS)} training videos')
    with Pool(args.workers) as pool:
        rows = pool.map(_evaluate, grid)  # keeps grid order

    sweep = pd.DataFrame(rows)
    sweep['grid_order'] = range(len(sweep))
    sweep = sweep.sort_values(['train_macro_f1', 'train_accuracy', 'grid_order'],
                              ascending=[False, False, True]).reset_index(drop=True)
    sweep['rank'] = range(1, len(sweep) + 1)
    sweep.to_csv(out / 'tuning_sweep.csv', index=False)

    best = sweep.iloc[0]
    selected = {k: (best[k].item() if hasattr(best[k], 'item') else best[k]) for k in GRID}
    json.dump({'selected_params': selected,
               'train_pooled': {'accuracy': float(best.train_accuracy), 'macro_f1': float(best.train_macro_f1)},
               'test_pooled': pooled_metrics(load_videos('test'), selected)},
              open(out / 'selected_config.json', 'w'), indent=2)
    print(json.dumps(json.load(open(out / 'selected_config.json')), indent=2))


if __name__ == '__main__':
    main()
