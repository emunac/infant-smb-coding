"""
Step G2 - closed-eye handling, threshold and smoothing selection for gaze (paper: "Pipeline
Optimization and Sclera Integration"; results "Gaze").

Frame labels are re-derived from the per-frame gaze end point and the partner-face ROI
(face_gaze if the end point is inside the ROI, else gaze_shift) and the scleral area:
    A  keep_closed:          scleral area < threshold -> closed_eyes (3 labels)
    B  map_closed_to_shift:  as A, then closed_eyes -> gaze_shift in prediction and manual label
    C  ignore_scaled_area:   end point only; manual closed_eyes -> gaze_shift
For A and B the threshold (0.10-0.60, step 0.02) is chosen first without smoothing, then the
smoothing (none, merge_short_sequences, k_in_window). Selection metric: macro-F1 per video, averaged
over training videos. The approach with the best training score is the final configuration.

Input : {video}_gaze_results.csv (scripts/gaze_estimate.py), manifest, talker_region sheet
Output: results/gaze/ (sweeps, per-video metrics, selected_config.json) and, unless --no-write-cleaned,
        {video}_gaze_results_cleaned.csv next to each video (final frame labels, used downstream).
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from smb import manifest, paths, report

FACE_GAZE, GAZE_SHIFT, CLOSED_EYES = 'face_gaze', 'gaze_shift', 'closed_eyes'
POLICIES = ['policy_a_keep_closed', 'policy_b_map_closed_to_shift', 'policy_c_ignore_scaled_area']
VALID = ['y_true', 'scaled_contour_area', 'end_point_x', 'end_point_y']


def threshold_candidates():
    return [round(x, 3) for x in np.arange(0.10, 0.601, 0.02).tolist()]


def smoothing_candidates():
    cands = [('none', {})]
    cands += [('merge_short_sequences', {'min_sequence_length': n}) for n in [3, 5, 8, 10, 15]]
    cands += [('smooth_k_in_window', {'window_size': w, 'k': k}) for w in [5, 9, 15] for k in [1, 2, 3, 4, 5, 7]
              if k <= w]
    return cands


def merge_short_sequences(labels, min_len):
    """Replace runs shorter than min_len by the preceding label (the following one at the start)."""
    if min_len <= 1 or len(labels) < min_len:
        return list(labels)
    out, n, start = list(labels), len(labels), 0
    while start < n:
        end = start + 1
        while end < n and out[end] == out[start]:
            end += 1
        if end - start < min_len:
            left = out[start - 1] if start > 0 else None
            right = out[end] if end < n else None
            fill = left if left is not None else (right if right is not None else out[start])
            out[start:end] = [fill] * (end - start)
        start = end
    return out


def k_in_window(labels, window_size, k, dominant=FACE_GAZE):
    """Centered window: a frame becomes `dominant` if more than k frames in its window are dominant."""
    if window_size <= 1 or len(labels) < window_size:
        return list(labels)
    arr, half = np.array(labels), window_size // 2
    return [dominant if np.sum(arr[max(0, i - half):i + half + 1] == dominant) > k else labels[i]
            for i in range(len(labels))]


def smooth(labels, name, params):
    if name == 'none':
        return list(labels)
    if name == 'merge_short_sequences':
        return merge_short_sequences(labels, params['min_sequence_length'])
    if name == 'smooth_k_in_window':
        return k_in_window(labels, params['window_size'], params['k'])
    raise ValueError(name)


def policy_labels(df, policy, threshold, roi):
    x, y = df.end_point_x.astype(float).values, df.end_point_y.astype(float).values
    if roi is None:
        pred = [GAZE_SHIFT] * len(df)
    else:
        left, top, right, bottom = roi
        pred = [FACE_GAZE if left <= a <= right and top <= b <= bottom else GAZE_SHIFT for a, b in zip(x, y)]
    true = df.y_true.astype(str).tolist()
    if policy != 'policy_c_ignore_scaled_area':
        closed = df.scaled_contour_area.astype(float).values < threshold
        pred = [CLOSED_EYES if c else p for p, c in zip(pred, closed)]
    if policy != 'policy_a_keep_closed':
        pred = [GAZE_SHIFT if p == CLOSED_EYES else p for p in pred]
        true = [GAZE_SHIFT if t == CLOSED_EYES else t for t in true]
    return true, pred


def video_metrics(y_true, y_pred, labels):
    p, r, f1, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    m = {'accuracy': float(np.mean(np.array(y_true) == np.array(y_pred))), 'macro_f1': float(np.mean(f1))}
    for i, lab in enumerate(labels):
        m.update({f'precision_{lab}': p[i], f'recall_{lab}': r[i], f'f1_{lab}': f1[i], f'support_{lab}': s[i]})
        for j, lab2 in enumerate(labels):
            m[f'cm_{lab}_as_{lab2}'] = cm[i, j]
    return m


class GazeData:
    def __init__(self, videos):
        self.videos = videos
        self.frames = {r.video_key: pd.read_csv(manifest.gaze_results_path(r)).dropna(subset=VALID)
                       for _, r in videos.iterrows()}
        self.rois = {k: report.talker_roi(k) for k in self.frames}

    def evaluate(self, split, policy, threshold, smoothing, params):
        labels = [FACE_GAZE, GAZE_SHIFT, CLOSED_EYES] if policy == 'policy_a_keep_closed' else [FACE_GAZE, GAZE_SHIFT]
        rows = []
        for _, r in self.videos[self.videos.split == split].iterrows():
            df = self.frames[r.video_key]
            if df.empty:
                continue
            y_true, y_pred = policy_labels(df, policy, threshold, self.rois[r.video_key])
            y_pred = smooth(y_pred, smoothing, params)
            rows.append({'split': split, 'policy': policy, 'threshold': threshold, 'smoothing_name': smoothing,
                         'smoothing_params': json.dumps(params, sort_keys=True), 'video_key': r.video_key,
                         'child_id': r.child_id, 'episode': r.episode, 'age_months': r.age_months,
                         **video_metrics(y_true, y_pred, labels)})
        per_video = pd.DataFrame(rows)
        metric_cols = [c for c in per_video.columns if c.split('_')[0] in
                       ('accuracy', 'macro', 'precision', 'recall', 'f1', 'support', 'cm')]
        return per_video[metric_cols].mean().to_dict(), per_video


def tune(data, policy):
    thresholds = [None] if policy == 'policy_c_ignore_scaled_area' else threshold_candidates()
    t_rows = []
    for t in thresholds:
        agg, _ = data.evaluate('train', policy, t, 'none', {})
        t_rows.append({'policy': policy, 'threshold': t, 'macro_f1': agg['macro_f1'], 'accuracy': agg['accuracy']})
    t_df = pd.DataFrame(t_rows)
    best_t = t_df.sort_values('macro_f1', ascending=False).iloc[0]['threshold']
    best_t = None if pd.isna(best_t) else float(best_t)
    s_rows = []
    for name, params in smoothing_candidates():
        agg, _ = data.evaluate('train', policy, best_t, name, params)
        s_rows.append({'policy': policy, 'threshold': best_t, 'smoothing_name': name,
                       'smoothing_params': json.dumps(params, sort_keys=True),
                       'macro_f1': agg['macro_f1'], 'accuracy': agg['accuracy']})
    s_df = pd.DataFrame(s_rows)
    best = s_df.sort_values('macro_f1', ascending=False).iloc[0]
    config = {'policy': policy, 'threshold': best_t, 'smoothing_name': best.smoothing_name,
              'smoothing_params': json.loads(best.smoothing_params), 'train_macro_f1': float(best.macro_f1)}
    return config, t_df, s_df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--no-write-cleaned', action='store_true')
    args = ap.parse_args()
    out = paths.results_dir('gaze')

    videos = manifest.load_manifest()
    for col in ['child_id', 'raw_subject_id']:
        assert videos.groupby(col).split.nunique().max() == 1, f'leakage across splits ({col})'
    data = GazeData(videos)

    configs, t_all, s_all, summary, per_video = {}, [], [], [], []
    for policy in POLICIES:
        cfg, t_df, s_df = tune(data, policy)
        configs[policy] = cfg
        t_all.append(t_df)
        s_all.append(s_df)
        row = {**cfg, 'smoothing_params': json.dumps(cfg['smoothing_params'])}
        for split in ['train', 'test']:
            agg, pv = data.evaluate(split, policy, cfg['threshold'], cfg['smoothing_name'], cfg['smoothing_params'])
            per_video.append(pv)
            row.update({f'{split}_{k}': v for k, v in agg.items()
                        if k in ('accuracy', 'macro_f1') or k.startswith(('recall_', 'f1_'))})
            row[f'{split}_num_videos'] = len(pv)
        summary.append(row)

    comparison = pd.DataFrame(summary).sort_values('train_macro_f1', ascending=False)
    selected = comparison.iloc[0]['policy']
    pd.concat(t_all).to_csv(out / 'threshold_sweep_train.csv', index=False)
    pd.concat(s_all).to_csv(out / 'smoothing_search_train.csv', index=False)
    comparison.to_csv(out / 'policy_comparison_train_test.csv', index=False)
    pd.concat(per_video).to_csv(out / 'per_video_metrics.csv', index=False)
    json.dump({'selection_metric': 'macro_f1 averaged over training videos', 'selected_policy': selected,
               'selected_policy_config': configs[selected], 'all_policy_configs': configs},
              open(out / 'selected_config.json', 'w'), indent=2)
    print(comparison[['policy', 'threshold', 'smoothing_name', 'train_macro_f1', 'train_accuracy',
                      'test_macro_f1', 'test_accuracy']].to_string(index=False))
    print(f'\nselected: {selected} {configs[selected]}')

    if not args.no_write_cleaned:
        cfg = configs[selected]
        for _, r in videos.iterrows():
            df = pd.read_csv(manifest.gaze_results_path(r))
            valid = df[VALID].notna().all(axis=1)
            df['y_pred_cleaned'] = np.nan
            if valid.any():
                y_true, y_pred = policy_labels(df[valid], cfg['policy'], cfg['threshold'], data.rois[r.video_key])
                y_pred = smooth(y_pred, cfg['smoothing_name'], cfg['smoothing_params'])
                df.loc[valid, 'y_true_eval'] = y_true
                df.loc[valid, 'y_pred_cleaned'] = y_pred
            df['cleaned_policy'] = cfg['policy']
            df['cleaned_threshold'] = cfg['threshold']
            df['cleaned_smoothing_name'] = cfg['smoothing_name']
            df['cleaned_smoothing_params'] = json.dumps(cfg['smoothing_params'], sort_keys=True)
            df.to_csv(manifest.gaze_cleaned_path(r), index=False)
        print(f'wrote {len(videos)} *_gaze_results_cleaned.csv files')


if __name__ == '__main__':
    main()
