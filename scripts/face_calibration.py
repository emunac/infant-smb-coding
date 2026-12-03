"""
Step F4 - exploratory per-video threshold calibration (paper: "Per-Video Threshold Calibration" and
"Evaluation of Per-Video Threshold Calibration").

For each held-out test video, 20 frames are sampled by smiling score: one frame per 0.04-wide bin in
[0, 0.4] and in [0.6, 1.0] (the frame closest to the bin center). With their manual labels:
    L = midpoint between the highest score of a 'frowning' frame and the lowest of a 'neutral' frame
    U = midpoint between the highest score of a 'neutral' frame and the lowest of a 'smiling' frame
falling back to the global thresholds when a class is missing (both revert if L >= U). Calibrated and
global thresholds are compared pooled over test frames (95% CI: bootstrap over videos) and per video.

Input : {video}_results.csv, results/face/selected_config.json
Output: results/face/calibration_per_video.csv, calibration_summary.json
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from smb import manifest, paths
from smb.face.classify import FROWNING, NEUTRAL, OTHER, SMILING, merge_short_sequences, normalize_labels, predict_labels

LOW_RANGE, HIGH_RANGE, N_BINS = (0.0, 0.4), (0.6, 1.0), 10
LABELS = [FROWNING, NEUTRAL, SMILING, OTHER]
N_BOOT = 10000


def sample_frames(df, score_range):
    low, high = score_range
    edges = np.linspace(low, high, N_BINS + 1)
    picked = []
    for i in range(N_BINS):
        last = i == N_BINS - 1
        b = df[(df.smiling_score >= edges[i]) & ((df.smiling_score <= edges[i + 1]) if last else
                                                  (df.smiling_score < edges[i + 1]))]
        if len(b):
            picked.append(b.loc[(b.smiling_score - (edges[i] + edges[i + 1]) / 2).abs().idxmin()])
    return pd.DataFrame(picked) if picked else df.head(0)


def midpoint(sample, upper_label, lower_label, fallback):
    """Midpoint between max score of upper_label and min score of lower_label (fallback if missing)."""
    a = sample.loc[sample.label == upper_label, 'smiling_score']
    b = sample.loc[sample.label == lower_label, 'smiling_score']
    if a.empty or b.empty:
        return float(fallback), True, False
    return float((a.max() + b.min()) / 2), False, bool(a.max() >= b.min())


def metrics_from_confusion(cm):
    """Accuracy and macro-F1 over labels present in manual or automated labels."""
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return {'accuracy': tp.sum() / cm.sum(), 'macro_f1': f1[denom > 0].mean()}


def main():
    out = paths.results_dir('face')
    p = json.load(open(out / 'selected_config.json'))['selected_params']
    assert p['smoothing_method'] == 'merge_short_sequences'
    L0, U0, win = p['lower_bound'], p['upper_bound'], int(p['window_size'])

    rows, cms = [], {'global': [], 'calibrated': []}
    for _, v in manifest.load_manifest().query('split == "test"').iterrows():
        d = pd.read_csv(manifest.face_results_path(v), usecols=['smiling_score', 'y_true']).dropna(subset=['y_true'])
        d['label'] = normalize_labels(d.y_true.str.strip().str.lower().values)
        low = sample_frames(d[d.smiling_score.between(*LOW_RANGE)], LOW_RANGE)
        high = sample_frames(d[d.smiling_score.between(*HIGH_RANGE)], HIGH_RANGE)
        L, L_fallback, L_overlap = midpoint(low, FROWNING, NEUTRAL, L0)  # from the 10 low-score frames
        U, U_fallback, U_overlap = midpoint(high, NEUTRAL, SMILING, U0)  # from the 10 high-score frames
        if L >= U:
            L, U = float(L0), float(U0)
        row = dict(video_key=v.video_key, L=L, U=U, L_calibrated=not L_fallback, U_calibrated=not U_fallback,
                   L_overlap=L_overlap, U_overlap=U_overlap, n_calibration_frames=len(low) + len(high))
        for name, (lo, up) in {'global': (L0, U0), 'calibrated': (L, U)}.items():
            y_pred = merge_short_sequences(np.asarray(predict_labels(d.smiling_score.values, up, lo)), win)
            cm = confusion_matrix(d.label, y_pred, labels=LABELS)
            cms[name].append(cm)
            row.update({f'{k}_{name}': val for k, val in metrics_from_confusion(cm).items()})
        rows.append(row)
    per_video = pd.DataFrame(rows)
    cms = {k: np.stack(v) for k, v in cms.items()}

    pooled = {k: metrics_from_confusion(cm.sum(axis=0)) for k, cm in cms.items()}
    rng = np.random.default_rng(0)
    boot = {'accuracy': [], 'macro_f1': []}
    for _ in range(N_BOOT):
        s = rng.integers(0, len(per_video), len(per_video))
        b = {k: metrics_from_confusion(cm[s].sum(axis=0)) for k, cm in cms.items()}
        for m in boot:
            boot[m].append(b['calibrated'][m] - b['global'][m])

    rng = np.random.default_rng(0)
    per_video_delta = {}
    for m in ['accuracy', 'macro_f1']:
        d = (per_video[f'{m}_calibrated'] - per_video[f'{m}_global']).to_numpy()
        means = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
        per_video_delta[m] = {'mean_delta': d.mean(), 'ci95': [np.percentile(means, 2.5), np.percentile(means, 97.5)]}

    summary = {
        'global_thresholds': {'L': L0, 'U': U0},
        'pooled': {k: {m: round(float(x), 4) for m, x in v.items()} for k, v in pooled.items()},
        'pooled_delta_ci95': {m: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
                              for m, v in boot.items()},
        'per_video_delta': {m: {'mean_delta': round(float(v['mean_delta']), 4),
                                'ci95': [round(float(x), 4) for x in v['ci95']]} for m, v in per_video_delta.items()},
        'n_videos': len(per_video),
        'n_L_calibrated': int(per_video.L_calibrated.sum()),
        'n_U_calibrated': int(per_video.U_calibrated.sum()),
        'n_L_overlapping': int(per_video.L_overlap.sum()),
        'n_U_overlapping': int(per_video.U_overlap.sum()),
    }
    per_video.to_csv(out / 'calibration_per_video.csv', index=False)
    json.dump(summary, open(out / 'calibration_summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
