"""
Step G3 - gaze results on the held-out test set (paper: Table 2 gaze columns and the gaze results text).

Uses results/gaze/per_video_metrics.csv from scripts/gaze_tune.py (selected configuration, test videos):
    Table 2  mean per-video accuracy and macro-F1 by age and episode, and overall
    by age   mean per-video share of gaze-shift frames and gaze-shift / face-gaze F1
Also the manual gaze label distribution over all frames of all usable videos.

Output: results/gaze/table2_gaze.csv, gaze_by_age_classes.csv, gaze_label_distribution.csv
"""
import json

import pandas as pd

from smb import manifest, paths


def main():
    out = paths.results_dir('gaze')
    selected = json.load(open(out / 'selected_config.json'))['selected_policy']
    pv = pd.read_csv(out / 'per_video_metrics.csv')
    test = pv[(pv.policy == selected) & (pv.split == 'test')].copy()

    def agg(g):
        return pd.Series({'n_videos': len(g), 'accuracy': g.accuracy.mean(), 'macro_f1': g.macro_f1.mean()})

    table2 = pd.concat([
        test.groupby('age_months').apply(agg).rename(index=lambda a: f'{a} months'),
        test.groupby('episode').apply(agg).rename(index=lambda e: f'Episode {e}'),
        agg(test).to_frame('Overall').T,
    ]).round(3).astype({'n_videos': int})
    table2.to_csv(out / 'table2_gaze.csv')

    test['gaze_shift_share'] = test.support_gaze_shift / (test.support_gaze_shift + test.support_face_gaze)
    by_age = test.groupby('age_months')[['gaze_shift_share', 'f1_gaze_shift', 'f1_face_gaze']].mean().round(3)
    by_age.to_csv(out / 'gaze_by_age_classes.csv')

    no_shift = test[(test.support_gaze_shift == 0)]
    note = ''
    if len(no_shift):
        pred_shift = no_shift.cm_face_gaze_as_gaze_shift > 0
        note = (f'{len(no_shift)} test video(s) without manual gaze shifts; gaze shift predicted in '
                f'{int(pred_shift.sum())} of them (F1 = 0 for gaze shift in those videos).')

    frames = []
    for _, r in manifest.load_manifest().iterrows():
        frames.append(pd.read_csv(manifest.gaze_results_path(r), usecols=['y_true']).y_true.dropna())
    frames = pd.concat(frames)
    dist = (frames.value_counts(normalize=True) * 100).round(2).rename('percent_of_frames')
    dist.to_csv(out / 'gaze_label_distribution.csv')

    print(f'Table 2 (gaze, test, policy {selected})\n{table2.to_string()}')
    print(f'\nBy age (means of per-video values)\n{by_age.to_string()}')
    if note:
        print('\n' + note)
    print(f'\nManual gaze labels, % of frames\n{dist.to_string()}')


if __name__ == '__main__':
    main()
