"""
Step F3 - facial-expression results with the selected configuration (paper: "Facial Expression"
results, Table 2 face columns, Table 3, Figure 3, label distribution in Methods).

Per-video metrics (Table 2 and the train/test summary in the text): accuracy, and macro-F1 over the
labels present in that video in either the manual or the automated labels. Frames manually labeled
"other" are kept: the pipeline never predicts it, so "other" contributes F1 = 0 in videos where it
occurs. Scores are averaged across videos.
Pooled metrics (Table 3, Figure 3): over all test frames.

Input : {video}_results.csv, results/face/selected_config.json (scripts/face_tune.py)
Output: results/face/ per_video.csv, summary_by_split.csv, table2_face.csv, table3_per_class.csv,
        label_distribution.csv, fig3_confusion_matrix.{png,pdf}
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from smb import manifest, paths
from smb.face.classify import FROWNING, NEUTRAL, SMILING, normalize_labels, predict


def main():
    out = paths.results_dir('face')
    p = json.load(open(out / 'selected_config.json'))['selected_params']
    print('config:', p)

    rows, frames = [], []
    for _, v in manifest.load_manifest().iterrows():
        d = pd.read_csv(manifest.face_results_path(v), usecols=['smiling_score', 'y_true']).dropna(subset=['y_true'])
        y_true = normalize_labels(d.y_true.values)
        y_pred = predict(d.smiling_score.values, p['upper_bound'], p['lower_bound'], p['smoothing_method'],
                         p['window_size'])
        rows.append(dict(video_key=v.video_key, split=v.split, age_months=v.age_months, episode=v.episode,
                         n_frames=len(d), has_other=bool((y_true == 'other').any()),
                         accuracy=accuracy_score(y_true, y_pred),
                         macro_f1=f1_score(y_true, y_pred, average='macro', zero_division=0)))
        frames.append(pd.DataFrame(dict(split=v.split, y_true=y_true, y_pred=y_pred)))
    per_video, frames = pd.DataFrame(rows), pd.concat(frames, ignore_index=True)

    summary = per_video.groupby('split').agg(n_videos=('video_key', 'count'),
                                             videos_with_other=('has_other', 'sum'),
                                             accuracy=('accuracy', 'mean'), macro_f1=('macro_f1', 'mean')).round(4)

    test = per_video[per_video.split == 'test']

    def agg(g):
        return pd.Series({'n_videos': len(g), 'accuracy': g.accuracy.mean(), 'macro_f1': g.macro_f1.mean()})

    table2 = pd.concat([
        test.groupby('age_months').apply(agg).rename(index=lambda a: f'{a} months'),
        test.groupby('episode').apply(agg).rename(index=lambda e: f'Episode {e}'),
        agg(test).to_frame('Overall').T,
    ]).round(3).astype({'n_videos': int})

    tf = frames[frames.split == 'test']
    classes = [NEUTRAL, SMILING, FROWNING]
    pr, rc, f1, sup = precision_recall_fscore_support(tf.y_true, tf.y_pred, labels=classes, zero_division=0)
    table3 = pd.DataFrame(dict(expression=classes, precision=pr, recall=rc, f1=f1, support=sup)).round(2)
    dist = (frames.y_true.value_counts(normalize=True) * 100).round(2).rename('percent_of_frames')

    # Figure 3: confusion matrix on the test frames (rows: manual label, columns: prediction)
    cm_labels = [FROWNING, NEUTRAL, SMILING]
    cm = confusion_matrix(tf.y_true, tf.y_pred, labels=cm_labels)
    cm_pct = confusion_matrix(tf.y_true, tf.y_pred, labels=cm_labels, normalize='true') * 100
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=cm_labels)
    disp.plot(cmap='Blues', values_format='d')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            disp.text_[i, j].set_text(f'{cm[i, j]}\n({cm_pct[i, j]:.1f}%)')
    plt.ylabel('Manual Label')
    plt.xlabel('Predicted Label')
    for ext in ('png', 'pdf'):
        plt.savefig(out / f'fig3_confusion_matrix.{ext}', dpi=300, bbox_inches='tight')
    pd.DataFrame(cm, index=[f'true_{l}' for l in cm_labels], columns=[f'pred_{l}' for l in cm_labels]
                 ).to_csv(out / 'fig3_confusion_matrix.csv')

    per_video.to_csv(out / 'per_video.csv', index=False)
    summary.to_csv(out / 'summary_by_split.csv')
    table2.to_csv(out / 'table2_face.csv')
    table3.to_csv(out / 'table3_per_class.csv', index=False)
    dist.to_csv(out / 'label_distribution.csv')
    for title, t in [('Per-video means by split', summary), ('Table 2 (face, test)', table2),
                     ('Table 3 (pooled test frames)', table3), ('Figure 3 counts', pd.DataFrame(cm, cm_labels, cm_labels)),
                     ('Manual label distribution, % of frames', dist)]:
        print(f'\n{title}\n{t.to_string()}')


if __name__ == '__main__':
    main()
