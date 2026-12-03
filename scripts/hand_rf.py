"""
Step H4 - can wrist velocity and movement diameter predict the manually coded movement types?
(paper: "Relationship Between Automated Movement Magnitude and Manually Coded Movement Types")

Random forest (scikit-learn defaults, random_state=42) on two features per segment, target = manual
movement type (phasic / irregular / repetitive / rest). Training and test infants follow the
infant-level split, so all recordings of an infant are in one partition. Baseline: always predicting
the most frequent training class.

Input : results/hand/segment_features.csv, manifest
Output: results/hand/rf_metrics.csv, rf_per_class.csv, rf_confusion_matrix.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from smb import manifest, paths

FEATURES = ['mean_velocity_wrist', 'movement_diameter_wrist']
CLASSES = ['phasic', 'irregular', 'repetitive', 'rest']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    out = paths.results_dir('hand')

    df = pd.read_csv(out / 'segment_features.csv').dropna(subset=FEATURES + ['activity'])
    df = df.merge(manifest.load_manifest()[['sub_id', 'raw_subject_id', 'split']], on='sub_id', how='left',
                  validate='many_to_one')
    assert df.split.notna().all(), 'segments without a split'
    train, test = df[df.split == 'train'], df[df.split == 'test']
    assert not set(train.raw_subject_id) & set(test.raw_subject_id), 'infant in both partitions'
    for name, part in [('train', train), ('test', test)]:
        print(f'{name}: {part.raw_subject_id.nunique()} infants, {part.sub_id.nunique()} videos, {len(part)} segments')

    clf = RandomForestClassifier(random_state=args.seed, n_jobs=-1).fit(train[FEATURES], train.activity)
    y_true, y_pred = test.activity.values, clf.predict(test[FEATURES])
    majority = train.activity.mode()[0]
    metrics = pd.DataFrame([
        dict(model='random_forest', accuracy=accuracy_score(y_true, y_pred),
             balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
             macro_f1=f1_score(y_true, y_pred, labels=CLASSES, average='macro', zero_division=0)),
        dict(model=f'baseline_always_{majority}', accuracy=np.mean(y_true == majority),
             balanced_accuracy=1 / len(CLASSES),
             macro_f1=f1_score(y_true, np.full(len(y_true), majority), labels=CLASSES, average='macro',
                               zero_division=0)),
    ]).round(4)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    per_class = pd.DataFrame(dict(cls=CLASSES, precision=p, recall=r, f1=f, support=s)).round(4)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CLASSES),
                      index=[f'true_{c}' for c in CLASSES], columns=[f'pred_{c}' for c in CLASSES])
    metrics.to_csv(out / 'rf_metrics.csv', index=False)
    per_class.to_csv(out / 'rf_per_class.csv', index=False)
    cm.to_csv(out / 'rf_confusion_matrix.csv')
    print('\n' + metrics.to_string(index=False) + '\n\n' + per_class.to_string(index=False) + '\n\n' + cm.to_string())


if __name__ == '__main__':
    main()
