"""
Step H2 - wrist movement features per 30-frame segment (see smb/hand/features.py).

Input : {video}_pose_landmarks.csv for every usable video (scripts/hand_pose.py), or, with
        --legacy-pose-table, the combined landmark table of the original analysis (all videos
        concatenated in processing order, columns <landmark>_{x,y,z,visibility}, sub_id, y_true).
Output: results/hand/segment_features.csv
"""
import argparse

import pandas as pd

from smb import manifest, paths
from smb.hand.features import clean_pose_table, segment_features


def load_legacy(path):
    df = pd.read_csv(path)
    df['frame'] = df.groupby('sub_id').cumcount()
    df = df.dropna()
    df['sub_id'] = df['sub_id'].apply(lambda s: s if len(s) == 9 else s[:7] + '0' + s[7:])  # ep1_sub1 -> ep1_sub01
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--legacy-pose-table')
    args = ap.parse_args()

    videos = manifest.load_manifest()
    if args.legacy_pose_table:
        pose = load_legacy(args.legacy_pose_table)
    else:
        pose = pd.concat([pd.read_csv(manifest.pose_path(r)) for _, r in videos.iterrows()], ignore_index=True)
    pose = pose[pose.sub_id.isin(videos.sub_id)]

    features = segment_features(clean_pose_table(pose))
    out = paths.results_dir('hand') / 'segment_features.csv'
    features.to_csv(out, index=False)
    print(f'{len(features)} segments from {features.sub_id.nunique()} videos -> {out}')
    print(features.activity.value_counts().to_string())


if __name__ == '__main__':
    main()
