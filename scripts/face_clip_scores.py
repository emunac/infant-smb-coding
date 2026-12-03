"""
Step F1 - frame-level CLIP smiling scores for every usable video (needs the videos; slow on CPU).

Writes {video}_results.csv next to each video: time_from_start, smiling_score, and the aligned manual
facial-expression label (y_true: neutral / smiling / frowning / other).

Usage: python scripts/face_clip_scores.py [--videos "sub 1234 ep1 3m" ...] [--overwrite] [--max-frames N]
       python scripts/face_clip_scores.py --labels-only [--videos ...]   # refresh y_true, keep the scores
"""
import argparse
import datetime

import pandas as pd
import torch

from smb import labels, manifest, report
from smb.face.clip import load_classifier, video_smiling_scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--videos', nargs='*', help='video_key values (default: all usable videos)')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--max-frames', type=int, help='process only the first N frames (smoke test)')
    ap.add_argument('--out-suffix', default='_results.csv')
    ap.add_argument('--labels-only', action='store_true',
                    help='only rewrite the y_true column of existing files from the annotation workbook')
    args = ap.parse_args()

    if args.labels_only:
        refresh_labels(args)
        return
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    classifier = load_classifier(device)
    videos = manifest.load_manifest()
    if args.videos:
        videos = videos[videos.video_key.isin(args.videos)]
    for _, row in videos.iterrows():
        video = manifest.video_path(row)
        out = video.with_name(video.stem + args.out_suffix)
        if out.exists() and not args.overwrite:
            print(f'skip (exists): {out}')
            continue
        position = report.baby_position(row.video_key, 'Baby Position')
        scores, fps = video_smiling_scores(video, classifier, position, max_frames=args.max_frames)
        df = pd.DataFrame({
            'time_from_start': [str(datetime.timedelta(seconds=i / fps)) for i in range(len(scores))],
            'smiling_score': scores,
        })
        df['y_true'] = labels.frame_labels('face', row, video, len(df))
        df.to_csv(out, index=False)
        print(f'wrote {out}')


def refresh_labels(args):
    videos = manifest.load_manifest()
    if args.videos:
        videos = videos[videos.video_key.isin(args.videos)]
    for _, row in videos.iterrows():
        video = manifest.video_path(row)
        out = manifest.face_results_path(row)
        df = pd.read_csv(out)
        df['y_true'] = labels.frame_labels('face', row, video, len(df))
        df.to_csv(out, index=False)
        print(f'updated y_true: {out}')


if __name__ == '__main__':
    main()
