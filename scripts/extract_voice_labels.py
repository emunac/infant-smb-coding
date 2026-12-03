"""
Step V1 - manual vocal-behavior labels per video frame (vocal behavior is manually coded; it is not
estimated automatically).

Writes {video}_voice_labels.csv next to each video: frame, label (silence / speech_like / non_speech),
time (s), for the frames of the coded interval.

Usage: python scripts/extract_voice_labels.py [--videos "sub 1234 ep1 3m" ...] [--overwrite]
"""
import argparse

import cv2
import pandas as pd

from smb import labels, manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--videos', nargs='*')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    videos = manifest.load_manifest()
    if args.videos:
        videos = videos[videos.video_key.isin(args.videos)]
    for _, row in videos.iterrows():
        out = manifest.voice_labels_path(row)
        if out.exists() and not args.overwrite:
            print(f'skip (exists): {out}')
            continue
        video = manifest.video_path(row)
        cap = cv2.VideoCapture(str(video))
        n_frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        y = pd.Series(labels.frame_labels('voice', row, video, n_frames)).dropna()
        pd.DataFrame({'frame': y.index, 'label': y.values, 'time': y.index / fps}).to_csv(out, index=False)
        print(f'wrote {out}')


if __name__ == '__main__':
    main()
