"""
Step H1 - right-arm pose landmarks per frame for every usable video (needs the videos; slow on CPU).

Writes {video}_pose_landmarks.csv next to each video: frame, landmark x/y/z/visibility (normalized to
the cropped frame), sub_id, and the aligned manual movement label y_true (phasic / irregular /
repetitive / rest / hidden).

Usage: python scripts/hand_pose.py [--videos "sub 1234 ep1 3m" ...] [--overwrite] [--max-frames N]
"""
import argparse

from smb import labels, manifest, report
from smb.hand.pose import video_pose


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--videos', nargs='*', help='video_key values (default: all usable videos)')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--max-frames', type=int, help='process only the first N frames (smoke test)')
    ap.add_argument('--out-suffix', default='_pose_landmarks.csv')
    args = ap.parse_args()

    videos = manifest.load_manifest()
    if args.videos:
        videos = videos[videos.video_key.isin(args.videos)]
    for _, row in videos.iterrows():
        video = manifest.video_path(row)
        out = video.with_name(video.stem + args.out_suffix)
        if out.exists() and not args.overwrite:
            print(f'skip (exists): {out}')
            continue
        df = video_pose(video, report.baby_position(row.video_key, 'copy_baby_position'), args.max_frames)
        df['sub_id'] = row.sub_id
        df['y_true'] = labels.frame_labels('hand', row, video, len(df))
        df.to_csv(out, index=False)
        print(f'wrote {out}')


if __name__ == '__main__':
    main()
