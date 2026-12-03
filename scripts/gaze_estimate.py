"""
Step G1 - frame-level gaze estimation for every usable video (needs the videos; slow on CPU).

Writes {video}_gaze_results.csv next to each video with the per-frame gaze end point, scleral area,
raw label, and the aligned manual gaze label (y_true).

Models (see models/README.md):
    models/eth-xgaze_resnet18.pth              ptgaze ETH-XGaze ResNet-18 checkpoint
    models/shape_predictor_68_face_landmarks.dat   dlib 68-point landmark model

Usage: python scripts/gaze_estimate.py [--videos "sub 1234 ep1 3m" ...] [--overwrite] [--max-frames N]
"""
import argparse

import dlib
import numpy as np
import pandas as pd
import torch

from smb import labels, manifest, paths, report
from smb.gaze.estimator import load_gaze_model, video_gaze


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--videos', nargs='*', help='video_key values (default: all usable videos)')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--max-frames', type=int, help='process only the first N frames (smoke test)')
    ap.add_argument('--out-suffix', default='_gaze_results.csv')
    args = ap.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    gaze_model = load_gaze_model(paths.MODELS_DIR / 'eth-xgaze_resnet18.pth', device)
    landmark_predictor = dlib.shape_predictor(str(paths.MODELS_DIR / 'shape_predictor_68_face_landmarks.dat'))

    videos = manifest.load_manifest()
    if args.videos:
        videos = videos[videos.video_key.isin(args.videos)]
    for _, row in videos.iterrows():
        video = manifest.video_path(row)
        out = video.with_name(video.stem + args.out_suffix)
        if out.exists() and not args.overwrite:
            print(f'skip (exists): {out}')
            continue
        roi = np.array(report.talker_roi(row.video_key), dtype=int)
        position = report.baby_position(row.video_key, 'copy_baby_position')
        df = pd.DataFrame(video_gaze(video, position, roi, gaze_model, landmark_predictor, device,
                                     max_frames=args.max_frames))
        df['y_true'] = labels.frame_labels('gaze', row, video, len(df))
        df = df[['time_from_start', 'scaled_contour_area', 'end_point_x', 'end_point_y', 'y_pred', 'y_true']]
        df.to_csv(out, index=False)
        print(f'wrote {out}')


if __name__ == '__main__':
    main()
