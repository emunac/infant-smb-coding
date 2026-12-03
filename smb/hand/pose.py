"""
Right-arm landmarks per frame with MediaPipe Pose (model_complexity=2, each frame processed
independently). Coordinates are normalized to the width and height of the cropped frame.
"""
import cv2
import mediapipe as mp
import pandas as pd
from tqdm import tqdm

from . import LANDMARKS
from ..gaze.estimator import crop_frame


def video_pose(video_path, baby_position, max_frames=None) -> pd.DataFrame:
    pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2)
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        n = min(n, max_frames)
    rows = []
    for _ in tqdm(range(n), desc=str(video_path.name)):
        ok, frame = cap.read()
        if not ok:
            break
        frame = crop_frame(frame, baby_position)
        result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if result.pose_landmarks:
            lms = [result.pose_landmarks.landmark[i] for i in LANDMARKS.values()]
            rows.append([c for lm in lms for c in (lm.x, lm.y, lm.z, lm.visibility)])
        else:
            rows.append([None] * 4 * len(LANDMARKS))
    cap.release()
    pose.close()
    columns = [f'{name}_{c}' for name in LANDMARKS for c in ('x', 'y', 'z', 'visibility')]
    df = pd.DataFrame(rows, columns=columns)
    df['frame'] = range(len(df))
    return df
