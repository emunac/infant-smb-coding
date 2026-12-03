"""
Access to the manual annotation workbook ("behavior report.xlsx").

Sheets used:
    sub_ID          Sub no (child number = one infant at one age), ID (infant), Age (months)
    episode {1..6}  manual coding exported from Mangold INTERACT: one row per run of identical codes,
                    `Count` = run length in frames, one 0/1 column per code, `sub_no` = child number
    baby position   per video: where the infant is in the frame (crop region)
    talker_region   per video: ROI of the interaction partner's face (Left, Top, Right, Bottom), pixels
                    in the cropped frame
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import paths

# Code columns per modality, checked in order; the last label is the fall-through code.
LABEL_CODES = {
    'gaze': ([('FG.', 'face_gaze'), ('GS.', 'gaze_shift')], 'closed_eyes'),
    'face': ([('NE.', 'neutral'), ('SM.', 'smiling'), ('FR.', 'frowning')], 'other'),
    'voice': ([('SL.', 'silence'), ('SP.', 'speech_like')], 'non_speech'),
    # HD. (hand hidden) is the fall-through
    'hand': ([('RS.', 'rest'), ('IR.', 'irregular'), ('PH.', 'phasic'),
              ('RP.', 'repetitive')], 'hidden'),
}


@lru_cache(maxsize=None)
def sheet(name: str) -> pd.DataFrame:
    return pd.read_excel(paths.report_path(), sheet_name=name)


def child_number(raw_subject_id: int, age_months: int) -> int:
    s = sheet('sub_ID')
    return int(s[(s['ID'] == raw_subject_id) & (s['Age'] == age_months)]['Sub no'].iloc[0])


def baby_position(video_key: str, column: str = 'copy_baby_position') -> str:
    """'copy_baby_position': upper_right / upper_left / infant / together / adult (gaze and hand crop);
    'Baby Position': right / left / infant / ... (face crop)."""
    s = sheet('baby position')
    match = s[s['Video'] == video_key]
    return str(match[column].iloc[0]) if len(match) else 'other'


def talker_roi(video_key: str):
    s = sheet('talker_region')
    match = s[s['Video'].astype(str) == video_key]
    if not len(match):
        return None
    return tuple(float(v) for v in match.iloc[0, 1:5])


def manual_labels(modality: str, episode: int, child_no: int) -> np.ndarray:
    """Frame-by-frame manual labels of one video, at the coding frame rate."""
    codes, fallback = LABEL_CODES[modality]
    s = sheet(f'episode {episode}')
    s = s[s['sub_no'] == child_no]
    labels = []
    for _, row in s.iterrows():
        label = fallback
        for column, name in codes:
            if column in row.index and row[column]:
                label = name
                break
        labels.extend([label] * int(row['Count']))
    return np.array(labels)
