"""
Align manual codes with video frames.

The coded part of each two-minute recording starts after the leading silence and ends at the trailing
silence of the audio track (about one second at each end). The manual label sequence of a video is
resampled (nearest index) onto the video frames between those two points; frames outside it are
unlabeled (NaN).
"""
import numpy as np
from moviepy.editor import VideoFileClip
from pydub import AudioSegment
from pydub.silence import detect_silence

from . import report

SILENCE_THRESHOLD_DBFS = -100
SILENCE_MIN_LENGTH_MS = 900


def coded_frame_range(video_path):
    """(start_frame, end_frame) of the coded interval, from leading/trailing digital silence."""
    audio = AudioSegment.from_file(str(video_path))
    silences = detect_silence(audio, min_silence_len=SILENCE_MIN_LENGTH_MS,
                              silence_thresh=SILENCE_THRESHOLD_DBFS)
    video = VideoFileClip(str(video_path))
    fps, duration = video.fps, video.duration
    video.close()
    if len(silences) < 2:
        print(f'{video_path}: no leading and/or trailing silence found, using the whole video')
        return 0, int(fps * duration)
    start_ms, end_ms = silences[0][1], silences[-1][0]
    return int(start_ms / 1000 * fps), int(end_ms / 1000 * fps)


def resample(labels: np.ndarray, n_frames: int) -> np.ndarray:
    idx = [round(i * (len(labels) / n_frames)) for i in range(n_frames)]
    return labels[idx]


def frame_labels(modality: str, row, video_path, n_video_frames: int) -> np.ndarray:
    """Manual labels per video frame (object array, NaN outside the coded interval).

    `row` is a manifest row (episode, child_no). The coded interval is clipped to the video length
    before resampling for gaze and face, but not for voice and hand (as in the original analysis; the
    two only differ when no trailing silence is found)."""
    codes = report.manual_labels(modality, int(row['episode']), int(row['child_no']))
    start, end = coded_frame_range(video_path)
    if modality in ('gaze', 'face'):
        end = min(end, n_video_frames)
    aligned = resample(codes, end - start)
    out = np.full(n_video_frames, np.nan, dtype=object)
    stop = min(start + len(aligned), n_video_frames)
    out[start:stop] = aligned[:stop - start]
    return out
