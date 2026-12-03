"""
Frame-level zero-shot facial-expression scores with CLIP (openai/clip-vit-large-patch14-336).

Per frame: crop the infant half of the frame, detect the face (MTCNN, first face), and score the face
crop against the text labels 'smiling' and 'crying'. The softmax probability of 'smiling' is the
smiling score; frames without a detected face get 0.5.
"""
import cv2
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm
from transformers import pipeline

MODEL_NAME = 'openai/clip-vit-large-patch14-336'
CANDIDATE_LABELS = ['smiling', 'crying']


def load_classifier(device):
    return pipeline(model=MODEL_NAME, device=device)


def video_smiling_scores(video_path, classifier, baby_position, max_frames=None):
    """baby_position from the 'Baby Position' column: 'right' / 'left' -> that half of the frame,
    anything else -> whole frame."""
    face_detector = MTCNN()
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        n = min(n, max_frames)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    left, upper, right, lower = 0, 0, w, h
    if baby_position == 'right':
        left = w // 2
    elif baby_position == 'left':
        right = w // 2

    scores = []
    for _ in tqdm(range(n), desc=str(video_path.name)):
        ok, frame = cap.read()
        if not ok:
            break
        region = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).crop((left, upper, right, lower))
        boxes, _ = face_detector.detect(region)
        if boxes is None:
            scores.append(0.5)
            continue
        result = classifier(region.crop(boxes[0]), candidate_labels=CANDIDATE_LABELS)
        scores.append(next(r['score'] for r in result if r['label'] == 'smiling'))
    cap.release()
    fps = cv2.VideoCapture(str(video_path)).get(cv2.CAP_PROP_FPS)
    return scores, fps
