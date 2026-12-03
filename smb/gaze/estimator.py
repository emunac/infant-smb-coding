"""
Frame-level gaze estimation for one video.

Per frame: crop the infant region, detect the face (MTCNN), fit 68 landmarks (dlib), estimate head
pose (PnP with a generic 3D face model), normalize the face image, predict gaze with a ResNet-18
trained on ETH-XGaze, project the gaze vector onto the image, and extend it to the distance of the
interaction partner's face ROI (the gaze "end point"). The scleral (open-eye) area normalized by eye
size is computed from the eye landmarks to detect closed eyes.

Output columns per frame: scaled_contour_area, end_point_x, end_point_y, y_pred (raw label with the
initial closed-eye threshold 0.3; the final labels are re-derived from end point and scleral area in
scripts/gaze_tune.py), time_from_start, frame.
"""
import datetime

import cv2
import dlib
import numpy as np
import timm
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm

from .geometry import (Face, NORMALIZED_CAMERA, NORMALIZED_IMAGE_SIZE, angle_to_vector,
                       calculate_2d_gaze_vector, compute_3d_pose, convert_pt_to_int, create_transform,
                       denormalize_gaze_vector, estimate_head_pose, normalize, project_points)

FACE_GAZE, GAZE_SHIFT, CLOSED_EYES = 'face_gaze', 'gaze_shift', 'closed_eyes'
OPEN_EYES_RATIO_THRESHOLD = 0.3
DARK_THRESHOLD = 100


def load_gaze_model(path, device):
    model = timm.create_model('resnet18', num_classes=2)
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    return model.to(device).eval()


def crop_frame(frame, baby_position):
    """The recordings are split screen: the infant is in the upper right or upper left quarter, or
    the whole frame shows the infant ('infant', then the frame is downscaled by 2)."""
    if baby_position == 'upper_right':
        return frame[:frame.shape[0] // 2, frame.shape[1] // 2:]
    if baby_position == 'upper_left':
        return frame[:frame.shape[0] // 2, :frame.shape[1] // 2]
    if baby_position == 'infant':
        return cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))
    raise ValueError(f'unsupported baby position: {baby_position}')


def camera_params(video_capture) -> dict:
    """Uncalibrated camera: focal length = width of the cropped (half) frame, principal point at the
    center, no distortion."""
    w = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    h = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2
    return {
        'image_width': w,
        'image_height': h,
        'fps': video_capture.get(cv2.CAP_PROP_FPS),
        'camera_matrix': np.array([w, 0., w // 2, 0., w, h // 2, 0., 0., 1.]).reshape(3, 3),
        'distortion_coefficients': np.zeros((5, 1)),
    }


def detect_faces(image, face_detector, landmark_predictor) -> list:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    bboxes, _ = face_detector.detect(Image.fromarray(rgb))
    faces = []
    for bbox in ([] if bboxes is None else bboxes):
        rect = dlib.rectangle(left=int(bbox[0]), top=int(bbox[1]), right=int(bbox[2]), bottom=int(bbox[3]))
        shape = landmark_predictor(rgb[:, :, ::-1], rect)
        landmarks = np.array([(p.x, p.y) for p in shape.parts()], dtype=float)
        box = np.array([[rect.left(), rect.top()], [rect.right(), rect.bottom()]], dtype=float)
        faces.append(Face(box, landmarks))
    return faces


def estimate_gaze(image, face, gaze_model, cam, device):
    estimate_head_pose(face, cam)
    compute_3d_pose(face)
    normalize(image, face, cam, NORMALIZED_CAMERA)
    x = create_transform(image_size=NORMALIZED_IMAGE_SIZE)(face.normalized_image).unsqueeze(0).to(device)
    with torch.no_grad():
        face.normalized_gaze_angles = gaze_model(x).cpu().numpy()[0]
    angle_to_vector(face)
    denormalize_gaze_vector(face)
    calculate_2d_gaze_vector(face, cam)
    return face


def gaze_end_point(face, roi, cam):
    """End point of the 2D gaze direction drawn from the face center, with length equal to the
    distance between the face center and the ROI center (moved back inside the image if needed)."""
    left, top, right, bottom = roi
    roi_center = ((left + right) / 2, (top + bottom) / 2)
    center = convert_pt_to_int(project_points(np.array([face.center]), cam)[0])
    distance = np.sqrt((center[0] - roi_center[0]) ** 2 + (center[1] - roi_center[1]) ** 2)
    end = (center[0] + distance * face.unit_vector[0], center[1] + distance * face.unit_vector[1])
    while end[0] < 0 or end[0] > cam['image_width'] or end[1] < 0 or end[1] > cam['image_height']:
        end = (end[0] - face.unit_vector[0], end[1] - face.unit_vector[1])
    return convert_pt_to_int(end)


def in_roi(point, roi) -> bool:
    left, top, right, bottom = roi
    return left <= point[0] <= right and top <= point[1] <= bottom


def open_eye_ratio(eye) -> float:
    """Share of the eye crop covered by the largest bright (sclera) region."""
    if eye is None or eye.shape[0] == 0 or eye.shape[1] == 0:
        return 0
    gray = cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, DARK_THRESHOLD, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(cv2.bitwise_not(thresh), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = cv2.contourArea(max(contours, key=cv2.contourArea)) if contours else 0
    return area / (eye.shape[0] * eye.shape[1])


def scaled_contour_area(image, face) -> float:
    r = np.array(face.landmarks[36:42])
    l = np.array(face.landmarks[42:48])
    r_eye = image[int(r[:, 1].min()) - 2:int(r[:, 1].max()) + 2, int(r[:, 0].min()) - 2:int(r[:, 0].max()) + 2]
    l_eye = image[int(l[:, 1].min()) - 2:int(l[:, 1].max() + 2), int(l[:, 0].min()) - 2:int(l[:, 0].max()) + 2]
    area = (open_eye_ratio(r_eye) + open_eye_ratio(l_eye)) / 2
    # NOTE: the published results were computed with these annotations drawn on the frame before gaze
    # estimation (they sit in the top-left corner, away from the face in practice). Kept so that the
    # per-frame outputs are reproduced exactly.
    cv2.putText(image, f'scaled counter area: {area:.2}', (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 255), 2, cv2.LINE_AA)
    if area < OPEN_EYES_RATIO_THRESHOLD:
        cv2.putText(image, 'eyes closed', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    return area


def process_frame(image, face_detector, landmark_predictor, gaze_model, roi, cam, device) -> dict:
    faces = detect_faces(image, face_detector, landmark_predictor)
    if not faces:
        return {}
    face = faces[0]
    area = scaled_contour_area(image, face)
    estimate_gaze(image, face, gaze_model, cam, device)
    end = gaze_end_point(face, roi, cam)
    label = FACE_GAZE if in_roi(end, roi) else GAZE_SHIFT
    if area < OPEN_EYES_RATIO_THRESHOLD:
        label = CLOSED_EYES
    return {'scaled_contour_area': area, 'end_point_x': end[0], 'end_point_y': end[1], 'y_pred': label}


def video_gaze(video_path, baby_position, roi, gaze_model, landmark_predictor, device, max_frames=None):
    cap = cv2.VideoCapture(str(video_path))
    cam = camera_params(cap)
    fps = cap.get(cv2.CAP_PROP_FPS)
    face_detector = MTCNN()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        n = min(n, max_frames)
    rows = []
    for i in tqdm(range(n), desc=str(video_path.name)):
        ok, frame = cap.read()
        if not ok:
            break
        frame = crop_frame(frame, baby_position)
        row = process_frame(frame, face_detector, landmark_predictor, gaze_model, roi, cam, device)
        row['time_from_start'] = str(datetime.timedelta(seconds=i * (1 / fps)))
        row['frame'] = i
        rows.append(row)
    cap.release()
    return rows
