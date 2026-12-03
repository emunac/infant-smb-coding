"""
Head pose, image normalization and gaze-vector geometry for appearance-based gaze estimation.

Re-implementation of the inference steps of pytorch_mpiigaze_demo (ptgaze, hysts), following the data
normalization of Zhang, Sugano & Bulling (2018): the face is warped to a virtual camera at 0.6 m and
224 x 224 pixels, the network predicts (pitch, yaw) in that normalized space, and the gaze vector is
rotated back to the camera space and projected onto the image.

The 3D face model and parts of the head-pose and normalization code are adapted from ptgaze
(https://github.com/hysts/pytorch_mpiigaze_demo), Copyright (c) 2017 hysts, MIT License.
The full notice is in THIRD_PARTY_NOTICES.md.
"""
from typing import Optional

import cv2
import numpy as np
import torchvision.transforms as T
from scipy.spatial.transform import Rotation

"""3D face model for Multi-PIE 68 points mark-up.

    In the camera coordinate system, the X axis points to the right from
    camera, the Y axis points down, and the Z axis points forward.

    The face model is facing the camera. Here, the Z axis is
    perpendicular to the plane passing through the three midpoints of
    the eyes and mouth, the X axis is parallel to the line passing
    through the midpoints of both eyes, and the origin is at the tip of
    the nose.

    The units of the coordinate system are meters and the distance
    between outer eye corners of the model is set to 90mm.

    The model coordinate system is defined as the camera coordinate
    system rotated 180 degrees around the Y axis.
"""
LANDMARKS = np.array([
        [-0.07141807, -0.02827123, 0.08114384],
        [-0.07067417, -0.00961522, 0.08035654],
        [-0.06844646, 0.00895837, 0.08046731],
        [-0.06474301, 0.02708319, 0.08045689],
        [-0.05778475, 0.04384917, 0.07802191],
        [-0.04673809, 0.05812865, 0.07192291],
        [-0.03293922, 0.06962711, 0.06106274],
        [-0.01744018, 0.07850638, 0.04752971],
        [0., 0.08105961, 0.0425195],
        [0.01744018, 0.07850638, 0.04752971],
        [0.03293922, 0.06962711, 0.06106274],
        [0.04673809, 0.05812865, 0.07192291],
        [0.05778475, 0.04384917, 0.07802191],
        [0.06474301, 0.02708319, 0.08045689],
        [0.06844646, 0.00895837, 0.08046731],
        [0.07067417, -0.00961522, 0.08035654],
        [0.07141807, -0.02827123, 0.08114384],
        [-0.05977758, -0.0447858, 0.04562813],
        [-0.05055506, -0.05334294, 0.03834846],
        [-0.0375633, -0.05609241, 0.03158344],
        [-0.02423648, -0.05463779, 0.02510117],
        [-0.01168798, -0.04986641, 0.02050337],
        [0.01168798, -0.04986641, 0.02050337],
        [0.02423648, -0.05463779, 0.02510117],
        [0.0375633, -0.05609241, 0.03158344],
        [0.05055506, -0.05334294, 0.03834846],
        [0.05977758, -0.0447858, 0.04562813],
        [0., -0.03515768, 0.02038099],
        [0., -0.02350421, 0.01366667],
        [0., -0.01196914, 0.00658284],
        [0., 0., 0.],
        [-0.01479319, 0.00949072, 0.01708772],
        [-0.00762319, 0.01179908, 0.01419133],
        [0., 0.01381676, 0.01205559],
        [0.00762319, 0.01179908, 0.01419133],
        [0.01479319, 0.00949072, 0.01708772],
        [-0.045, -0.032415, 0.03976718],
        [-0.0370546, -0.0371723, 0.03579593],
        [-0.0275166, -0.03714814, 0.03425518],
        [-0.01919724, -0.03101962, 0.03359268],
        [-0.02813814, -0.0294397, 0.03345652],
        [-0.03763013, -0.02948442, 0.03497732],
        [0.01919724, -0.03101962, 0.03359268],
        [0.0275166, -0.03714814, 0.03425518],
        [0.0370546, -0.0371723, 0.03579593],
        [0.045, -0.032415, 0.03976718],
        [0.03763013, -0.02948442, 0.03497732],
        [0.02813814, -0.0294397, 0.03345652],
        [-0.02847002, 0.03331642, 0.03667993],
        [-0.01796181, 0.02843251, 0.02335485],
        [-0.00742947, 0.0258057, 0.01630812],
        [0., 0.0275555, 0.01538404],
        [0.00742947, 0.0258057, 0.01630812],
        [0.01796181, 0.02843251, 0.02335485],
        [0.02847002, 0.03331642, 0.03667993],
        [0.0183606, 0.0423393, 0.02523355],
        [0.00808323, 0.04614537, 0.01820142],
        [0., 0.04688623, 0.01716318],
        [-0.00808323, 0.04614537, 0.01820142],
        [-0.0183606, 0.0423393, 0.02523355],
        [-0.02409981, 0.03367606, 0.03421466],
        [-0.00756874, 0.03192644, 0.01851247],
        [0., 0.03263345, 0.01732347],
        [0.00756874, 0.03192644, 0.01851247],
        [0.02409981, 0.03367606, 0.03421466],
        [0.00771924, 0.03711846, 0.01940396],
        [0., 0.03791103, 0.0180805],
        [-0.00771924, 0.03711846, 0.01940396],
    ],
                                     dtype=float)

REYE_INDICES: np.ndarray = np.array([36, 39])
LEYE_INDICES: np.ndarray = np.array([42, 45])
MOUTH_INDICES: np.ndarray = np.array([48, 54])
NOSE_INDICES: np.ndarray = np.array([31, 35])

NORMALIZED_DISTANCE = 0.6  # m, virtual camera distance
NORMALIZED_IMAGE_SIZE = (224, 224)
NORMALIZED_CAMERA = {
    'image_width': 224,
    'image_height': 224,
    'camera_matrix': np.array([960., 0., 112., 0., 960., 112., 0., 0., 1.]).reshape(3, 3),
    'distortion_coefficients': np.zeros((5, 1)),
}


class Face:
    def __init__(self, bbox, landmarks):
        self.bbox = bbox
        self.landmarks = landmarks

        self.center: Optional[np.ndarray] = None
        self.head_pose_rot: Optional[Rotation] = None
        self.normalizing_rot: Optional[Rotation] = None
        self.normalized_head_rot2d: Optional[np.ndarray] = None
        self.normalized_image: Optional[np.ndarray] = None

        self.normalized_gaze_angles: Optional[np.ndarray] = None
        self.normalized_gaze_vector: Optional[np.ndarray] = None
        self.gaze_vector: Optional[np.ndarray] = None
        self.unit_vector: Optional[np.ndarray] = None

        self.head_position: Optional[np.ndarray] = None
        self.model3d: Optional[np.ndarray] = None


def estimate_head_pose(face: Face, camera_params: dict) -> None:
        """Estimate the head pose by fitting 3D template model."""
        # If the number of the template points is small, cv2.solvePnP
        # becomes unstable, so set the default value for rvec and tvec
        # and set useExtrinsicGuess to True.
        # The default values of rvec and tvec below mean that the
        # initial estimate of the head pose is not rotated and the
        # face is in front of the camera.
        rvec = np.zeros(3, dtype=float)
        tvec = np.array([0, 0, 1], dtype=float)
        camera_matrix = camera_params['camera_matrix']
        dist_coeffs = camera_params['distortion_coefficients']
        _, rvec, tvec = cv2.solvePnP(LANDMARKS,
                                     face.landmarks,
                                     camera_matrix,
                                     dist_coeffs,
                                     rvec,
                                     tvec,
                                     useExtrinsicGuess=True,
                                     flags=cv2.SOLVEPNP_ITERATIVE)
        rot = Rotation.from_rotvec(rvec)
        face.head_pose_rot = rot
        face.head_position = tvec


def compute_3d_pose(face: Face) -> None:
        """Compute the transformed model."""
        rot = face.head_pose_rot.as_matrix()
        face.model3d = LANDMARKS @ rot.T + face.head_position

def create_transform(image_size: tuple) -> T.Compose:
    transform = T.Compose([
        T.Lambda(lambda x: cv2.resize(x, image_size)),
        T.Lambda(lambda x: x[:, :, ::-1].copy()),  # BGR -> RGB
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224,
                                                     0.225]),  # RGB
    ])
    return transform


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def get_scale_matrix(normalized_distance: float, distance: float) -> np.ndarray:
        return np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, normalized_distance / distance],
        ],
                        dtype=float)

def normalize(image: np.ndarray, face: Face, camera_params: dict, normalized_camera_params: dict) -> None:
    
    # Compute normalizing rotation
    face.center = face.model3d[np.concatenate(
          [REYE_INDICES, LEYE_INDICES,
           MOUTH_INDICES])].mean(axis=0)
    
    z_axis = normalize_vector(face.center.ravel())
    head_rot = face.head_pose_rot
    head_rot = head_rot.as_matrix()
    head_x_axis = head_rot[:, 0]
    y_axis = normalize_vector(np.cross(z_axis, head_x_axis))
    x_axis = normalize_vector(np.cross(y_axis, z_axis))

    face.normalizing_rot = Rotation.from_matrix(np.vstack([x_axis, y_axis, z_axis]))

    # Compute normalized image
    distance = np.linalg.norm(face.center)
    normalized_distance = NORMALIZED_DISTANCE
    camera_matrix = camera_params['camera_matrix']
    camera_matrix_inv = np.linalg.inv(camera_matrix)
    normalized_camera_matrix = normalized_camera_params['camera_matrix']
    
    scale = get_scale_matrix(normalized_distance, distance)
    conversion_matrix = scale @ face.normalizing_rot.as_matrix()

    projection_matrix = normalized_camera_matrix @ conversion_matrix @ camera_matrix_inv

    normalized_image = cv2.warpPerspective(
        image, projection_matrix,
        (normalized_camera_params['image_width'], normalized_camera_params['image_height']))
    face.normalized_image = normalized_image

    # Compute normalized head pose
    normalized_head_rot = face.head_pose_rot * face.normalizing_rot
    euler_angles2d = normalized_head_rot.as_euler('XYZ')[:2]
    face.normalized_head_rot2d = euler_angles2d * np.array([1, -1])


def angle_to_vector(face: Face) -> None:
    pitch, yaw = face.normalized_gaze_angles
    face.normalized_gaze_vector = -np.array([
        np.cos(pitch) * np.sin(yaw),
        np.sin(pitch),
        np.cos(pitch) * np.cos(yaw)
    ])

def denormalize_gaze_vector(face: Face) -> None:
        normalizing_rot = face.normalizing_rot.as_matrix()
        # Here gaze vector is a row vector, and rotation matrices are
        # orthogonal, so multiplying the rotation matrix from the right is
        # the same as multiplying the inverse of the rotation matrix to the
        # column gaze vector from the left.
        face.gaze_vector = face.normalized_gaze_vector @ normalizing_rot


def project_points(points3d: np.ndarray,
                   camera_params: dict,
                   rvec: Optional[np.ndarray] = None,
                   tvec: Optional[np.ndarray] = None) -> np.ndarray:
        assert points3d.shape[1] == 3
        if rvec is None:
            rvec = np.zeros(3, dtype=float)
        if tvec is None:
            tvec = np.zeros(3, dtype=float)
        points2d, _ = cv2.projectPoints(points3d, rvec, tvec,
                                        camera_params['camera_matrix'],
                                        camera_params['distortion_coefficients'])
        return points2d.reshape(-1, 2)


def convert_pt_to_int(pt: np.ndarray) -> tuple[int, int]:
    """
    Convert point to int
    :param pt: point
    :return: int point
    """
    return (int(pt[0]), int(pt[1]))


def calculate_2d_gaze_vector(face: Face, camera_parames: dict):
      
    # Get 2 point on the gaze vector 3d line
    length = 0.05 # config value
    points3d = np.array([face.center, face.center + length * face.gaze_vector])
    # Project the 3d points to 2d points
    points2d = project_points(points3d, camera_parames)
    pt0 = convert_pt_to_int(points2d[0])
    pt1 = convert_pt_to_int(points2d[1])
    # Calculate the unit vector of the gaze vector on the image
    d = np.sqrt((pt1[0] - pt0[0])**2 + (pt1[1] - pt0[1])**2)
    if d == 0:
        unit_vector = [0, 0]
    else:
        unit_vector = [(pt1[0] - pt0[0]) / d, (pt1[1] - pt0[1]) / d]

    face.unit_vector = unit_vector

