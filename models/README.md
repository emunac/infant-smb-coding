# Model weights

Not included in the repository. Put these files in this folder (or set `SMB_MODELS_DIR`):

| File | Used by | Source |
|---|---|---|
| `eth-xgaze_resnet18.pth` | `scripts/gaze_estimate.py` | ResNet-18 trained on ETH-XGaze, released with [pytorch_mpiigaze_demo (ptgaze)](https://github.com/hysts/pytorch_mpiigaze_demo) v0.2.2: <https://github.com/hysts/pytorch_mpiigaze_demo/releases/download/v0.2.2/eth-xgaze_resnet18.pth> |
| `shape_predictor_68_face_landmarks.dat` | `scripts/gaze_estimate.py` | dlib 68-point landmark model: <http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2> (decompress with `bunzip2`) |

The CLIP model (`openai/clip-vit-large-patch14-336`) is downloaded automatically by `transformers`,
and MediaPipe Pose and MTCNN (facenet-pytorch) ship their weights with the packages.

The weights are not covered by this repository's license. Each is distributed by its authors under
its own terms: the ETH-XGaze model is trained on a dataset released for non-commercial research use,
and the dlib 68-point landmark model is trained on the iBUG 300-W data, which is not licensed for
commercial use. Check those terms before using the weights.
