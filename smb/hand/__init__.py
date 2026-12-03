# MediaPipe Pose indices of the right-arm landmarks that are extracted. In MediaPipe Pose, 18 is
# RIGHT_PINKY, 20 RIGHT_INDEX and 22 RIGHT_THUMB; the original code named them thumb/pinky/index in that
# order and the names are kept so that the outputs are identical. Only the wrist is used in the paper.
LANDMARKS = {'shoulder': 12, 'elbow': 14, 'wrist': 16, 'thumb': 18, 'pinky': 20, 'index': 22}
