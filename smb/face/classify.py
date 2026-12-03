"""Facial-expression labels from the CLIP smiling score: thresholds and temporal smoothing."""
import numpy as np

SMILING, NEUTRAL, FROWNING, OTHER = 'smiling', 'neutral', 'frowning', 'other'


def predict_labels(scores, upper, lower):
    """score > U -> smiling, score < L -> frowning, otherwise neutral."""
    return [SMILING if s > upper else FROWNING if s < lower else NEUTRAL for s in scores]


def merge_short_sequences(labels, min_len):
    """Runs shorter than min_len take the label preceding the run (a short first run is kept)."""
    if len(labels) < min_len:
        return labels
    out = labels.copy()
    current, length = out[0], 1
    for i in range(1, len(out)):
        if out[i] == current:
            length += 1
        else:
            if length < min_len and i - length - 1 >= 0:
                prev = out[i - length - 1]
                out[i - length:i] = [prev] * length
            current, length = out[i], 1
    if length < min_len and i - length - 1 >= 0:
        prev = out[i - length - 1]
        out[-length:] = [prev] * length
    return out


def k_in_window(labels, window_size=20, k=4):
    """Centered window: frowning if more than k frowning frames in the window, else smiling if more
    than k smiling frames, else neutral."""
    if len(labels) < window_size:
        return labels
    labels, half, out = np.asarray(labels), window_size // 2, []
    for i in range(len(labels)):
        w = labels[max(0, i - half):min(len(labels), i + half + 1)]
        out.append(FROWNING if np.sum(w == FROWNING) > k else SMILING if np.sum(w == SMILING) > k else NEUTRAL)
    return out


def predict(scores, upper, lower, smoothing_method, window_size):
    y = np.asarray(predict_labels(scores, upper, lower))
    if smoothing_method == 'merge_short_sequences':
        return np.asarray(merge_short_sequences(y, int(window_size)))
    if smoothing_method == 'k_in_window':
        # a label replaces neutral when it exceeds 20% of the frames in the window
        return np.asarray(k_in_window(y, int(window_size), k=int(window_size * 0.2)))
    raise ValueError(smoothing_method)


def normalize_labels(values):
    """Stored labels may be enum strings ('BabyEmotions.SMILING')."""
    return np.array([v if not isinstance(v, str) else v.replace('BabyEmotions.', '').lower() for v in values],
                    dtype=object)
