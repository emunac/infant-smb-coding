"""
Step I1 - temporal alignment and integration of the four behavioral channels (paper: "Temporal
Alignment and Integration of Behavioral Channels").

Windows are the hand-movement segments (30 frames, step 10). For each window and channel, the label is
the most frequent label among the labeled frames in [start_frame, start_frame + 30); a window with
fewer than 30 labeled frames gets no label for that channel.
    voice  manual            {video}_voice_labels.csv
    gaze   manual + auto     {video}_gaze_results_cleaned.csv (closed eyes counted as gaze shift)
    face   manual + auto     {video}_results.csv, thresholds/smoothing from results/face/selected_config.json
    hand   manual type + automated magnitude class (results/hand/segment_magnitude.csv)

Codes: SL silence, SP speech-like, NS non-speech; FG face gaze, GS gaze shift; NE neutral, SM smile,
FR frown, OF other; PH phasic, IR irregular, RP repetitive, RS rest; S/M/L/XL movement magnitude.

Output: results/integration/behavioral_data.csv (one row per window)
"""
import json

import numpy as np
import pandas as pd

from smb import manifest, paths
from smb.face.classify import normalize_labels, predict

N_TIME_STEPS = 30
CODING = {
    'silence': 'SL', 'speech_like': 'SP', 'non_speech': 'NS',
    'face_gaze': 'FG', 'gaze_shift': 'GS', 'closed_eyes': 'CE',
    'neutral': 'NE', 'smiling': 'SM', 'frowning': 'FR', 'other': 'OF',
    'phasic': 'PH', 'irregular': 'IR', 'repetitive': 'RP', 'rest': 'RS',
}


def window_modes(frames: pd.DataFrame, starts, cols):
    """frames: labeled frames only, indexed by frame number."""
    out = {c: [] for c in cols}
    idx = frames.index.values
    for s in starts:
        lo, hi = np.searchsorted(idx, s), np.searchsorted(idx, s + N_TIME_STEPS)
        w = frames.iloc[lo:hi]
        for c in cols:
            v = w[c].dropna()
            out[c].append(v.mode().values[0] if len(w) >= N_TIME_STEPS and len(v) else np.nan)
    return out


def main():
    hand_dir = paths.results_dir('hand')
    face_cfg = json.load(open(paths.results_dir('face') / 'selected_config.json'))['selected_params']
    hand = pd.read_csv(hand_dir / 'segment_features.csv')[['sub_id', 'start_frame', 'activity']].merge(
        pd.read_csv(hand_dir / 'segment_magnitude.csv')[['sub_id', 'start_frame', 'magnitude_class']],
        on=['sub_id', 'start_frame'], validate='one_to_one')
    hand = hand.sort_values(['sub_id', 'start_frame']).reset_index(drop=True)

    parts = []
    for _, video in manifest.load_manifest().iterrows():
        segs = hand[hand.sub_id == video.sub_id].copy()
        if segs.empty:
            continue
        starts = segs.start_frame.values

        g = pd.read_csv(manifest.gaze_cleaned_path(video), usecols=['y_true', 'y_pred_cleaned'])
        g = g[g.y_true.notna()].copy()
        g['y_true'] = g['y_true'].replace({'closed_eyes': 'gaze_shift'})
        r = window_modes(g, starts, ['y_true', 'y_pred_cleaned'])
        segs['gaze_true'], segs['gaze_pred'] = r['y_true'], r['y_pred_cleaned']

        f = pd.read_csv(manifest.face_results_path(video), usecols=['smiling_score', 'y_true'])
        f = f[f.y_true.notna()].copy()
        f['y_true'] = normalize_labels(f.y_true.values)
        f['y_pred'] = predict(f.smiling_score.values, face_cfg['upper_bound'], face_cfg['lower_bound'],
                              face_cfg['smoothing_method'], face_cfg['window_size'])
        r = window_modes(f, starts, ['y_true', 'y_pred'])
        segs['face_true'], segs['face_pred'] = r['y_true'], r['y_pred']

        v = pd.read_csv(manifest.voice_labels_path(video)).set_index('frame').sort_index()
        segs['voice_true'] = window_modes(v[v.label.notna()], starts, ['label'])['label']
        parts.append(segs)

    bd = pd.concat(parts, ignore_index=True).rename(columns={'activity': 'hand_true', 'magnitude_class': 'hand_pred'})
    for c in ['hand_true', 'face_true', 'gaze_true', 'voice_true', 'face_pred', 'gaze_pred']:
        bd[c] = bd[c].map(CODING)
    bd = bd[['sub_id', 'start_frame', 'voice_true', 'gaze_true', 'gaze_pred', 'face_true', 'face_pred',
             'hand_true', 'hand_pred']]
    bd['combination_true'] = bd.voice_true + '.' + bd.gaze_true + '.' + bd.face_true + '.' + bd.hand_true
    bd['combination_pred'] = bd.voice_true + '.' + bd.gaze_pred + '.' + bd.face_pred + '.' + bd.hand_pred
    out = paths.results_dir('integration') / 'behavioral_data.csv'
    bd.to_csv(out, index=False)
    print(f'{len(bd)} windows from {bd.sub_id.nunique()} videos -> {out}')


if __name__ == '__main__':
    main()
