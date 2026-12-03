"""
Step I3 - the integrated 30-frame windows split by episode and age group (input to the multimodal
analysis of the paper).

One sheet per episode and age (ep1_3m, ep1_6m, ..., ep6_6m), rows sorted by video and window start,
columns:
    sub_id, start_frame
    voice_true, gaze_true, gaze_pred, face_true, face_pred, hand_true   (codes as in behavioral_data.csv)
    hand_pred             quartile cell of the window, V<velocity quartile>R<diameter quartile> (0-3)
    hand_pred_clustered   movement-magnitude class S / M / L / XL
    combination true      voice.gaze.face.hand, all manual
    combination pred      voice (manual).gaze.face.hand, automated
    hand_pred&other_true  voice.gaze.face manual, hand automated

Input : results/integration/behavioral_data.csv (scripts/build_behavioral_data.py),
        results/hand/segment_magnitude.csv (scripts/hand_magnitude.py), manifest
Output: results/integration/behavioral_data_by_episodes_and_age_groups.xlsx
"""
import pandas as pd

from smb import manifest, paths

COLS = ['sub_id', 'start_frame', 'voice_true', 'gaze_true', 'gaze_pred', 'face_true',
        'face_pred', 'hand_true', 'hand_pred', 'hand_pred_clustered',
        'combination true', 'combination pred', 'hand_pred&other_true']


def main():
    out_dir = paths.results_dir('integration')
    bd = pd.read_csv(out_dir / 'behavioral_data.csv')
    mag = pd.read_csv(paths.results_dir('hand') / 'segment_magnitude.csv')

    bd = bd.rename(columns={'hand_pred': 'hand_pred_clustered',
                            'combination_true': 'combination true', 'combination_pred': 'combination pred'})
    bd = bd.merge(mag[['sub_id', 'start_frame', 'q_velocity', 'q_diameter']], on=['sub_id', 'start_frame'],
                  how='left', validate='one_to_one')
    if bd.q_velocity.isna().any():
        raise ValueError('windows without a movement-magnitude segment')
    bd['hand_pred'] = 'V' + bd.q_velocity.astype(int).astype(str) + 'R' + bd.q_diameter.astype(int).astype(str)
    bd['hand_pred&other_true'] = (bd.voice_true + '.' + bd.gaze_true + '.' + bd.face_true + '.'
                                  + bd.hand_pred_clustered)

    videos = manifest.load_manifest()[['sub_id', 'episode', 'age_months']]
    bd = bd.merge(videos, on='sub_id', how='left', validate='many_to_one')
    if bd.episode.isna().any():
        raise ValueError('windows of videos that are not in the manifest')
    bd = bd.sort_values(['sub_id', 'start_frame'], kind='stable')

    out = out_dir / 'behavioral_data_by_episodes_and_age_groups.xlsx'
    with pd.ExcelWriter(out) as writer:
        for episode in range(1, 7):
            for age in (3, 6):
                sheet = bd[(bd.episode == episode) & (bd.age_months == age)][COLS]
                sheet.to_excel(writer, sheet_name=f'ep{episode}_{age}m', index=False)
    print(f'wrote {out}: {len(bd)} windows in 12 sheets')


if __name__ == '__main__':
    main()
