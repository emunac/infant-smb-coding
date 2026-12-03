"""
Step 0 - video manifest and infant-level train/test split (paper: "Participants and Video Dataset",
Table 1).

Every video coded in the "baby position" sheet is marked usable or excluded (infant not separable
from the adult in the frame: position "together"/"adult"; or no video file). The split is drawn over
infants (seed 42, 70% of 20 infants -> 14 train / 6 test), so all recordings of an infant, at both
ages and in all episodes, are in one partition.

Output ($SMB_DATA_ROOT/splits/, contains participant IDs - not part of the public repository):
    video_manifest_v2.csv  one row per coded video
    subject_split_v2.csv   child_id, split (child = one infant at one age)
    baby_split_v2.csv      raw_subject_id, split
and results/dataset/table1.csv (recordings per episode, age and split).
"""
import argparse
import math

import numpy as np
import pandas as pd

from smb import paths, report

EXCLUDED_POSITIONS = {'together', 'adult'}


def build_manifest() -> pd.DataFrame:
    child_map = {(int(r['ID']), int(r['Age'])): int(r['Sub no']) for _, r in report.sheet('sub_ID').iterrows()}
    rows = []
    for _, row in report.sheet('baby position').iterrows():
        video_key = str(row['Video']).strip()  # e.g. "sub 3447 ep4 3m"
        _, raw_id, ep, age = video_key.split()
        raw_id, episode, age_months = int(raw_id), int(ep[2:]), int(age[:-1])
        # keep the key's exact spelling: some file names have a double space ("sub 1234  ep3")
        mp4 = paths.data_root() / f'ep{episode} {age_months}m' / f"{video_key.rsplit(' ', 1)[0]}.mp4"
        position = str(row['Baby Position']).strip()
        reason = f'position_{position}' if position in EXCLUDED_POSITIONS else ('' if mp4.exists() else 'no_mp4')
        child_no = child_map[(raw_id, age_months)]
        rows.append({'video_key': video_key, 'episode': episode, 'age_months': age_months,
                     'raw_subject_id': raw_id, 'child_no': child_no, 'child_id': f'child_{child_no:02d}',
                     'baby_position': position, 'mp4_path': str(mp4), 'usable': reason == '',
                     'exclude_reason': reason})
    return pd.DataFrame(rows)


def split_infants(infants, train_ratio: float, seed: int) -> dict:
    infants = sorted(infants)
    np.random.RandomState(seed).shuffle(infants)
    n_train = min(max(1, int(math.floor(len(infants) * train_ratio))), len(infants) - 1)
    return {b: ('train' if i < n_train else 'test') for i, b in enumerate(infants)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train-ratio', type=float, default=0.7)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    out = paths.splits_dir()
    out.mkdir(parents=True, exist_ok=True)

    m = build_manifest()
    split = split_infants(m[m.usable].raw_subject_id.unique().tolist(), args.train_ratio, args.seed)
    m['split'] = m.raw_subject_id.map(split)
    m.loc[~m.usable, 'split'] = ''
    usable = m[m.usable]
    assert usable.groupby('raw_subject_id').split.nunique().max() == 1
    assert usable.groupby('child_id').split.nunique().max() == 1

    m.to_csv(out / 'video_manifest_v2.csv', index=False)
    usable[['child_id', 'split']].drop_duplicates().sort_values('child_id').to_csv(out / 'subject_split_v2.csv', index=False)
    pd.DataFrame(sorted(split.items()), columns=['raw_subject_id', 'split']).to_csv(out / 'baby_split_v2.csv', index=False)

    table1 = pd.crosstab(usable.episode, [usable.age_months, usable.split], margins=True, margins_name='Total')
    table1.to_csv(paths.results_dir('dataset') / 'table1.csv')
    print(f'coded videos: {len(m)}, usable: {len(usable)}')
    print('excluded:\n' + m[~m.usable][['video_key', 'exclude_reason']].to_string(index=False))
    print('infants per split:', pd.Series(split).value_counts().to_dict())
    print('\nTable 1 (usable recordings by episode, age, split)\n' + table1.to_string())


if __name__ == '__main__':
    main()
