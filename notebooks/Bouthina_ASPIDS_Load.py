"""Resolve original ASPIDS WAV paths without guessing filenames or labels.
Run in Kaggle after attaching the official dataset; provide metadata CSV path.
"""
from pathlib import Path
import argparse
import pandas as pd

SLUG = 'stored-product-insect-database-spidb-aspids'

def resolve(metadata_path, dataset_root):
    df = pd.read_csv(metadata_path)
    root = Path(dataset_root).resolve(strict=True)
    if not df['sample_id'].is_unique or not df['file_path'].is_unique:
        raise ValueError('Duplicate sample IDs or original paths')
    paths, missing = [], []
    for row in df.itertuples(index=False):
        old = Path(row.file_path)
        if SLUG not in old.parts:
            raise ValueError(f'Unexpected source path: {old}')
        rel = Path(*old.parts[old.parts.index(SLUG)+1:])
        candidate = (root / rel).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            missing.append(str(rel))
        paths.append(str(candidate))
    if missing:
        raise FileNotFoundError(f'{len(missing)} paths unresolved; check dataset root/version. Examples: {missing[:3]}')
    if len(set(paths)) != len(df):
        raise ValueError('Resolved paths are not unique')
    df['resolved_wav_path'] = paths
    return df

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--root', required=True, help='Directory corresponding to dataset slug (contains aspids/)')
    parser.add_argument('--output', default='ASPIDS_Resolved_Metadata.csv')
    args = parser.parse_args()
    df = resolve(args.metadata, args.root)
    df.to_csv(args.output, index=False)
    print(f'Resolved {len(df)} WAV paths; original metadata preserved.')
    print(df.groupby(['grain_type','insect_presence']).size())
