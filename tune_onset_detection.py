#!/usr/bin/env python3
"""Dataset-agnostic hyper-parameter tuning for per-stem onset detection.

Searches the detection parameters used by this repository (per-stem
`threshold`, `min_separation`, band `cutoff`s) with Optuna, maximizing
onset F1 against reference annotations. The script works with any
dataset that provides per-track onset annotations; parameter sets such
as `DETECTION_PARAMS` in `single_audio_onset_detection.py` can be
obtained with this tool.

Expected inputs
  --pred_root       directory containing stem_0 ... stem_4 subdirectories,
                    each holding the separated wav files (one per track/segment)
  --annotation_dir  directory with one annotation file per track named
                    <track>.txt, lines formatted as: <onset_time_sec> <label>
  --class_map       optional JSON file mapping annotation labels to stem
                    names (kick/snare/toms/hi_hats/cymbals); a default map
                    covering common drum-kit label schemes is built in

Example
  python tune_onset_detection.py \
      --pred_root /path/to/val_0 \
      --annotation_dir /path/to/annotations \
      --stems kick,snare --n_trials 50 --tolerance_ms 50
"""
import argparse
import json
from pathlib import Path

import numpy as np

from single_audio_onset_detection import (
    detect_kick_onsets,
    detect_snare_onsets,
    detect_toms_onsets,
    detect_hi_hats_onsets,
    detect_cymbals_onsets,
)

STEM_ORDER = ['kick', 'snare', 'toms', 'hi_hats', 'cymbals']

DEFAULT_CLASS_MAP = {
    # generic names
    'kick': 'kick', 'snare': 'snare', 'toms': 'toms', 'tom': 'toms',
    'hi_hats': 'hi_hats', 'hihat': 'hi_hats', 'hh': 'hi_hats',
    'cymbals': 'cymbals', 'cymbal': 'cymbals',
    # common abbreviated label schemes
    'KD': 'kick', 'BD': 'kick',
    'SD': 'snare', 'SDB': 'snare', 'SDD': 'snare', 'SDF': 'snare',
    'SDG': 'snare', 'SDNS': 'snare', 'CS': 'snare',
    'HIT': 'toms', 'LT': 'toms', 'MT': 'toms', 'HT': 'toms',
    'LFT': 'toms', 'MHT': 'toms', 'TT': 'toms',
    'CHH': 'hi_hats', 'OHH': 'hi_hats', 'PHH': 'hi_hats', 'HH': 'hi_hats',
    'CRC': 'cymbals', 'CRR': 'cymbals', 'CHC': 'cymbals', 'RDC': 'cymbals',
    'RDB': 'cymbals', 'SPC': 'cymbals', 'CR': 'cymbals', 'RD': 'cymbals',
}


def f1_at_tolerance(pred, gt, tol):
    """Greedy one-to-one onset matching within +-tol seconds."""
    pred, gt = sorted(pred), sorted(gt)
    if not pred and not gt:
        return 1.0
    if not pred or not gt:
        return 0.0
    used = [False] * len(gt)
    tp = 0
    for p in pred:
        best, best_d = -1, tol
        for j, g in enumerate(gt):
            if used[j]:
                continue
            d = abs(p - g)
            if d <= best_d:
                best, best_d = j, d
        if best >= 0:
            used[best] = True
            tp += 1
    prec = tp / len(pred)
    rec = tp / len(gt)
    return 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)


def load_annotations(annotation_dir, class_map):
    anns = {}
    for f in sorted(Path(annotation_dir).glob('*.txt')):
        per_stem = {s: [] for s in STEM_ORDER}
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                t = float(parts[0])
            except ValueError:
                continue
            stem = class_map.get(parts[1], class_map.get(parts[1].upper()))
            if stem:
                per_stem[stem].append(t)
        anns[f.stem] = per_stem
    return anns


def detect(stem, wav, trial_params):
    fn = {'kick': detect_kick_onsets, 'snare': detect_snare_onsets,
          'toms': detect_toms_onsets, 'hi_hats': detect_hi_hats_onsets,
          'cymbals': detect_cymbals_onsets}[stem]
    return fn(str(wav), **trial_params)


def suggest_params(trial, stem):
    p = {'threshold': trial.suggest_float('threshold', 0.05, 0.95),
         'min_separation': trial.suggest_float('min_separation', 0.02, 0.3)}
    if stem == 'toms':
        p['cutoff_low'] = trial.suggest_float('cutoff_low', 100, 800, log=True)
        p['cutoff_high'] = trial.suggest_float('cutoff_high', 800, 4000, log=True)
    else:
        p['cutoff'] = trial.suggest_float('cutoff', 100, 8000, log=True)
    return p


def main():
    import optuna

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred_root', required=True)
    ap.add_argument('--annotation_dir', required=True)
    ap.add_argument('--class_map', default=None, help='JSON file {label: stem_name}')
    ap.add_argument('--stems', default=','.join(STEM_ORDER))
    ap.add_argument('--n_trials', type=int, default=50)
    ap.add_argument('--tolerance_ms', type=int, default=50)
    ap.add_argument('--max_tracks', type=int, default=0,
                    help='optionally subsample tracks for faster search (0 = all)')
    ap.add_argument('--out_json', default='tuned_onset_params.json')
    args = ap.parse_args()

    class_map = DEFAULT_CLASS_MAP
    if args.class_map:
        class_map = {**DEFAULT_CLASS_MAP, **json.load(open(args.class_map))}
    anns = load_annotations(args.annotation_dir, class_map)
    tol = args.tolerance_ms / 1000.0
    pred_root = Path(args.pred_root)

    best_all = {}
    for stem in args.stems.split(','):
        stem = stem.strip()
        stem_dir = pred_root / f'stem_{STEM_ORDER.index(stem)}'
        wavs = [w for w in sorted(stem_dir.glob('*.wav')) if w.stem in anns]
        if args.max_tracks:
            wavs = wavs[:args.max_tracks]
        if not wavs:
            print(f'[{stem}] no wav/annotation pairs found under {stem_dir}, skipped')
            continue
        print(f'[{stem}] tuning on {len(wavs)} tracks, {args.n_trials} trials')

        def objective(trial, stem=stem, wavs=wavs):
            params = suggest_params(trial, stem)
            scores = [f1_at_tolerance(detect(stem, w, params), anns[w.stem][stem], tol)
                      for w in wavs]
            return float(np.mean(scores))

        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
        best_all[stem] = {'f1': study.best_value, **study.best_params}
        print(f'[{stem}] best F1@{args.tolerance_ms}ms = {study.best_value:.4f}')
        print(f'[{stem}] params = {study.best_params}')

    Path(args.out_json).write_text(json.dumps(best_all, indent=2))
    print(f'saved -> {args.out_json}')


if __name__ == '__main__':
    main()
