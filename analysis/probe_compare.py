"""Random-corruption probe per noise level, read from the nelbo_<step>.json
that every validation writes into the run directory
(trainer_base.on_validation_epoch_end): retention = clean-token accuracy,
revision = corrupted-token accuracy, last validation of each run.

usage: python analysis/probe_compare.py outputs/sudoku/train/hard-lam0-s1 \
           outputs/sudoku/train/hard-lam0.02-s1
       (any run directories, e.g. the TinyGSM fine-tunes)
"""
import glob
import json
import os
import re
import sys


def pct(v):
  return ' '.join('    -' if x is None else f'{100 * x:5.1f}' for x in v)


def _step(path):
  # .../nelbo_<step>.json -> step
  return int(re.search(r'_(\d+)\.json$', path).group(1))


def main():
  for d in sys.argv[1:]:
    f = max(glob.glob(f'{d}/nelbo_*.json'), key=_step)
    j = json.load(open(f))
    o, b = j['overall'], j['per_t_bin']
    print(f"{os.path.basename(d.rstrip('/'))}  "
          f"(step {j['setup']['global_step']}, {os.path.basename(f)}): "
          f"clean {100 * o['acc_clean']:.2f}%, "
          f"corrupted {100 * o['acc_corrupt']:.2f}%, "
          f"NELBO/token {o['nelbo_per_token']:.4f}")
    print('  t (bin centre) '
          + ' '.join(f'{c:5.2f}' for c in b['t_bin_centers']))
    print('  clean acc %    ' + pct(b['acc_clean']))
    print('  corrupt acc %  ' + pct(b['acc_corrupt']))
    h = sorted((_step(p), p) for p in glob.glob(f'{d}/nelbo_*.json'))
    print('  NELBO/token by validation step: ' + ', '.join(
      f"{s}: {json.load(open(p))['overall']['nelbo_per_token']:.4f}"
      for s, p in h))


if __name__ == '__main__':
  main()
