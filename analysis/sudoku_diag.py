"""Sudoku eval diagnostics per run: how wrong the failed grids are, and how
much of them the greedy steps rewrite and fix.

usage: python analysis/sudoku_diag.py <out>/eval [--tag ancestral] \
           [--runs hard-lam0-s1,hard-lam0.02-s1]
       (reads the JSONs written by sudoku_eval)
"""
import argparse
import glob
import json
import os

import numpy as np


def col(r, key):
  # Per-puzzle values of `key` in an eval JSON.
  return np.array([x[key] for x in r['records']])


def pct(x):
  return f'{100 * x:.1f}'


def changed_per_failed(r, bad, K):
  # Mean number of cells rewritten in eval JSON r, over the grids that
  # failed at k=0.
  return f"{col(r, 'changed')[bad].mean():.2f}" if K and bad.any() else '-'


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('root')
  ap.add_argument('--tag', default='ancestral')
  ap.add_argument('--runs', default='',
                  help='comma-separated run names (default: all)')
  a = ap.parse_args()
  R = {}  # (run, T, steps, greedy steps) -> eval JSON
  for f in glob.glob(f'{a.root}/*/{a.tag}/T*/sudoku_steps*.json'):
    n = os.path.relpath(f, a.root).split(os.sep)[0]
    if not a.runs or n in a.runs.split(','):
      r = json.load(open(f))
      R[(n, r['temperature'], r['steps'], r['greedy_steps'])] = r
  print('\t'.join(['run', 'T', 'steps', 'K', 'solved_k0', 'solved_kK',
                   'empty_cell_acc_k0', 'failed_k0',
                   'wrong_cells_per_failed (mean / median)',
                   'failed_with_<=4_wrong_%', 'fixed_by_greedy_%_of_failed',
                   'cells_rewritten_k1_per_failed',
                   'cells_rewritten_kK_per_failed']))
  for n, T, s, _ in sorted(k for k in R if k[3] == 0):
    K = max(k[3] for k in R if k[:3] == (n, T, s))
    r0, rK, r1 = R[(n, T, s, 0)], R[(n, T, s, K)], R.get((n, T, s, 1))
    ok0, okK = col(r0, 'correct'), col(rK, 'correct')
    bad = ~ok0
    w = col(r0, 'wrong_cells')[bad]
    print('\t'.join(map(str, [
      n, T, s, K, f'{100 * ok0.mean():.2f}', f'{100 * okK.mean():.2f}',
      f"{100 * r0['cell_acc_empty']:.2f}", int(bad.sum()),
      f'{w.mean():.1f} / {np.median(w):.0f}' if bad.any() else '-',
      pct((w <= 4).mean()) if bad.any() else '-',
      pct((okK & bad).sum() / max(1, bad.sum())),
      changed_per_failed(r1, bad, K) if r1 else '-',
      changed_per_failed(rK, bad, K)])))


if __name__ == '__main__':
  main()
