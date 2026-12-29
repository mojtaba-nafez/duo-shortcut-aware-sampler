"""Sudoku accuracy across training seeds.

Mean +- std per configuration (run name without -s<seed>) and, for each
CTR-Reg configuration, the per-seed difference to the lambda = 0 run of the
same difficulty and seed (same initialization and data order), with an exact
sign-flip test over those seeds.

usage: python analysis/seed_table.py outputs/sudoku/eval [--tag ancestral] \
           [--greedy 0,10]
"""
import argparse
import glob
import itertools
import json
import os
import re
import statistics as st


def ms(v):
  # mean +- std (just the value for a single seed).
  return (f'{st.mean(v):6.2f} +- {st.stdev(v):4.2f}' if len(v) > 1
          else f'{v[0]:6.2f}        ')


def flip_p(d):
  # Exact sign-flip test: share of the 2^n sign patterns of the per-seed
  # differences whose |sum| is at least the observed one.
  return sum(abs(sum(s * x for s, x in zip(sg, d))) >= abs(sum(d)) - 1e-9
             for sg in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('root')
  ap.add_argument('--tag', default='ancestral')
  ap.add_argument('--greedy', default='0,10')
  a = ap.parse_args()
  A, G = {}, set(map(int, a.greedy.split(',')))  # A[(config, seed, T, steps, k)] = solved %
  for f in glob.glob(f'{a.root}/*-s*/{a.tag}/T*/sudoku_steps*.json'):
    m = re.fullmatch(r'(.+)-s(\d+)', f.split(os.sep)[-4])
    j = json.load(open(f))
    if m and j['greedy_steps'] in G:
      A[(m.group(1), int(m.group(2)), j['temperature'], j['steps'],
         j['greedy_steps'])] = 100 * j['accuracy']
  for T, S, k in sorted({key[2:] for key in A},
                        key=lambda x: (-x[0], x[1], x[2])):
    print(f'\nT={T}, steps={S}, greedy={k}')
    for c in sorted({key[0] for key in A}):
      acc = {s: v for (cc, s, t, ss, kk), v in A.items()
             if (cc, t, ss, kk) == (c, T, S, k)}
      ctl = c.split('-lam')[0] + '-lam0'  # the lambda = 0 run
      if not acc:
        continue
      line = (f"  {c:24s} n={len(acc)}  {ms(list(acc.values()))}  "
              f"[{', '.join(f's{s} {v:.2f}' for s, v in sorted(acc.items()))}]")
      d = [acc[s] - A[(ctl, s, T, S, k)] for s in sorted(acc)
           if (ctl, s, T, S, k) in A]
      if c != ctl and d:
        line += (f"   vs lambda=0, same seeds: {st.mean(d):+.2f}"
                 + (f' +- {st.stdev(d):.2f}' if len(d) > 1 else '')
                 + f", ahead on {sum(x > 0 for x in d)}/{len(d)} seeds"
                 + (f', sign-flip p={flip_p(d):.3f}' if len(d) > 1 else ''))
      print(line)


if __name__ == '__main__':
  main()
