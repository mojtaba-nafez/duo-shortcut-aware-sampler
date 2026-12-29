"""Sudoku for the DUO codebase, following S-FLM (arXiv:2605.11125): puzzle generation, tokenizer, data loaders, evaluation.

Data: per difficulty (easy / medium / hard = 40 / 35 / 30 givens), a random
full grid is carved cell by cell, in random order, for as long as the
solution stays unique; 48k train / 2k valid / 2k test puzzles, no
duplicates, cached as one .npz.

Sequence (180 tokens, vocabulary 12 = digits 0-9, [BOS], [SEP]): the puzzle
(0 = empty) row by row with [SEP] between rows, [BOS], then the solution
with [SEP] after every row. The first 90 tokens (puzzle + [BOS]) are the
prompt: never noised and not scored (data.keep_prompt_clean,
attention_mask = loss mask), as for TinyGSM.

Eval (mode=sudoku_eval via sudoku_main.py): prompt clamped, S-FLM ancestral
sampler or confidence sampler (tinygsm.py), optional greedy-tail steps
scored after every step; a puzzle is solved if its 81 digits equal the
(unique) solution.

No other repo file imports this module (sudoku_main.py plugs it in at
runtime), so runs launched with main.py are untouched. Keep the module name:
Sudoku checkpoints pickle `sudoku.SudokuTokenizer`.

  python sudoku.py generate --out data/sudoku --difficulty easy,medium,hard --workers 16
  python sudoku.py summarize outputs/sudoku/eval --tag ancestral --pairs hard-lam0.02-s1:hard-lam0-s1
"""
import argparse
import glob
import json
import math
import os
import random
import time

import numpy as np
import torch

GIVENS = {'easy': 40, 'medium': 35, 'hard': 30}
# Vocabulary size, [BOS] and [SEP] ids, sequence length, prompt length
# (puzzle + [BOS]).
V, BOS, SEP, L, P = 12, 10, 11, 180, 90
# Token positions of the 81 cells in the puzzle and in the solution.
PUZ_POS = np.array([r * 10 + c for r in range(9) for c in range(9)])
SOL_POS = P + PUZ_POS


# ---------------------------------------------------------------------------
# Puzzles (pure Python, bitmask DFS)
# ---------------------------------------------------------------------------
BOX = [(i // 27) * 3 + (i % 9) // 3 for i in range(81)]  # box of each cell
POP = [bin(m).count('1') for m in range(1024)]  # number of set bits


def _search(cells, rows, cols, boxes, empty, limit, rng=None):
  """DFS with the fewest-candidates heuristic.

  Returns the number of solutions found, stopping at `limit`. With limit=1
  the first solution is left in `cells`. rng shuffles the digit order
  (random full grids).
  """
  if not empty:
    return 1
  best, bj, bm = 10, 0, 0
  for j, i in enumerate(empty):
    m = 0x3FE & ~(rows[i // 9] | cols[i % 9] | boxes[BOX[i]])
    n = POP[m]
    if n < best:
      best, bj, bm = n, j, m
    if n <= 1:
      break
  if best == 0:
    return 0
  i = empty[bj]
  rest = empty[:bj] + empty[bj + 1:]
  r, c, k = i // 9, i % 9, BOX[i]
  total = 0
  ds = [d for d in range(1, 10) if bm >> d & 1]
  if rng is not None:
    rng.shuffle(ds)
  for d in ds:
    b = 1 << d
    rows[r] |= b
    cols[c] |= b
    boxes[k] |= b
    cells[i] = d
    total += _search(cells, rows, cols, boxes, rest, limit - total, rng)
    rows[r] ^= b
    cols[c] ^= b
    boxes[k] ^= b
    if total >= limit:
      return total
    cells[i] = 0
  return total


def _masks(cells):
  """Digit bitmasks per row / column / box and the empty cells (None if a
  digit is repeated)."""
  rows, cols, boxes, empty = [0] * 9, [0] * 9, [0] * 9, []
  for i, v in enumerate(cells):
    if not v:
      empty.append(i)
      continue
    b = 1 << v
    if (rows[i // 9] | cols[i % 9] | boxes[BOX[i]]) & b:
      return None
    rows[i // 9] |= b
    cols[i % 9] |= b
    boxes[BOX[i]] |= b
  return rows, cols, boxes, empty


def count_solutions(cells, limit=2):
  m = _masks(cells)
  return 0 if m is None else _search(list(cells), *m, limit)


def make_puzzle(rng, givens):
  """Random full grid, then empty cells in random order, keeping a removal
  only if the solution stays unique."""
  while True:
    sol = [0] * 81
    _search(sol, *_masks(sol), 1, rng)
    puz, n, order = sol[:], 81, rng.sample(range(81), 81)
    for i in order:
      if n == givens:
        break
      puz[i] = 0
      if count_solutions(puz) == 1:
        n -= 1
      else:
        puz[i] = sol[i]
    if n == givens:
      return puz, sol


def _chunk(args):
  # Deterministic in (difficulty, seed, chunk index).
  d, seed, c, n = args
  rng = random.Random(f'{seed}|{d}|{c}')
  return [make_puzzle(rng, GIVENS[d]) for _ in range(n)]


def generate(difficulty, n_total, seed=0, workers=1, chunk=200):
  """n_total distinct puzzles in a fixed order (the same for any number of
  workers)."""
  import multiprocessing as mp
  out, seen, c, t0 = [], set(), 0, time.time()
  with mp.Pool(max(1, workers)) as pool:
    while len(out) < n_total:
      k = math.ceil((n_total - len(out)) / chunk)
      for res in pool.imap(
          _chunk, [(difficulty, seed, c + j, chunk) for j in range(k)]):
        for p, s in res:
          if len(out) < n_total and bytes(p) not in seen:
            seen.add(bytes(p))
            out.append((p, s))
        print(f'  {difficulty}: {len(out)}/{n_total} puzzles, '
              f'{time.time() - t0:.0f}s', end='\r', flush=True)
      c += k
  print()
  return tuple(np.array([x[j] for x in out], dtype=np.int8) for j in (0, 1))


def valid_grids(g, puz=None):
  """(N, 81) -> (N,) bool: every row, column and box is a permutation of
  1..9 (and, given puz, every clue is kept)."""
  g = np.asarray(g).reshape(-1, 9, 9)
  want = np.arange(1, 10)
  units = (g, g.transpose(0, 2, 1),
           g.reshape(-1, 3, 3, 3, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 9, 9))
  ok = np.all([(np.sort(u, -1) == want).all((1, 2)) for u in units], 0)
  return (ok if puz is None
          else ok & ((puz == 0) | (puz == g.reshape(-1, 81))).all(1))


def data_path(d):
  # d = config.data (or anything with these fields).
  return (f'{d.cache_dir}/{d.difficulty}_g{GIVENS[d.difficulty]}'
          f'_n{d.n_train}-{d.n_valid}-{d.n_test}_seed{d.data_seed}.npz')


def load_or_generate(path, difficulty, n_train, n_valid, n_test, seed=0,
                     workers=1):
  """{'train' | 'valid' | 'test': (puzzles, solutions)}, each (N, 81) int8.

  Generated once (by rank 0) and cached at `path`.
  """
  if int(os.environ.get('RANK', os.environ.get('SLURM_PROCID', 0))) > 0:
    while not os.path.exists(path):
      time.sleep(10)
  if not os.path.exists(path):
    print(f'Generating {n_train + n_valid + n_test} {difficulty} Sudoku '
          f'puzzles ({GIVENS[difficulty]} givens) -> {path}')
    puz, sol = generate(difficulty, n_train + n_valid + n_test, seed, workers)
    assert (valid_grids(sol, puz).all()
            and ((puz > 0).sum(1) == GIVENS[difficulty]).all()), (
      'generator produced an invalid puzzle')
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'wb') as f:
      np.savez_compressed(f, puzzles=puz, solutions=sol,
                          n=np.array([n_train, n_valid, n_test]))
    os.replace(tmp, path)
  z = np.load(path)
  puz, sol, (a, b, _) = z['puzzles'], z['solutions'], z['n'].tolist()
  return {'train': (puz[:a], sol[:a]),
          'valid': (puz[a:a + b], sol[a:a + b]),
          'test': (puz[a + b:], sol[a + b:])}


# ---------------------------------------------------------------------------
# Tokens and data loaders
# ---------------------------------------------------------------------------
class SudokuTokenizer:
  """12 tokens: digits 0-9 (0 = empty cell, puzzle only), [BOS] (puzzle ->
  solution) and [SEP] (end of a row)."""
  vocab_size, bos_token_id, eos_token_id, pad_token_id, sep_token_id, mask_token_id = V, BOS, SEP, SEP, SEP, None
  bos_token, eos_token, pad_token, sep_token, mask_token = '[BOS]', '[SEP]', '[SEP]', '[SEP]', None

  def __len__(self):
    return V

  def decode(self, ids, **kw):
    return ''.join('0123456789>|'[int(i)]
                   for i in (ids.tolist() if torch.is_tensor(ids) else ids))

  def batch_decode(self, batch, **kw):
    return [self.decode(x) for x in batch]


def encode(puz, sol):
  """(N, 81) puzzles and solutions -> (N, 180) token ids."""
  x = np.full((len(puz), L), SEP, dtype=np.int64)
  x[:, P - 1] = BOS
  x[:, PUZ_POS] = puz
  x[:, SOL_POS] = sol
  return torch.from_numpy(x)


class SudokuDataset(torch.utils.data.Dataset):
  def __init__(self, puz, sol):
    # attention_mask = loss mask: the solution half only.
    self.x, self.m = encode(puz, sol), (torch.arange(L) >= P).long()

  def __len__(self):
    return len(self.x)

  def __getitem__(self, i):
    return {'input_ids': self.x[i], 'attention_mask': self.m}


def get_dataloaders(config, tokenizer, skip_train=False, skip_valid=False,
                    valid_seed=None):
  d, lo = config.data, config.loader
  assert config.model.length == L, f'set model.length={L} for Sudoku'
  assert lo.num_workers > 0, (
    'loader.num_workers must be > 0 (trainer_base rebuilds the train loader '
    'with persistent workers)')
  ndev = (config.trainer.devices if isinstance(config.trainer.devices, int)
          else max(torch.cuda.device_count(), 1))
  assert lo.global_batch_size == (
    lo.batch_size * config.trainer.num_nodes * ndev
    * config.trainer.accumulate_grad_batches), 'inconsistent batch sizes'
  sp = load_or_generate(data_path(d), d.difficulty, d.n_train, d.n_valid,
                        d.n_test, d.data_seed, int(d.get('gen_workers', 8)))
  g = None if valid_seed is None else torch.Generator().manual_seed(valid_seed)
  train = None if skip_train else torch.utils.data.DataLoader(
    SudokuDataset(*sp['train']), batch_size=lo.batch_size, shuffle=True,
    num_workers=lo.num_workers, pin_memory=lo.pin_memory,
    persistent_workers=True)
  valid = None if skip_valid else torch.utils.data.DataLoader(
    SudokuDataset(*sp['valid']), batch_size=lo.eval_batch_size,
    shuffle=g is not None, generator=g, num_workers=0)
  for dl in (train, valid):
    if dl is not None:
      # main._train builds the model with valid_ds.tokenizer.
      dl.tokenizer = tokenizer
  return train, valid


# ---------------------------------------------------------------------------
# Evaluation (mode=sudoku_eval)
# ---------------------------------------------------------------------------
@torch.no_grad()
def sudoku_eval(diffusion_model, config, logger, tokenizer):
  """Solves the test (or valid) puzzles for every value in sudoku_eval.steps.

  Writes one JSON per (steps, greedy step k). Config (`sudoku_eval.*`, all
  optional): split ('test'), greedy_steps (0), sampler ('ancestral' or
  'confidence'), revise (True), batch_size (256), n (all puzzles),
  temperature (1.0), output_dir (cwd), steps ([180]).
  """
  from tinygsm import (generate_confidence, generate_with_prefix,
                       greedy_tail_step, _mcnemar_p)
  assert config.algo.name in ('duo', 'duo_base'), (
    'the samplers in tinygsm.py implement the uniform-state (DUO) posterior '
    'only')
  torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
  dev = 'cuda' if torch.cuda.is_available() else 'cpu'
  model = diffusion_model.load_from_checkpoint(
    config.eval.checkpoint_path, tokenizer=tokenizer, config=config).to(dev)
  if config.eval.disable_ema:
    model.ema = None
  model._eval_mode()
  e = config.get('sudoku_eval') or {}
  d = config.data
  split, G, S, rev, bs, n = (
    e.get('split', 'test'), int(e.get('greedy_steps', 0)),
    e.get('sampler', 'ancestral'), bool(e.get('revise', True)),
    int(e.get('batch_size', 256)), e.get('n', None))
  T, Ts = float(e.get('temperature', 1.0)), str(e.get('temperature', 1.0))
  assert S in ('ancestral', 'confidence') and T >= 0, (S, T)
  out_dir = e.get('output_dir', os.getcwd())
  os.makedirs(out_dir, exist_ok=True)
  tag = S if S == 'ancestral' else f"{S}-{'revise' if rev else 'freeze'}"
  puz, sol = load_or_generate(
    data_path(d), d.difficulty, d.n_train, d.n_valid, d.n_test, d.data_seed,
    int(d.get('gen_workers', 8)))[split]
  puz, sol = puz[:n], sol[:n]
  N = len(puz)
  pre = encode(puz, sol)[:, :P]
  empty = puz == 0
  steps_list = e.get('steps', [180])
  steps_list = ([steps_list] if isinstance(steps_list, int)
                else list(steps_list))
  for steps in steps_list:
    torch.manual_seed(config.seed)
    grids = [[] for _ in range(G + 1)]
    for i in range(0, N, bs):
      p = pre[i:i + bs].to(dev)
      lens = torch.full((len(p),), P, device=dev)
      if S == 'ancestral':
        x = generate_with_prefix(model, p, lens, steps, T)
      else:
        x = generate_confidence(model, p, lens, steps, T, rev)
      for k in range(G + 1):
        if k:
          x, _ = greedy_tail_step(model, x, p, lens)
        grids[k].append(x[:, SOL_POS].cpu().numpy())
      logger.info(f'Sudoku {d.difficulty} {tag} steps={steps} T={Ts}: '
                  f'{min(i + bs, N)}/{N}')
    grids = [np.concatenate(g) for g in grids]
    ok0 = None
    for k, g in enumerate(grids):
      ok = (g == sol).all(1)
      valid = valid_grids(g, puz)
      chg = (g != grids[k - 1]).sum(1) if k else np.zeros(N, int)
      ok0 = ok if k == 0 else ok0
      res = {
        'checkpoint': config.eval.checkpoint_path,
        'difficulty': d.difficulty,
        'givens': GIVENS[d.difficulty],
        'split': split,
        'sampler': tag,
        'steps': steps,
        'greedy_steps': k,
        'nfe': steps + k,
        'temperature': T,
        'num_total': N,
        'accuracy': float(ok.mean()),
        'valid_rate': float(valid.mean()),
        'cell_acc_empty': float((g == sol)[empty].mean()),
        'cell_acc_given': float((g == sol)[~empty].mean()),
        'cells_changed_this_step': float(chg.mean()),
        'records': [
          {'i': j,
           'correct': bool(ok[j]),
           'valid': bool(valid[j]),
           'wrong_cells': int((g[j] != sol[j]).sum()),
           'changed': int(chg[j]),
           'pred': ''.join('0123456789>|'[v] for v in g[j])}
          for j in range(N)]}
      out_name = f"sudoku_steps{steps}_T{Ts}{f'_greedy{k}' if k else ''}.json"
      with open(os.path.join(out_dir, out_name), 'w') as f:
        json.dump(res, f)
      # Discordant pairs vs k = 0, on the same puzzles.
      b, c = int((ok0 & ~ok).sum()), int((ok & ~ok0).sum())
      logger.info(
        f'Sudoku {d.difficulty} {tag} steps={steps} greedy={k} T={Ts}: '
        f'solved {100 * ok.mean():.2f}% ({ok.sum()}/{N}) | '
        f'valid {100 * valid.mean():.2f}% | '
        f'empty-cell acc {100 * res["cell_acc_empty"]:.2f}%'
        + (f' | vs greedy=0: +{c}/-{b}, McNemar p={_mcnemar_p(b, c):.3g}'
           f' | cells changed {chg.mean():.2f}' if k else ''))


def summarize(root, tag='ancestral', pairs=(), out=None):
  """Tables from the eval JSONs under root/<run>/<tag>/T<temp>/.

  Per pair 'A:B' (A = CTR-Reg, B = its control): solved % per (temperature,
  steps, greedy k), each run's puzzles gained/lost vs its own k=0, and A - B
  on the same puzzles (exact McNemar).
  """
  from tinygsm import _mcnemar_p
  D = {}
  for f in glob.glob(f'{root}/*/{tag}/T*/sudoku_steps*.json'):
    r = json.load(open(f))
    D[(os.path.relpath(f, root).split(os.sep)[0], r['temperature'],
       r['steps'], r['greedy_steps'])] = [x['correct'] for x in r['records']]

  def vs(x, y):
    # Puzzles gained / lost by x relative to y, with the McNemar p-value.
    if not (x and y):
      return ''
    gained = sum(a > b for a, b in zip(x, y))
    lost = sum(b > a for a, b in zip(x, y))
    return f'+{gained}/-{lost} p={_mcnemar_p(gained, lost):.3f}'

  def acc(x):
    return f'{100 * sum(x) / len(x):.2f}' if x else '-'

  def keys(names):
    # (temperature, steps, greedy) settings evaluated for any of `names`.
    return sorted({k[1:] for k in D if k[0] in names},
                  key=lambda x: (-x[0], x[1], x[2]))

  rows = []
  for a, b in (pairs or [(n, None) for n in sorted({k[0] for k in D})]):
    rows += [f'# {a}' + (f' vs {b}' if b else ''),
             '\t'.join(['T', 'steps', 'greedy']
                       + ([b, f'{b} vs greedy0'] if b else [])
                       + [a, f'{a} vs greedy0']
                       + ([f'{a} - {b}'] if b else []))]
    for t, s, k in keys((a, b)):
      def g(n, j=k):
        return D.get((n, t, s, j))
      A, B = g(a), g(b) if b else None
      rows.append('\t'.join(
        [str(t), str(s), str(k)]
        + ([acc(B), vs(B, g(b, 0)) if k else ''] if b else [])
        + [acc(A), vs(A, g(a, 0)) if k else '']
        + ([f'{100 * (sum(A) - sum(B)) / len(A):+.2f} ({vs(A, B)})'
            if A and B else ''] if b else [])))
    rows.append('')
  txt = '\n'.join(rows)
  print(txt)
  open(out or f'{root}/summary_{tag}.tsv', 'w').write(txt)
  return txt


if __name__ == '__main__':
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  sub = ap.add_subparsers(dest='cmd', required=True)
  g = sub.add_parser('generate', help='generate and cache the puzzles (CPU)')
  g.add_argument('--out', required=True)
  g.add_argument('--difficulty', default='easy,medium,hard')
  for k, v in (('--n-train', 48000), ('--n-valid', 2000), ('--n-test', 2000),
               ('--seed', 0), ('--workers', os.cpu_count())):
    g.add_argument(k, type=int, default=v)
  s = sub.add_parser('summarize', help='tables from the eval JSONs')
  s.add_argument('root')
  s.add_argument('--tag', default='ancestral')
  s.add_argument('--pairs', default='', help="'A:B C:D' (A vs control B)")
  s.add_argument('--out', default=None,
                 help='output .tsv (default <root>/summary_<tag>.tsv)')
  a = ap.parse_args()
  if a.cmd == 'generate':
    for dif in a.difficulty.split(','):
      ns = argparse.Namespace(cache_dir=a.out, difficulty=dif,
                              n_train=a.n_train, n_valid=a.n_valid,
                              n_test=a.n_test, data_seed=a.seed)
      path = data_path(ns)
      sp = load_or_generate(path, dif, a.n_train, a.n_valid, a.n_test,
                            a.seed, a.workers)
      print(f'{dif}: ' + ', '.join(f'{k} {len(v[0])}' for k, v in sp.items())
            + f' -> {path}')
  else:
    summarize(a.root, a.tag, [tuple(p.split(':')) for p in a.pairs.split()],
              a.out)
