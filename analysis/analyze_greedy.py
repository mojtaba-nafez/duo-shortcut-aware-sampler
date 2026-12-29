"""Greedy-tail diagnostics for the GSM8K eval outputs (CPU only, reads the
JSONs written by tinygsm.gsm8k_eval).

For every <ROOT>/<name>/T<temp>_greedy<g>/gsm8k_steps<n>_T<temp>[_greedy<k>].json
it reports, per greedy step k:
  outcome shares (%): correct | wrong (program runs, wrong number) |
    no_number | runtime | timeout | syntax | no_function
  changed: tokens rewritten at step k (mean per problem); %ans: the same as a
    share of answer tokens (SmolLM tokenizer)
  fixed%: problems whose step k changed nothing (greedy is deterministic, so
    they stay fixed from then on)
  cycle2%: problems whose output at k equals k-2 but not k-1 (flip-flopping
    instead of converging)
  doc%: share of the decoded answer inside the docstring (TinyGSM programs
    restate the question there)
The table is printed and written to <ROOT>/greedy_analysis.tsv.

usage: python analysis/analyze_greedy.py outputs/gsm8k_eval [--repo <repo root>] \
           [--jobs 8]
"""
import argparse
import contextlib
import glob
import io
import json
import multiprocessing as mp
import os
import re
import sys

# Repo root (holds sandbox_gsm8k.py): the parent of analysis/.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATS = ('correct', 'wrong', 'no_number', 'runtime', 'timeout', 'syntax',
        'no_function')
DOC = re.compile(r'("""|\'\'\')(.*?)\1', re.DOTALL)


def _init(repo):
  # Imports the exact S-FLM sandbox used for scoring (also run in every
  # worker process).
  global S
  sys.path.insert(0, repo)
  import sandbox_gsm8k as S  # noqa: E402


def classify(job):
  """Same steps as sandbox_gsm8k.evaluate_samples, but returns why a program
  fails."""
  sample, answer, timeout = job
  code = S._extract_code(sample)
  buf = io.StringIO()
  try:
    compile(code, '<sample>', 'exec')
  except Exception:
    return 'syntax'
  try:
    with S._time_limit(timeout):
      ns = S._safe_exec_no_timer(code)
      fn = ns.get('simple_math_problem')
      if fn is None:
        return 'no_function'
      with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        out = fn()
  except S._Timeout:
    return 'timeout'
  except Exception:
    return 'runtime'
  try:
    pred = S._to_number(out)
    pred = S._extract_text_answer(buf.getvalue()) if pred is None else pred
  except Exception:
    pred = None
  return ('no_number' if pred is None
          else 'correct'
          if S._numbers_equal(pred, S._extract_gold_answer(answer))
          else 'wrong')


def fmt(v, p=1):
  return '' if v is None else f'{v:.{p}f}'


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('root')
  ap.add_argument('--repo', default=REPO)
  ap.add_argument('--jobs', type=int, default=8)
  ap.add_argument('--timeout', type=float, default=5.0)
  ap.add_argument('--tokenizer', default='HuggingFaceTB/SmolLM-135M',
                  help="'' to skip %%ans")
  a = ap.parse_args()
  # (name, T, steps) -> {k: records}; a k=0 file in a plain T<temp> dir is
  # only used if no greedy dir has it.
  runs = {}
  for f in sorted(glob.glob(f'{a.root}/*/T*/gsm8k_steps*.json'),
                  key=lambda p: '_greedy' not in os.path.basename(
                    os.path.dirname(p))):
    d = json.load(open(f))
    runs.setdefault(
      (os.path.relpath(f, a.root).split(os.sep)[0], d['temperature'],
       d['steps']), {}).setdefault(d.get('greedy_steps', 0), d['records'])
  jobs = sorted({(r['response'], r['response_ground_truth'])
                 for R in runs.values() for recs in R.values() for r in recs})
  _init(a.repo)
  print(f'{len(runs)} runs, {sum(len(R) for R in runs.values())} files, '
        f'{len(jobs)} distinct programs to execute', file=sys.stderr)
  with mp.Pool(a.jobs, initializer=_init, initargs=(a.repo,)) as pool:
    cat = dict(zip(jobs, pool.map(
      classify, [(s, g, a.timeout) for s, g in jobs], chunksize=64)))
  tok = None
  if a.tokenizer:
    try:
      from transformers import AutoTokenizer
      tok = AutoTokenizer.from_pretrained(a.tokenizer)
    except Exception as e:
      print(f'no tokenizer ({e.__class__.__name__}): %ans left empty',
            file=sys.stderr)
  rows, agree, total = (['name\tT\tsteps\tk\tacc\t' + '\t'.join(CATS)
                         + '\tchanged\t%ans\tfixed%\tcycle2%\tdoc%\n'], 0, 0)
  for (n, t, s), R in sorted(runs.items(),
                             key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
    # Mean answer length in tokens (k = 0).
    ntok = (sum(len(tok(r['response'], add_special_tokens=False).input_ids)
                for r in R[0]) / len(R[0])
            if tok is not None and 0 in R else None)
    for k in sorted(R):
      recs = R[k]
      N = len(recs)
      c = [cat[(r['response'], r['response_ground_truth'])] for r in recs]
      agree += sum((x == 'correct') == bool(r['correct'])
                   for x, r in zip(c, recs))
      total += N
      ch = sum(r['changed'][-1] for r in recs) / N if k else None
      resp = [[r['response'] for r in R[j]] if j in R else None
              for j in (k - 2, k - 1)]
      cyc = (sum(x == z != y for x, y, z in
                 zip(*resp, [r['response'] for r in recs])) / N
             if k >= 2 and None not in resp else None)
      doc = sum(len(m.group(0)) / len(r['response']) for r in recs
                if r['response'] and (m := DOC.search(r['response']))) / N
      rows.append(
        f"{n}\t{t}\t{s}\t{k}\t{100 * c.count('correct') / N:.2f}\t"
        + '\t'.join(f'{100 * c.count(x) / N:.1f}' for x in CATS)
        + f"\t{fmt(ch, 2)}"
        f"\t{fmt(None if ch is None or not ntok else 100 * ch / ntok, 2)}"
        f"\t{fmt(100 * sum(r['changed'][-1] == 0 for r in recs) / N if k else None)}"
        f"\t{fmt(None if cyc is None else 100 * cyc)}\t{100 * doc:.0f}\n")
  txt = ''.join(rows)
  print(txt)
  open(f'{a.root}/greedy_analysis.tsv', 'w').write(txt)
  print('check: re-executed outcome matches the stored "correct" flag for '
        f'{agree}/{total} records'
        + ('' if agree == total else ' (timeouts under load can differ)'),
        file=sys.stderr)


if __name__ == '__main__':
  main()
