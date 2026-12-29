"""Collect the NELBO-split JSONs of DUO / UDLM / SEDD into one Excel workbook.

usage: python analysis/jsons_to_xlsx.py --out validation_nelbo_tables.xlsx

Inputs: every *.json in the ROOTS folders (the validation NELBO-split reports,
e.g. written by trainer_base with +val_loss_save_path, see
scripts/idiap/eval/validation_nelbo_split.sh).
Sheets: Summary (paper-style pivots per metric, with Avg and CTR-Reg - NELBO
rows), All metrics (one row per run), Per noise bin (one row per run x bin),
Setup (evaluation setup of every file).
"""
import argparse
import glob
import json
import os
import re

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as col

ROOTS = {
  'DUO': '/idiap/temp/mnafez/research/duo/results/validation_nelbo_split',
  'UDLM': '/idiap/temp/mnafez/research/discrete-diffusion-guidance/validation_loss_result',
  'SEDD': '/idiap/temp/mnafez/research/Score-Entropy-Discrete-Diffusion/validation_loss'}
DATASETS = [('openwebtext', 'OWT'), ('lm1b', 'LM1B'), ('ag_news', 'AG News'),
            ('arxiv', 'arXiv'), ('pubmed', 'PubMed'),
            ('wikitext103', 'WT-103')]
LOSSES = ['NELBO', 'CTR-Reg']
# (key in overall, label, number format,
#  delta type: 'rel' = relative change, 'abs' = difference)
METRICS = [
  ('ppl', 'Validation PPL (upper bound) ↓', '0.00', 'rel'),
  ('nelbo_per_token', 'NELBO per token (nats) ↓', '0.0000', 'abs'),
  ('mean_nelbo_clean', 'NELBO per clean position (nats)', '0.0000', 'abs'),
  ('mean_nelbo_corrupt', 'NELBO per corrupted position (nats)', '0.0000',
   'abs'),
  ('clean_share', 'Share of NELBO from clean positions', '0.0%', 'abs'),
  ('acc_clean', 'Clean-token accuracy (retention) ↑', '0.0%', 'abs'),
  ('acc_corrupt', 'Corrupted-token accuracy (revision) ↑', '0.0%', 'abs'),
  ('penalty_clean', 'Wrong-prediction penalty, clean (nats)', '0.000', 'abs'),
  ('penalty_corrupt', 'Wrong-prediction penalty, corrupted (nats)', '0.000',
   'abs')]
CATS = ['clean_right', 'clean_wrong', 'corrupt_right', 'corrupt_wrong']

# Cell styles.
F, FB, FT = (Font(name='Arial', size=10),
             Font(name='Arial', size=10, bold=True),
             Font(name='Arial', size=12, bold=True))
FN = Font(name='Arial', size=9, italic=True, color='595959')
HEAD = PatternFill('solid', start_color='D9E1F2')
DELTA = PatternFill('solid', start_color='F2F2F2')
THIN = Side(style='thin', color='808080')
BOT, TOP = Border(bottom=THIN), Border(top=THIN)


def parse(path):
  """(dataset label or None, loss) from a report's file name."""
  n = os.path.basename(path).lower()
  ds = next((lab for key, lab in DATASETS if key in n), None)
  # Matches ctr_reg and the crt_reg typo.
  return ds, ('CTR-Reg' if re.search(r'c(tr|rt)_reg', n) else 'NELBO')


def collect(roots):
  runs = []
  for model, root in roots.items():
    for p in sorted(glob.glob(os.path.join(root, '*.json'))):
      ds, loss = parse(p)
      if ds is None:
        print(f'skip (unknown dataset): {p}')
        continue
      d = json.load(open(p))
      runs.append({'model': model, 'loss': loss, 'dataset': ds, 'file': p,
                   **d})
  print(f'{len(runs)} JSON files loaded')
  return runs


def cell(ws, r, c, v=None, font=F, fmt=None, fill=None, border=None,
         align=None):
  x = ws.cell(r, c, v)
  x.font = font
  if fmt:
    x.number_format = fmt
  if fill:
    x.fill = fill
  if border:
    x.border = border
  if align:
    x.alignment = Alignment(horizontal=align)
  return x


def header(ws, r, names, c0=1):
  for j, h in enumerate(names):
    cell(ws, r, c0 + j, h, FB, fill=HEAD, border=BOT, align='center')


def summary(ws, runs, models):
  get = {(x['model'], x['loss'], x['dataset']): x['overall'] for x in runs}
  dss = [lab for _, lab in DATASETS]
  r = 1
  cell(ws, r, 1, 'Validation NELBO decomposition: NELBO-only vs CTR-Reg', FT)
  r += 2
  for key, label, fmt, dt in METRICS:
    cell(ws, r, 1, label, FB)
    r += 1
    header(ws, r, ['Model', 'Loss'] + dss + ['Avg'])
    r += 1
    last = col(2 + len(dss))
    for m in models:
      # One row per loss, then the delta row.
      rows = {}
      for loss in LOSSES:
        cell(ws, r, 1, m)
        cell(ws, r, 2, loss)
        rows[loss] = r
        for j, ds in enumerate(dss):
          v = get.get((m, loss, ds), {}).get(key)
          cell(ws, r, 3 + j, v, fmt=fmt)
        cell(ws, r, 3 + len(dss),
             f'=IF(COUNT(C{r}:{last}{r})=0,"",AVERAGE(C{r}:{last}{r}))',
             FB, fmt)
        r += 1
      a, b = rows['NELBO'], rows['CTR-Reg']
      cell(ws, r, 1, m, fill=DELTA)
      cell(ws, r, 2, 'Δ rel.' if dt == 'rel' else 'Δ', FN, fill=DELTA)
      for j in range(len(dss) + 1):
        c = col(3 + j)
        f = (f'=IF(OR({c}{a}="",{c}{b}=""),"",{c}{b}/{c}{a}-1)'
             if dt == 'rel'
             else f'=IF(OR({c}{a}="",{c}{b}=""),"",{c}{b}-{c}{a})')
        cell(ws, r, 3 + j, f, FN,
             '+0.0%;-0.0%;0.0%' if (dt == 'rel' or '%' in fmt)
             else '+' + fmt + ';-' + fmt, DELTA, BOT)
      for j in (1, 2):
        ws.cell(r, j).border = BOT
      r += 1
    r += 1
  notes = [
    'Notes:',
    'NELBO rows: model trained with the NELBO only; CTR-Reg rows: NELBO + '
    'CTR-Reg. Validation NELBO is evaluated WITHOUT the CTR-Reg term.',
    'PPL = exp(NELBO per token); an upper bound on true perplexity. All '
    'losses in nats per token.',
    'Δ rel. = CTR-Reg / NELBO - 1; Δ = CTR-Reg - NELBO (percentage-point '
    'difference for % metrics). Avg = mean over available datasets.',
    'Penalty = mean NELBO at positions with a wrong argmax minus mean NELBO '
    'at positions with a correct argmax, within the same position type.',
    'Values are read from the JSON files listed in sheet "All metrics". '
    'Token sets differ slightly across codebases (different dataloaders).']
  for i, t in enumerate(notes):
    cell(ws, r + i, 1, t, FB if i == 0 else FN)
  ws.column_dimensions['A'].width, ws.column_dimensions['B'].width = 10, 10
  for j in range(len(dss) + 1):
    ws.column_dimensions[col(3 + j)].width = 12
  ws.freeze_panes = 'C1'


def table(ws, names, rows, fmts):
  header(ws, 1, names)
  for i, row in enumerate(rows, start=2):
    for j, v in enumerate(row, start=1):
      cell(ws, i, j, v, fmt=fmts.get(names[j - 1]))
  ws.freeze_panes = 'D2'
  ws.auto_filter.ref = f'A1:{col(len(names))}{len(rows) + 1}'
  for j, h in enumerate(names, start=1):
    ws.column_dimensions[col(j)].width = max(10, min(45, len(h) + 2))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--out', default='validation_nelbo_tables.xlsx')
  a = ap.parse_args()
  runs = collect(ROOTS)
  order = {k: i for i, k in enumerate([lab for _, lab in DATASETS])}
  runs.sort(key=lambda x: (list(ROOTS).index(x['model']), order[x['dataset']],
                           LOSSES.index(x['loss'])))
  models = [m for m in ROOTS if any(x['model'] == m for x in runs)]
  wb = Workbook()
  summary(wb.active, runs, models)
  wb.active.title = 'Summary'

  # Sheet 'All metrics': one row per run.
  keys = ['ppl', 'nelbo_per_token', 'bpd', 'mean_nelbo_clean',
          'mean_nelbo_corrupt', 'clean_share', 'acc_clean', 'acc_corrupt',
          'penalty_clean', 'penalty_corrupt', 'num_tokens']
  names = (['Model', 'Loss', 'Dataset'] + keys
           + [f'{c} mean NELBO' for c in CATS] + [f'{c} tokens' for c in CATS]
           + ['file'])
  rows = [[x['model'], x['loss'], x['dataset']]
          + [x['overall'].get(k) for k in keys]
          + [x['categories'][c]['mean_nelbo_per_token'] for c in CATS]
          + [x['categories'][c]['num_tokens'] for c in CATS] + [x['file']]
          for x in runs]
  fm = {'ppl': '0.00', 'bpd': '0.0000', 'nelbo_per_token': '0.0000',
        'mean_nelbo_clean': '0.0000', 'mean_nelbo_corrupt': '0.0000',
        'clean_share': '0.0%', 'acc_clean': '0.0%', 'acc_corrupt': '0.0%',
        'penalty_clean': '0.000', 'penalty_corrupt': '0.000',
        'num_tokens': '#,##0',
        **{f'{c} mean NELBO': '0.0000' for c in CATS},
        **{f'{c} tokens': '#,##0' for c in CATS}}
  table(wb.create_sheet('All metrics'), names, rows, fm)

  # Sheet 'Per noise bin': one row per run x bin.
  bn = (['Model', 'Loss', 'Dataset', 't bin center', 'acc_clean',
         'acc_corrupt', 'penalty_clean', 'penalty_corrupt']
        + [f'{c} mean NELBO' for c in CATS] + [f'{c} tokens' for c in CATS])
  brows = [[x['model'], x['loss'], x['dataset'], p['t_bin_centers'][i],
            p['acc_clean'][i], p['acc_corrupt'][i], p['penalty_clean'][i],
            p['penalty_corrupt'][i]]
           + [p['mean_nelbo_per_token'][c][i] for c in CATS]
           + [p['num_tokens'][c][i] for c in CATS]
           for x in runs for p in [x['per_t_bin']]
           for i in range(len(p['t_bin_centers']))]
  table(wb.create_sheet('Per noise bin'), bn, brows,
        {'t bin center': '0.00', 'acc_clean': '0.0%', 'acc_corrupt': '0.0%',
         'penalty_clean': '0.000', 'penalty_corrupt': '0.000', **fm})

  # Sheet 'Setup': evaluation setup of every file.
  sk = sorted({k for x in runs for k in x.get('setup', {})})
  table(wb.create_sheet('Setup'), ['Model', 'Loss', 'Dataset'] + sk + ['file'],
        [[x['model'], x['loss'], x['dataset']]
         + [str(x['setup'].get(k, '')) for k in sk] + [x['file']]
         for x in runs], {})

  # Excel/LibreOffice compute the Avg and Δ formulas on open.
  wb.calculation.fullCalcOnLoad = True
  wb.save(a.out)
  print(f'saved {a.out}')


if __name__ == '__main__':
  main()
