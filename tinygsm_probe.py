"""Random-token corruption probe for TinyGSM: the paper's Figure 1 protocol, restricted to the answer and broken down by
the role each answer token plays in the program. One checkpoint per call; every checkpoint sees the same programs, the
same corrupted positions and the same replacement tokens, so runs pair up. --compare puts two runs side by side.
  python tinygsm_probe.py data=tiny-gsm model=small model.length=512 algo=duo_base +shortcut_removal=False +latent_noise=False \
      eval.checkpoint_path=/path/last.ckpt +probe.name=lam0 +probe.out=/abs/dir hydra.run.dir=/abs/dir/hydra/lam0
      optional: +probe.n=8192 '+probe.ps=[0.1,0.2,0.3,0.4]' +probe.region=answer_pad +probe.time=matched +probe.ema=true
  python tinygsm_probe.py --compare /abs/dir lam0 lam0.02
region: which positions get corrupted; the question never does. answer_pad = answer, EOS and padding, the region the model
  is noised on in training (the Figure 1 analogue); answer = answer tokens only; reasoning = only operators, right-hand-side
  names and numbers absent from the question. Metrics always count answer tokens only (never question, EOS or padding).
time: 'matched' feeds the true corruption level of the training noise region (= p for answer_pad), a float fixes it
  (e.g. 0.002, which is what the OpenWebText probe script random_perturbation_experiment.py feeds for every p).
"""
import io, json, keyword, os, re, sys, tokenize
import numpy as np
import torch

CATS = ('docstring', 'comment', 'template', 'name_lhs', 'name_rhs', 'number_copied', 'number_new', 'operator')
GROUPS = {'copy+boilerplate': ('docstring', 'template', 'name_lhs', 'number_copied'), 'reasoning': ('operator', 'name_rhs', 'number_new')}
ARITH = {'+', '-', '*', '/', '//', '%', '**'}
BUILTIN = {'simple_math_problem', 'int', 'float', 'str', 'bool', 'round', 'math', 'abs', 'min', 'max', 'sum', 'len', 'range', 'print'}
F = ('n_clean', 'clean_right', 'n_corr', 'corr_right', 'corr_copy', 'p_clean', 'nll_clean')  # per-sequence sums per category


def label_tokens(pieces, prompt):
  """Category (index into CATS) of every answer token, from Python's own tokenizer on the decoded program; -1 if it does not parse.
  number_copied: the literal appears in the question; name_rhs: a variable read on the right of '='; template: keywords,
  the def/return lines, builtins, punctuation and whitespace."""
  text = ''.join(pieces); starts = np.cumsum([0] + [len(p) for p in pieces])[:-1]; spans, rhs, prev = [], False, None
  ls = np.cumsum([0] + [len(l) + 1 for l in text.split('\n')]); off = lambda rc: int(ls[rc[0] - 1]) + rc[1]; q = prompt.replace(',', '')
  num = lambda s: re.search(r'(?<![\d.])' + re.escape(s.replace('_', '')) + r'(?![\d])', q) is not None
  try:
    for tk in tokenize.generate_tokens(io.StringIO(text).readline):
      s, ty = tk.string, tk.type
      if ty in (tokenize.NEWLINE, tokenize.NL): rhs = False; continue
      if ty == tokenize.STRING: c = 'docstring'
      elif ty == tokenize.COMMENT: c = 'comment'
      elif ty == tokenize.NUMBER: c = 'number_copied' if num(s) else 'number_new'
      elif ty == tokenize.OP: c = 'operator' if s in ARITH else 'template'; rhs = rhs or s == '=' or (s.endswith('=') and s not in ('==', '<=', '>=', '!='))
      elif ty == tokenize.NAME: c = 'template' if keyword.iskeyword(s) or s in BUILTIN or prev == 'return' else 'name_rhs' if rhs else 'name_lhs'
      else: continue
      spans.append((off(tk.start), off(tk.end), CATS.index(c))); prev = s
  except (tokenize.TokenError, SyntaxError): return [-1] * len(pieces)
  lab, j = [], 0
  for st, p in zip(starts, pieces):  # a token takes the category of the Python token holding its first non-space character
    c0 = st + len(p) - len(p.lstrip())
    while j < len(spans) and spans[j][1] <= c0: j += 1
    lab.append(spans[j][2] if p.strip() and j < len(spans) and spans[j][0] <= c0 else CATS.index('template'))
  return lab


def _per_cat(q, m, ct, C):  # (B, C+1): sums of q over positions in m per category, last column = all answer tokens
  B = q.shape[0]; q = q.double() * m; s = torch.zeros(B, C + 1, dtype=torch.float64, device=q.device); k = m & (ct >= 0)
  s.view(-1).index_add_(0, (torch.arange(B, device=q.device)[:, None] * (C + 1) + ct.clamp(min=0))[k], q[k]); s[:, C] = q.sum(-1); return s


@torch.no_grad()
def run_probe(model, ids, mask, cat, ps, region='answer_pad', time='matched', batch_size=64, seed=1):
  """ids, mask (loss mask = answer, EOS and padding), cat (-2 outside the answer, -1 unparsed, else CATS index): (N, L) tensors.
  Returns per-sequence sums (len(ps), N, len(CATS)+1, len(F)). Corruption depends only on (seed, p, batch), not on the model."""
  N, L = ids.shape; C, V, dev = len(CATS), model.vocab_size, model.device; out = torch.zeros(len(ps), N, C + 1, len(F), dtype=torch.float64)
  reason = torch.tensor([CATS.index(c) for c in GROUPS['reasoning']], device=dev)
  for pi, p in enumerate(ps):
    for b0 in range(0, N, batch_size):
      x0, ct, m = ids[b0:b0 + batch_size].to(dev), cat[b0:b0 + batch_size].to(dev), mask[b0:b0 + batch_size].to(dev).bool(); B, ans = x0.shape[0], ct >= -1
      g = torch.Generator().manual_seed(seed * 1_000_003 + pi * 7919 + b0); u, rnd = torch.rand(B, L, generator=g).to(dev), torch.randint(0, V, (B, L), generator=g).to(dev)
      reg = {'answer_pad': m, 'answer': ans, 'reasoning': ans & torch.isin(ct, reason)}[region]
      z = torch.where((u < p) & reg, rnd, x0); corr, clean = ans & (z != x0), ans & (z == x0)
      t = p * reg.sum(-1) / m.sum(-1).clamp(min=1) if time == 'matched' else torch.full((B,), float(time), device=dev)  # fraction of the noise region corrupted
      logp = model.forward(z, model._sigma_from_alphat(model.noise(t.float()[:, None])[1])); pred = logp.argmax(-1); lp = logp.gather(-1, x0[..., None]).squeeze(-1).double()
      for fi, (qv, mm) in enumerate(((clean, clean), (pred == x0, clean), (corr, corr), (pred == x0, corr), (pred == z, corr), (lp.exp(), clean), (-lp, clean))):
        out[pi, b0:b0 + B, :, fi] = _per_cat(qv.double() if qv.dtype == torch.bool else qv, mm, ct, C).cpu()
  return out


def _extend(c):  # append the groups as extra categories: (P, N, C+1, F) -> (P, N, C+1+G, F)
  return np.concatenate([c] + [c[:, :, [CATS.index(x) for x in g]].sum(2, keepdims=True) for g in GROUPS.values()], axis=2)


def summarize(counts, ps):
  """Per category: share of answer tokens and the four rates, per p and averaged over p (as in the paper)."""
  import warnings; warnings.simplefilter('ignore', RuntimeWarning)  # categories never corrupted give nan
  c = _extend(counts).sum(1); names = list(CATS) + ['all_answer'] + list(GROUPS); r = lambda a, b: np.where(c[..., F.index(b)] > 0, c[..., F.index(a)] / np.maximum(c[..., F.index(b)], 1), np.nan)
  rates = {'clean_acc': r('clean_right', 'n_clean'), 'corrupt_acc': r('corr_right', 'n_corr'), 'copy_rate': r('corr_copy', 'n_corr'), 'p_clean': r('p_clean', 'n_clean'), 'nll_clean': r('nll_clean', 'n_clean')}
  share = (c[..., 0] + c[..., 2]) / np.maximum(c[:, len(CATS):len(CATS) + 1, 0] + c[:, len(CATS):len(CATS) + 1, 2], 1)
  return {n: {'share': float(share[:, i].mean()), **{k: {'mean': float(np.nanmean(v[:, i])), **{str(p): float(v[j, i]) for j, p in enumerate(ps)}} for k, v in rates.items()}} for i, n in enumerate(names)}


def compare(d, a, b, R=1000, seed=0):
  """Paired comparison of run b against run a (same programs and corruption): rates averaged over p, b - a with 95% bootstrap CIs over programs."""
  import warnings; warnings.simplefilter('ignore', RuntimeWarning)  # empty categories give nan, shown as nan
  A, B = np.load(f'{d}/{a}.npz'), np.load(f'{d}/{b}.npz')
  for k in ('ps', 'n_clean_check'): assert np.array_equal(A[k], B[k]), f'{a} and {b} were not run on the same programs/corruption ({k} differs)'
  assert str(A['region']) == str(B['region']) and str(A['time']) == str(B['time']), 'runs use different region/time settings'
  ca, cb = _extend(A['counts']), _extend(B['counts']); P, N, K, _ = ca.shape; names = list(CATS) + ['all_answer'] + list(GROUPS)
  w = np.random.default_rng(seed).poisson(1.0, (R, N)).astype(np.float64)
  boot = lambda c: np.concatenate([c.sum(1)[None], (w @ c.transpose(1, 0, 2, 3).reshape(N, -1)).reshape(R, P, K, len(F))])  # row 0 = full sample
  sa, sb = boot(ca), boot(cb)
  rate = lambda s, x, y: np.nanmean(np.where(s[..., F.index(y)] > 0, s[..., F.index(x)] / np.maximum(s[..., F.index(y)], 1), np.nan), axis=1)  # mean over p
  share = (sa[0, :, :, 0] + sa[0, :, :, 2]).mean(0) / max((sa[0, :, len(CATS), 0] + sa[0, :, len(CATS), 2]).mean(), 1)
  ci = lambda v: f'{v[0]:+.2f} [{np.nanpercentile(v[1:], 2.5):+.2f}, {np.nanpercentile(v[1:], 97.5):+.2f}]'
  hdr = f'{"category":18s}{"share":>7s}{"corrupt_acc " + a:>22s}{"clean_acc " + a:>20s}{"clean_acc " + b:>20s}   {"clean_acc diff [95% CI]":28s}{"p(correct|clean) " + a + " -> " + b:>34s}{"copy_rate " + a + " -> " + b:>30s}'
  rows = [f'region={A["region"]} time={A["time"]} ps={A["ps"].tolist()} programs={N}; rates in %, averaged over p; diff = {b} - {a}', hdr]
  for i, n in enumerate(names):
    acc_a, acc_b = 100 * rate(sa, 'clean_right', 'n_clean')[:, i], 100 * rate(sb, 'clean_right', 'n_clean')[:, i]
    if np.isnan(acc_a[0]): continue
    pa, pb, ka, kb = (100 * rate(s, x, y)[0, i] for s, x, y in ((sa, 'p_clean', 'n_clean'), (sb, 'p_clean', 'n_clean'), (sa, 'corr_copy', 'n_corr'), (sb, 'corr_copy', 'n_corr')))
    rows.append(f'{n:18s}{100 * share[i]:6.1f}%{100 * rate(sa, "corr_right", "n_corr")[0, i]:22.2f}{acc_a[0]:20.2f}{acc_b[0]:20.2f}   {ci(acc_b - acc_a):28s}' + f'{pa:.1f} -> {pb:.1f}'.rjust(34) + f'{ka:.1f} -> {kb:.1f}'.rjust(30))
  txt = '\n'.join(rows) + '\n'; print(txt); open(f'{d}/compare_{a}_vs_{b}.txt', 'w').write(txt)


def _main(config):
  import algo, dataloader, tinygsm  # repo modules (this file lives in the repo root)
  pc = config.probe; ps, region, time, n = [float(p) for p in pc.get('ps', [0.1, 0.2, 0.3, 0.4])], pc.get('region', 'answer_pad'), str(pc.get('time', 'matched')), int(pc.get('n', 8192))
  assert region in ('answer_pad', 'answer', 'reasoning'), region; os.makedirs(pc.out, exist_ok=True); tok = dataloader.get_tokenizer(config)
  model = {'duo_base': algo.DUO_BASE, 'duo': algo.DUO}[config.algo.name].load_from_checkpoint(config.eval.checkpoint_path, tokenizer=tok, config=config).to('cuda')
  model._eval_mode() if pc.get('ema', True) else model.eval()  # EMA = the weights the GSM8K eval samples with
  v = tinygsm.get_tiny_gsm(config, tok)['validation']; n = min(n, len(v)); bt = v[:n]; ids, mask = bt['input_ids'], bt['attention_mask']
  vocab, eos, cat = tok.batch_decode([[i] for i in range(model.vocab_size)]), tok.eos_token_id, torch.full_like(ids, -2)
  for i in range(n):  # answer = from the first loss-mask position up to (not including) the first EOS
    p0 = int(mask[i].nonzero()[0]); e = (ids[i, p0:] == eos).nonzero()
    if len(e) and int(e[0]) > 0: cat[i, p0:p0 + int(e[0])] = torch.tensor(label_tokens([vocab[t] for t in ids[i, p0:p0 + int(e[0])].tolist()], tok.decode(ids[i, :p0].tolist(), skip_special_tokens=True)))
  i0 = int((cat >= -1).any(-1).nonzero()[0]); j0 = (cat[i0] >= -1).nonzero().squeeze(-1)
  print('labelled example:', ' '.join(f'{vocab[t]!r}:{CATS[c][:6] if c >= 0 else "?"}' for t, c in zip(ids[i0, j0].tolist(), cat[i0, j0].tolist()) if c != 0), '(docstring tokens omitted)')
  counts = run_probe(model, ids, mask, cat, ps, region, time, int(pc.get('batch_size', 64)), int(config.seed)).numpy()
  np.savez_compressed(f'{pc.out}/{pc.name}.npz', counts=counts, ps=np.array(ps), region=region, time=time, ckpt=config.eval.checkpoint_path, n_clean_check=counts[..., F.index('n_clean')].sum((1, 2)))
  s = summarize(counts, ps); json.dump({'checkpoint': config.eval.checkpoint_path, 'region': region, 'time': time, 'ps': ps, 'programs': n, 'unparsed_programs': int(((cat == -1).any(-1)).sum()), 'categories': s}, open(f'{pc.out}/{pc.name}.json', 'w'), indent=2)
  for k, x in s.items(): print(f'{k:18s} share {100 * x["share"]:5.1f}%  clean {100 * x["clean_acc"]["mean"]:6.2f}  corrupt {100 * x["corrupt_acc"]["mean"]:6.2f}  copy {100 * x["copy_rate"]["mean"]:5.1f}  p(correct|clean) {100 * x["p_clean"]["mean"]:5.1f}')


if __name__ == '__main__':
  if len(sys.argv) > 1 and sys.argv[1] == '--compare': compare(*sys.argv[2:5])
  else:
    import hydra, omegaconf
    for k, f in (('cwd', os.getcwd), ('device_count', torch.cuda.device_count), ('eval', eval), ('div_up', lambda x, y: (x + y - 1) // y)): omegaconf.OmegaConf.register_new_resolver(k, f, replace=True)
    hydra.main(version_base=None, config_path='configs', config_name='config')(_main)()