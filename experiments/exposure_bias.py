"""Exposure bias in uniform-state diffusion LMs.

DUO / distilled DUO / USDM checkpoints, loaded with algo=duo_base (or duo,
distillation) in this repo.

E1 path audit (no reference text): along the sampler's trajectory, is the
   state at time t distributed like a forward-noised copy of its own final
   output? (exact sampler => identical)
E2 restart (no reference text): continue to t=0 from the sampler's own state
   (self), from a forward-noised copy of its final output (fwd), and from the
   matched copy (match): the own state with every token it will still change
   (state != final) redrawn as uniform noise -> same positions, same count,
   same context; same steps, same random numbers; compare final quality.
   Exact sampler => (state at t, final) ~ forward process, so the tokens
   still to change ARE uniform noise and self/fwd/match have the same law.
   self-match = content effect, match-fwd = position/count effect.
   count: copy of the final output with as many noised positions as the own
   state, at random places -> match-count = position effect, count-fwd =
   count effect.
E3 error-type injection (real text, valid targets): in a training-style
   forward state, turn noise tokens into (R) fresh random tokens, (P) another
   LM's plausible mistakes, (S) the model's own likely mistakes; same
   positions, same t.
   Note: even a Bayes-optimal denoiser shows S < R here (uniform-noise
   training makes plausible tokens look clean), so compare the S-R gap
   ACROSS models/training methods, not against 0.
ORACLE positive control: E1 with the exact posterior given a real sentence
   instead of the model -> every self-vs-fwd and self-vs-match difference
   must vanish.

Note: at the ELBO optimum, DUO/UDLM's x_theta(z)_i is the posterior of x_i
given the OTHER tokens; the sampler re-adds token i's own evidence (weight
alpha_t * V * x_theta(z_i)).

Options are `+eb.<key>` overrides (defaults in `main`): judge, batch_size,
e3_t, e3_rho, topk, lr_thr, cont_batches, e1_t, e1_batches, e2, e2_arms,
save_path, dataset_path, n_seqs, run_e3, run_e1, oracle. Standard ancestral
sampling is required. Run from the repo root, e.g.:

  python -u experiments/exposure_bias.py data=openwebtext-split model=small \
    algo=duo_base eval.checkpoint_path=/path/to/last.ckpt \
    sampling.predictor=ancestral sampling.p_nucleus=1.0 \
    +shortcut_removal=False +latent_noise=False \
    +eb.dataset_path=/path/to/owt_valid.txt +eb.save_path=results.json
"""
import json
import os
import sys
from pathlib import Path

import hydra
import omegaconf
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Repo root on sys.path, so that the repo modules import from experiments/.
sys.path.insert(
  0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Same resolvers as main.py.
for _k, _f in [('cwd', os.getcwd), ('device_count', torch.cuda.device_count),
               ('eval', eval), ('div_up', lambda x, y: (x + y - 1) // y)]:
  if not omegaconf.OmegaConf.has_resolver(_k):
    omegaconf.OmegaConf.register_new_resolver(_k, _f)

NAN = float('nan')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ones(z):
  return torch.ones(z.shape[0], 1, device=z.device)


def mm(v, m):
  # Per-sequence masked mean (nan if the mask is empty).
  m = m.float()
  return (v.float() * m).sum(-1) / m.sum(-1)


def auroc(s, P, N):
  # Per-sequence AUROC: P(score of a positive > score of a negative).
  sn = torch.where(N, s, torch.full_like(s, float('inf'))).sort(-1).values
  c = torch.searchsorted(sn, s.contiguous()).float()
  p, n = P.sum(-1).float(), N.sum(-1).float()
  return torch.where((p > 0) & (n > 0),
                     (c * P).sum(-1) / (p * n).clamp(min=1),
                     torch.full_like(p, NAN))


def gumbel_argmax(lp):
  return (lp - torch.log(
    -torch.log(torch.rand_like(lp).clamp(1e-30, 1.)))).argmax(-1)


def idx(t, N, eps):
  # Index of time t on the sampling grid linspace(1, eps, N + 1).
  return int(round((1 - t) / (1 - eps) * N))


def sig(model, z, t):
  return model._sigma_from_alphat(model.noise(t * ones(z))[1])


def _entropy(p):
  return -(p * p.log()).sum()


def seq_entropy(s):
  # Entropy of the token distribution of each sequence.
  return torch.stack([
    _entropy(torch.unique(r, return_counts=True)[1].double() / r.numel())
    for r in s])


def rep4(s):
  # Fraction of repeated 4-grams of each sequence.
  return torch.tensor([
    1 - len({tuple(r[i:i + 4]) for i in range(len(r) - 3)}) / (len(r) - 3)
    for r in s.tolist()])


def add(R, key, d):
  # Appends the per-sequence values of the metrics in d to R[key].
  for k, v in d.items():
    R.setdefault(key, {}).setdefault(k, []).append(v.detach().float().cpu())


# ---------------------------------------------------------------------------
# Sampling chains
# ---------------------------------------------------------------------------
def oracle_step(z, x, a_t, a_s, V):
  """Exact sample of q(z_s | z_t, x) for uniform noise: spike at x, spike at
  z_t, uniform rest."""
  r = a_t / a_s
  c1 = a_s * (1 - r) / V + a_s * r * (x == z)
  c2 = ((1 - a_s) * r / V).expand_as(c1)
  c3 = ((1 - a_s) * (1 - r) / V).expand_as(c1)
  u = torch.rand_like(c1) * (c1 + c2 + c3)
  return torch.where(u < c1, x,
                     torch.where(u < c1 + c2, z, torch.randint_like(z, V)))


def run_chain(model, z, a, b, g, x_oracle=None):
  """Ancestral steps from g[a] down to g[b], exactly as generate_samples
  (with the exact posterior given x_oracle, if any)."""
  for i in range(a, b):
    t, dt = g[i] * ones(z), g[i] - g[i + 1]
    z = (model._ancestral_update(x=z, t=t, labels=None, dt=dt)[1]
         if x_oracle is None
         else oracle_step(z, x_oracle, model.noise(t)[1],
                          model.noise(t - dt)[1], model.vocab_size))
  return z


def finish(model, z, g, x_oracle=None, mode=None):
  """Last step = sampling.noise_removal (as in generate_samples) unless mode
  is given."""
  if x_oracle is not None:
    return x_oracle.clone()
  t0, mode = g[-1] * ones(z), mode or model.config.sampling.noise_removal
  if mode == 'greedy':
    return model.forward(
      z, model._sigma_from_alphat(model.noise(t0)[1])).argmax(-1)
  return (model._ancestral_update(x=z, t=t0, labels=None, dt=None,
                                  noise_removal_step=True)[1]
          if mode == 'ancestral' else z)


# ---------------------------------------------------------------------------
# Judge LM
# ---------------------------------------------------------------------------
def jlogp(judge, s, Vj):
  # Judge log-probabilities; [:, i-1] scores token i.
  return judge(s.clamp(max=Vj - 1)).logits.float().log_softmax(-1)


def at(jl, s, Vj):
  # Judge log p(s_i | left context of jl's sequence).
  return F.pad(
    jl[:, :-1].gather(-1, s[:, 1:, None].clamp(max=Vj - 1))[..., 0],
    (1, 0), value=NAN)


def quality(judge, f, Vj):
  return {'judge_nll': -at(jlogp(judge, f, Vj), f, Vj)[:, 1:].mean(-1),
          'entropy': seq_entropy(f),
          'rep4': rep4(f)}


# ---------------------------------------------------------------------------
# E3: error-type injection
# ---------------------------------------------------------------------------
@torch.no_grad()
def e3_stats(model, z, x, t, dt, sets, clean):
  """One denoiser call on state z; target x is valid because every corrupted
  position was created from x."""
  a_t, a_s = model.noise(t * ones(z))[1], model.noise((t - dt) * ones(z))[1]
  lp = model.forward(z, model._sigma_from_alphat(a_t))
  pred, nll, sur = (lp.argmax(-1), -lp.gather(-1, x[..., None])[..., 0],
                    -lp.gather(-1, z[..., None])[..., 0])
  ok = (pred == x).float()
  # Probability that the next ancestral step keeps the current token.
  stay = model._posterior_from_x0(lp.exp().double(), z, a_s, a_t).gather(
    -1, z[..., None])[..., 0].float()
  out = {'ret_clean': mm(ok, clean), 'nll_clean': mm(nll, clean)}
  for k, m in sets.items():
    out |= {f'fix_{k}': mm(ok, m),
            f'nll_{k}': mm(nll, m),
            f'keep_{k}': mm(pred == z, m),
            f'stay_{k}': mm(stay, m),
            f'auroc_{k}': auroc(sur, m, clean)}
  return out


@torch.no_grad()
def run_e3(model, judge, Vj, X, c, pad_id):
  R, N, g = {}, c['N'], c['g']
  dt = (g[0] - g[1]).item()
  for bi in tqdm(range(0, len(X), c['bs']), desc='E3'):
    x = X[bi:bi + c['bs']].to(model.device)
    jl = jlogp(judge, x, Vj) if judge is not None else None
    for t0 in c['e3_t']:
      b = idx(t0, N, c['eps'])
      t = g[b].item()
      torch.manual_seed(c['seed'] + bi)
      zF = model.q_xt(x, model.noise(t * ones(x))[1])
      N0, clean = zF != x, zF == x
      lpS = model.forward(zF, sig(model, zF, t)).double().scatter(
        -1, x[..., None], -float('inf'))
      if pad_id is not None and pad_id < lpS.shape[-1]:
        lpS[..., pad_id] = -float('inf')
      # S: the model's own mistakes = its prediction at that position,
      # conditioned on being wrong.
      yS = gumbel_argmax(lpS)
      del lpS
      if jl is not None:
        # P: plausible mistakes of another LM (top-k given the true left
        # context, true token removed).
        v, ix = jl[:, :-1].scatter(
          -1, x[:, 1:, None].clamp(max=Vj - 1), -float('inf')).topk(
            c['topk'], -1)
        yP = torch.cat([
          torch.randint_like(x[:, :1], Vj),
          ix.gather(-1, torch.multinomial(
            v.softmax(-1).flatten(0, 1), 1).view(*v.shape[:2], 1))[..., 0]],
          1)
        yP = torch.where(yP == x, (yP + 1) % Vj, yP)

        def wrong(y):
          return (at(jl, y, Vj) - at(jl, x, Vj)) < -c['lr_thr']

        # Judge-verified genuine errors (not synonyms).
        gen = wrong(yS) & wrong(yP)
      for rho in c['e3_rho']:
        J = N0 & (torch.rand(x.shape, device=x.device) < rho)
        sets = {'J': J} | ({'Jgen': J & gen} if jl is not None else {})
        arms = ({'R': zF, 'S': torch.where(J, yS, zF)}
                | ({'P': torch.where(J, yP, zF)} if jl is not None else {}))
        add(R, (t0, rho, 'R'),
            {'frac_noise': N0.float().mean(-1),
             'frac_J': J.float().mean(-1)}
            | ({'frac_Jgen': sets['Jgen'].float().mean(-1)}
               if jl is not None else {}))
        for a, z in arms.items():
          add(R, (t0, rho, a), e3_stats(model, z, x, t, dt, sets, clean))
        # Optional: continue every arm to t=0 with common random numbers.
        if bi // c['bs'] < c['cont_batches']:
          for a, z in arms.items():
            torch.manual_seed(c['seed'] + 7 * bi + 1)
            f = finish(model, run_chain(model, z, b, N, g), g)
            add(R, (t0, rho, a),
                {'fin_fix_J': mm(f == x, J),
                 'fin_ret_clean': mm(f == x, clean)}
                | (quality(judge, f, Vj) if judge is not None else {}))
  return R


# ---------------------------------------------------------------------------
# E1 / E2: path audit and restarts
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_e1(model, judge, Vj, c, X=None):
  """E1 path audit and E2 restarts. With X: oracle positive control on real
  sentences (no E2)."""
  R, N, g, nb = ({}, c['N'], c['g'],
                 c['e1_batches'] if X is None
                 else min(c['e1_batches'], len(X) // c['bs']))
  for bi in tqdm(range(nb),
                 desc='E1/E2' if X is None else 'E1 oracle control'):
    torch.manual_seed(c['seed'] + 10 ** 4 + bi)
    xo = (None if X is None
          else X[bi * c['bs']:(bi + 1) * c['bs']].to(model.device))
    z = model.prior_sample(c['bs'], c['L'])
    prev, states = 0, {}
    for t in sorted(c['e1_t'], reverse=True):
      b = idx(t, N, c['eps'])
      z = run_chain(model, z, prev, b, g, xo)
      states[t] = (b, z.clone())
      prev = b
    zE = run_chain(model, z, prev, N, g, xo)
    # The audit needs the chain's own endpoint (greedy argmax rewrites
    # tokens).
    z0 = finish(model, zE, g, xo, mode='ancestral')
    jl0 = jlogp(judge, z0, Vj) if judge is not None else None
    if judge is not None and xo is None:
      add(R, ('orig',), quality(judge, finish(model, zE, g), Vj))
    for t, (b, zS) in states.items():
      # Forward-noised copy of the same final output.
      a_t = model.noise(g[b] * ones(z0))[1]
      zF = model.q_xt(z0, a_t)
      # Matched copy: own state, pending tokens redrawn uniformly from the
      # other V-1 tokens.
      zM = torch.where(
        zS != z0,
        (z0 + torch.randint_like(z0, 1, model.vocab_size)) % model.vocab_size,
        z0)
      # Count-matched copy: as many redrawn tokens as pending ones in zS, at
      # random places.
      C = (torch.rand(z0.shape, device=z0.device).argsort(-1).argsort(-1)
           < (zS != z0).sum(-1, keepdim=True))
      zC = torch.where(
        C,
        (z0 + torch.randint_like(z0, 1, model.vocab_size)) % model.vocab_size,
        z0)
      for a, z in [(a, {'self': zS, 'fwd': zF, 'match': zM, 'count': zC}[a])
                   for a in c['e2_arms']]:
        M = z != z0
        sur = -model.forward(z, model._sigma_from_alphat(a_t)).gather(
          -1, z[..., None])[..., 0]
        d = {'mis_rate': M.float().mean(-1),
             'nominal': (1 - a_t[:, 0]) * (1 - 1 / model.vocab_size),
             'model_sur_M': mm(sur, M),
             'auroc_M': auroc(sur, M, ~M),
             'cluster': mm(M[:, 1:], M[:, :-1]) / M.float().mean(-1)}
        if jl0 is not None:
          js = -at(jl0, z, Vj)
          top = F.pad((jl0[:, :-1].topk(10, -1).indices
                       == z[:, 1:, None].clamp(max=Vj - 1)).any(-1).float(),
                      (1, 0))
          d |= {'judge_sur_M': mm(js.nan_to_num(0), M & ~js.isnan()),
                'judge_top10_M': mm(top, M)}
        add(R, (t, a), d)
        if c['e2'] and xo is None and judge is not None:
          torch.manual_seed(c['seed'] + 2 * 10 ** 4 + bi)
          f = finish(model, run_chain(model, z, b, N, g), g)
          # surv: pending tokens still there at the end.
          add(R, (t, a, 'restart'),
              quality(judge, f, Vj)
              | {'changed_vs_z0': (f != z0).float().mean(-1),
                 'surv': mm(f == z, M)})
  return R


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def summarize(R, pairs):
  """[mean, 95% CI half-width] of every metric of every key in R, plus the
  paired differences for `pairs` of keys."""
  def S(v):
    if (~v.isnan()).sum() > 1:
      return [v.nanmean().item(),
              1.96 * v[~v.isnan()].std().item()
              / (~v.isnan()).sum().item() ** .5]
    return [NAN, NAN]

  out = {' '.join(map(str, k)): {m: S(torch.cat(vs)) for m, vs in d.items()}
         for k, d in R.items()}
  for k1, k2 in pairs:
    if k1 in R and k2 in R:
      out[' '.join(map(str, k1)) + '  MINUS  ' + ' '.join(map(str, k2))] = {
        m: S(torch.cat(R[k1][m]) - torch.cat(R[k2][m]))
        for m in R[k1] if m in R[k2] and m != 'nominal'}
  return out


KEYS = ['fix_J', 'auroc_J', 'stay_J', 'keep_J', 'ret_clean', 'fix_Jgen',
        'auroc_Jgen', 'stay_Jgen', 'fin_fix_J', 'fin_ret_clean', 'judge_nll',
        'entropy', 'rep4', 'mis_rate', 'nominal', 'judge_top10_M',
        'model_sur_M', 'auroc_M', 'cluster', 'changed_vs_z0', 'surv',
        'frac_J', 'frac_Jgen']


def show(name, S):
  print(f'\n===== {name} =====')
  for k, d in S.items():
    print(f'{k:34s} ' + '  '.join(f'{m}={v[0]:.4f}±{v[1]:.4f}'
                                  for m, v in d.items() if m in KEYS))


def load_chunks(path, tok, L, n, seed):
  """Random documents from the held-out file, joined with EOS like the
  training data, cut into L-token chunks."""
  docs = [d for d in Path(path).read_text(encoding='utf-8').split(
    '<|endoftext|>') if d.strip()]
  perm = torch.randperm(len(docs),
                        generator=torch.Generator().manual_seed(seed))
  ids = []
  for i in range(0, len(docs), 1000):
    for d in tok([docs[j] for j in perm[i:i + 1000]],
                 add_special_tokens=False)['input_ids']:
      ids += d + [tok.eos_token_id]
    if len(ids) >= n * L:
      break
  n = min(n, len(ids) // L)
  return torch.tensor(ids[:n * L]).view(n, L)


@hydra.main(version_base=None, config_path='../configs', config_name='config')
def main(config):
  import algo
  import dataloader
  import transformers

  def e(k, d):
    # Option +eb.<k> (default d).
    return omegaconf.OmegaConf.select(config, f'eb.{k}', default=d)

  torch.manual_seed(config.seed)
  tok = dataloader.get_tokenizer(config)
  cls = {'duo_base': algo.DUO_BASE, 'duo': algo.DUO,
         'distillation': algo.Distillation}[config.algo.name]
  model = cls.load_from_checkpoint(
    config.eval.checkpoint_path, tokenizer=tok,
    config=config).to('cuda').eval()
  if not config.eval.disable_ema:
    model._eval_mode()  # EMA weights, as main.py sampling does
  assert (config.sampling.predictor == 'ancestral'
          and config.sampling.p_nucleus == 1.0), (
    'use standard ancestral sampling: sampling.predictor=ancestral '
    'sampling.p_nucleus=1.0')
  N, eps = config.sampling.steps, 1e-5
  jn = e('judge', 'gpt2-large')
  judge = (None if jn == 'none'
           else transformers.AutoModelForCausalLM.from_pretrained(
             jn, torch_dtype=torch.bfloat16).cuda().eval())
  Vj = judge.config.vocab_size if judge is not None else 0
  if judge is not None:
    assert tok.vocab_size == Vj, (
      'judge must share the tokenizer (GPT-2 for OWT); use +eb.judge=none '
      'otherwise')
  c = dict(N=N, eps=eps, g=torch.linspace(1, eps, N + 1),
           L=config.model.length, bs=e('batch_size', 8), seed=config.seed,
           e3_t=list(e('e3_t', [0.1, 0.25, 0.5, 0.75])),
           e3_rho=list(e('e3_rho', [0.25, 1.0])),
           topk=e('topk', 50), lr_thr=e('lr_thr', 2.3),
           cont_batches=e('cont_batches', 0),
           e1_t=list(e('e1_t', [0.25, 0.5, 0.75])),
           e1_batches=e('e1_batches', 16), e2=e('e2', True),
           e2_arms=list(e('e2_arms', ['self', 'fwd', 'match', 'count'])))
  out = {'config': {k: v for k, v in c.items() if k != 'g'}
         | {'checkpoint': config.eval.checkpoint_path, 'judge': jn,
            'noise_removal': config.sampling.noise_removal}}
  sp = e('save_path', 'exposure_bias_results.json')

  def save():
    # Called after every experiment.
    json.dump(out, open(sp, 'w'), indent=1)
    print('saved', sp)

  X = (load_chunks(e('dataset_path', None), tok, c['L'], e('n_seqs', 512),
                   config.seed)
       if e('dataset_path', None) else None)

  def P(pr, ts, *s):
    # Key pairs ((t, a, *s), (t, b, *s)) for every t in ts, (a, b) in pr.
    return [((t, a, *s), (t, b, *s)) for t in ts for a, b in pr]

  if X is not None and e('run_e3', True):
    R = run_e3(model, judge, Vj, X, c, tok.pad_token_id)
    out['E3'] = summarize(
      R, [((t, r, a), (t, r, b)) for t in c['e3_t'] for r in c['e3_rho']
          for a, b in [('S', 'R'), ('P', 'R'), ('S', 'P')]])
    show('E3 error-type injection', out['E3'])
    save()
  if e('run_e1', True):
    R = run_e1(model, judge, Vj, c)
    out['E1E2'] = summarize(
      R, P([('self', 'fwd'), ('self', 'match')], c['e1_t'])
      + P([('self', 'fwd'), ('self', 'match'), ('match', 'fwd'),
           ('match', 'count'), ('count', 'fwd')], c['e1_t'], 'restart'))
    show('E1 path audit / E2 restart', out['E1E2'])
    save()
  if X is not None and e('oracle', True):
    R = run_e1(model, judge, Vj, c, X)
    out['E1_oracle'] = summarize(
      R, P([('self', 'fwd'), ('self', 'match')], c['e1_t']))
    show('E1 oracle control (differences must be ~0)', out['E1_oracle'])
    save()


if __name__ == '__main__':
  main()
