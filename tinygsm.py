"""TinyGSM training data and GSM8K conditional-generation eval for DUO.

Ported from S-FLM (github.com/jdeschena/s-flm, Apache-2.0), whose TinyGSM
preparation follows PUMA:

* train: ``[BOS] question SEP code [EOS] [PAD]...``, with
  ``attention_mask`` = loss mask (0 on the prompt, 1 on answer + pad). The
  prompt is never noised (``data.keep_prompt_clean``, applied in
  ``trainer_base.Diffusion.nll``).
* eval (``mode=gsm8k_eval``): the GSM8K test prompt ``[BOS] question SEP`` is
  clamped during sampling; the generated Python function is executed and its
  return value compared with the gold answer (``sandbox_gsm8k.py``, verbatim
  from S-FLM).

Unlike S-FLM, the cache holds unpadded int32 tokens (~6 GB instead of ~97 GB
padded int64) and the padding / loss mask is applied on the fly; the
resulting batches and the train/validation split are identical to S-FLM's.
"""
import functools
import hashlib
import json
import math
import os
import time

import datasets
import numpy as np
import torch
from tqdm import trange

import sandbox_gsm8k
import utils

LOGGER = utils.get_logger(__name__)


class VocabSizeTokenizerWrapper:
  """Same as S-FLM's `dataloader.VocabSizeTokenizerWrapper`.

  S-FLM checkpoints pickle `dataloader.VocabSizeTokenizerWrapper` in their
  hparams; dataloader.py re-exports this class so that torch.load can open
  them (e.g. jdeschena/s-flm tinygsm/duo.ckpt).
  """

  def __init__(self, tokenizer):
    object.__setattr__(self, '_tokenizer', tokenizer)

  def _wrapped(self):
    return object.__getattribute__(self, '_tokenizer')

  @property
  def vocab_size(self):
    return len(self._wrapped())

  def __len__(self):
    return len(self._wrapped())

  def __call__(self, *args, **kwargs):
    return self._wrapped()(*args, **kwargs)

  def __getattr__(self, name):
    if name == '_tokenizer':
      raise AttributeError(name)
    return getattr(self._wrapped(), name)

  def __setattr__(self, name, value):
    if name == '_tokenizer':
      object.__setattr__(self, name, value)
    else:
      setattr(self._wrapped(), name, value)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _cache_path(config):
  # Unpadded tokens: only the tokenizer, the separator and the length filter
  # matter.
  d = config.data
  tag = hashlib.md5(
    f'{d.tokenizer_name_or_path}|{d.separator}'.encode()).hexdigest()[:8]
  return f"{d.cache_dir}/tiny_gsm_tok_{f'max{config.model.length}' if d.filter_too_long else 'all'}_{d.tokenizer_name_or_path.replace('/', '__')}_{tag}"


def _pad(batch, L, EOS, PAD, train_on_prompt, train_on_pad):
  """On-the-fly version of S-FLM's pad_and_mask.

  [BOS] q SEP a [EOS] -> length L (too long sequences are cut and end with
  EOS); attention_mask = loss mask.
  """
  ids = torch.full((len(batch['input_ids']), L), PAD, dtype=torch.long)
  m = torch.zeros_like(ids)
  for i, (x, p) in enumerate(zip(batch['input_ids'], batch['prompt_len'])):
    n = len(x)
    x = x[:L - 1] + [EOS] if n >= L else x
    ids[i, :len(x)] = torch.tensor(x)
    m[i, (0 if train_on_prompt else min(p, L)):(L if train_on_pad else min(n, L))] = 1
  return {'input_ids': ids, 'attention_mask': m}


def get_tiny_gsm(config, tokenizer):
  """Returns {'train', 'validation'} datasets of input_ids / attention_mask.

  attention_mask is the loss mask. The dataset is tokenized once (by rank 0)
  and cached under `_cache_path(config)`.
  """
  d, L, nproc, path = (config.data, config.model.length,
                       config.loader.num_workers, _cache_path(config))
  assert not d.wrap, 'TinyGSM is per-example padded here: set data.wrap=False'
  BOS, EOS, PAD = (tokenizer.bos_token_id, tokenizer.eos_token_id,
                   tokenizer.pad_token_id)
  # Multi-GPU: only rank 0 builds the cache, the other ranks wait for it.
  rank = int(os.environ.get('RANK', os.environ.get('SLURM_PROCID', 0)))
  while rank > 0 and not utils.fsspec_exists(f'{path}/state.json'):
    LOGGER.info(f'rank {rank}: waiting for rank 0 to cache TinyGSM')
    time.sleep(30)
  # state.json is written last by save_to_disk.
  if not utils.fsspec_exists(f'{path}/state.json'):
    LOGGER.info(f'Preparing TinyGSM -> {path}')
    sep = tokenizer(d.separator, add_special_tokens=False).input_ids

    def tok(b):
      # Batched: tokenize, build [BOS] q SEP a [EOS], drop problems longer
      # than L (with data.filter_too_long).
      q, a = (tokenizer([s.strip() for s in b[k]],
                        add_special_tokens=False).input_ids
              for k in ('question', 'code'))
      rows = [r for r in (([BOS] + qi + sep + ai + [EOS],
                           1 + len(qi) + len(sep))
                          for qi, ai in zip(q, a))
              if len(r[0]) <= L or not d.filter_too_long]
      return {'input_ids': [r[0] for r in rows],
              'prompt_len': [r[1] for r in rows]}

    raw = datasets.load_dataset('TinyGSM/TinyGSM', split='train',
                                cache_dir=d.cache_dir)
    feats = datasets.Features({
      'input_ids': datasets.Sequence(datasets.Value('int32')),
      'prompt_len': datasets.Value('int32')})
    ds = raw.map(tok, batched=True, num_proc=nproc,
                 remove_columns=raw.column_names, features=feats,
                 desc='Tokenizing TinyGSM')
    LOGGER.info(f'TinyGSM: {len(raw)} -> {len(ds)} examples')
    ds.save_to_disk(path)
    LOGGER.info(f'TinyGSM cached; removed {raw.cleanup_cache_files()} '
                f'intermediate cache files')
  ds = datasets.load_from_disk(path)
  n = len(ds)
  n_val = math.ceil(d.val_ratio * n)
  # Same split as train_test_split(test_size=val_ratio, seed=val_seed).
  perm = np.random.default_rng(d.val_seed).permutation(n)
  out = {'train': ds.select(perm[n_val:], keep_in_memory=True),
         'validation': ds.select(perm[:n_val], keep_in_memory=True)}
  for v in out.values():
    v.set_transform(functools.partial(
      _pad, L=L, EOS=EOS, PAD=PAD,
      train_on_prompt=bool(d.train_on_prompt),
      train_on_pad=bool(d.train_on_pad)))
  return out


def get_dataloaders(config, tokenizer, skip_train=False, skip_valid=False,
                    valid_seed=None):
  ds = get_tiny_gsm(config, tokenizer)
  g = None if valid_seed is None else torch.Generator().manual_seed(valid_seed)

  def mk(split, bs, nw, **kw):
    return torch.utils.data.DataLoader(
      ds[split], batch_size=bs, num_workers=nw,
      pin_memory=config.loader.pin_memory, **kw)

  train = None if skip_train else mk(
    'train', config.loader.batch_size, config.loader.num_workers,
    shuffle=True, persistent_workers=True)
  # Validation without forked workers: a worker forked after CUDA init can
  # abort on an inherited CUDA tensor (killed a 4-GPU run).
  valid = None if skip_valid else mk(
    'validation', config.loader.eval_batch_size,
    config.loader.get('eval_num_workers', 0),
    shuffle=g is not None, generator=g)
  for dl in (train, valid):
    if dl is not None:
      # main._train builds the model with valid_ds.tokenizer.
      dl.tokenizer = tokenizer
  return train, valid


# ---------------------------------------------------------------------------
# Conditional sampling (uniform-state diffusion / DUO)
# ---------------------------------------------------------------------------
def _categorical(p):
  # Gumbel-max through exponential races, same as
  # trainer_base.sample_categorical.
  return (p / (1e-10 - (torch.rand_like(p) + 1e-10).log())).argmax(-1)


def _categorical_cdf(p):
  # Exact draw by inverse CDF: one uniform per position instead of V float64
  # random numbers and logs.
  c = p.cumsum(-1)
  return torch.searchsorted(
    c, torch.rand_like(c[..., -1:]) * c[..., -1:],
    right=True).squeeze(-1).clamp_(max=p.shape[-1] - 1)


def _sample_uniform_posterior(p0, xt, a_s, a_t, V, last):
  """x_s ~ q(x_s | x_t, x0 ~ p0) for uniform diffusion (S-FLM samplers.py).

  The (B, L, V) posterior is never materialised: it is a 3-way mixture of a
  uniform token, keeping x_t, and a fresh draw from p0. last=True is the
  alpha_s = 1 step.
  """
  p_xt = p0.gather(-1, xt[..., None]).squeeze(-1)
  a_t, a_s = a_t.to(p0.dtype), a_s.to(p0.dtype)
  den = a_t * V * p_xt + 1 - a_t
  x0, u = _categorical(p0), torch.rand_like(p_xt)
  if last:
    return torch.where(u < (a_t * V * p_xt / den).clamp(0, 1), xt, x0)
  a_ts = a_t / a_s
  w_uni = ((1 - a_ts) * (1 - a_s) / den).clamp(0, 1)
  w_keep = ((a_t * V * p_xt + a_ts - a_t) / den).clamp(0, 1)
  return torch.where(
    u < w_uni, torch.randint_like(xt, V),
    torch.where(u < (w_uni + w_keep).clamp(max=1), xt, x0))


@torch.no_grad()
def generate_with_prefix(model, prefix, prefix_len, num_steps,
                         temperature=1.0, eps=1e-5):
  """S-FLM's AncestralSampler for DUO.

  num_steps model calls on a linear time grid, the last one being the
  noise-removal step; prompt tokens are written back after every step.
  prefix: (B, P) right-padded ids, prefix_len: (B,).
  """
  B, P, V = prefix.shape[0], prefix.shape[1], model.vocab_size
  keep = torch.arange(P, device=prefix.device)[None] < prefix_len[:, None]
  x = model.prior_sample(B, model.num_tokens)
  x[:, :P] = torch.where(keep, prefix, x[:, :P])
  start = int(prefix_len.min())
  ts, ones = (torch.linspace(1, eps, num_steps + 1, device=x.device),
              torch.ones(B, 1, device=x.device))
  for i in range(num_steps):
    last = i == num_steps - 1
    a_t = model.noise(ts[i] * ones)[1]
    a_s = torch.ones_like(a_t) if last else model.noise(ts[i + 1] * ones)[1]
    # DUO_BASE returns log_softmax(logits).
    logp = model.forward(x, model._sigma_from_alphat(a_t))[:, start:]
    if temperature == 0:
      # T -> 0 limit: one-hot at the argmax (logp / 0 would give NaN).
      logp = torch.full_like(logp, -float('inf')).scatter_(
        -1, logp.argmax(-1, keepdim=True), 0.)
    elif temperature != 1.0:
      logp = (logp / temperature).log_softmax(-1)  # == log_softmax(logits / T)
    if model.config.sampling.use_float64:
      logp = logp.double()
    x[:, start:] = _sample_uniform_posterior(
      logp.exp(), x[:, start:], a_s, a_t, V, last)
    x[:, :P] = torch.where(keep, prefix, x[:, :P])
  return x


@torch.no_grad()
def generate_confidence(model, prefix, prefix_len, num_steps,
                        temperature=0.0, revise=True, eps=1e-5):
  """Confidence-based decoding for uniform-state diffusion.

  LLaDA's low-confidence remasking, with fresh uniform tokens in place of
  [MASK]. Each step predicts every generated position and keeps the most
  confident predictions, so that a fraction alpha(t_{i+1}) of the generated
  region is decided (all of it after the last step); the rest is re-noised.

  temperature=0: argmax, else a sample at that temperature (confidence = the
  untempered log-prob of the chosen token, as in LLaDA). revise=False
  freezes decided tokens, so the sampler enforces retention (as in masked
  diffusion); revise=True re-predicts them every step, so whether a correct
  token survives is up to the model, which is what CTR-Reg trains.
  """
  B, P, V, L = (prefix.shape[0], prefix.shape[1], model.vocab_size,
                model.num_tokens)
  pos = torch.arange(L, device=prefix.device)[None]
  keep = pos[:, :P] < prefix_len[:, None]
  gen = pos >= prefix_len[:, None]
  n_gen = gen.sum(-1)
  decided = torch.zeros_like(gen)
  x = model.prior_sample(B, L)
  x[:, :P] = torch.where(keep, prefix, x[:, :P])
  ts, ones = (torch.linspace(1, eps, num_steps + 1, device=x.device),
              torch.ones(B, 1, device=x.device))
  for i in range(num_steps):
    logp = model.forward(
      x, model._sigma_from_alphat(model.noise(ts[i] * ones)[1]))
    pred = (logp.argmax(-1) if temperature == 0
            else _categorical((logp / temperature).softmax(-1)))
    conf = logp.gather(-1, pred[..., None]).squeeze(-1)
    if not revise:
      pred, conf = (torch.where(decided, x, pred),
                    conf.masked_fill(decided, float('inf')))
    n_keep = (n_gen if i == num_steps - 1
              else (model.noise(ts[i + 1] * ones)[1].squeeze(-1)
                    * n_gen).round().long())
    # The n_keep most confident generated positions are decided.
    decided = gen & (
      conf.masked_fill(~gen, -float('inf')).argsort(
        -1, descending=True).argsort(-1) < n_keep[:, None])
    x = torch.where(decided, pred,
                    torch.where(gen, torch.randint_like(x, V), x))
    x[:, :P] = torch.where(keep, prefix, x[:, :P])
  return x


@torch.no_grad()
def generate_renoise(model, prefix, prefix_len, num_steps, temperature=1.0,
                     eps=1e-5):
  """Predict-and-renoise sampler.

  The 'pure' predictor-corrector (PC) sampler of the Simplex paper's UDM
  baselines (arXiv 2609.35553, App. I.2): each step draws
  x0_hat ~ Cat(softmax(logits / T)) at every generated position and
  re-noises it with the forward marginal,
  x_s ~ Cat(alpha_s e_{x0_hat} + (1 - alpha_s) uniform), i.e. q(x_s | x0, x_t)
  is replaced by q(x_s | x0), so x_t enters only through the model input.
  alpha_s = 1 at the last step, which returns x0_hat.

  Same time grid, prompt clamping and temperature convention as
  generate_with_prefix (T = 0: argmax). Like the confidence sampler, a
  correct token survives only if the model predicts it again; unlike it,
  which positions keep their prediction is random, not ordered by
  confidence.
  """
  B, P, V = prefix.shape[0], prefix.shape[1], model.vocab_size
  keep = torch.arange(P, device=prefix.device)[None] < prefix_len[:, None]
  x = model.prior_sample(B, model.num_tokens)
  x[:, :P] = torch.where(keep, prefix, x[:, :P])
  start = int(prefix_len.min())
  ts, ones, f64 = (torch.linspace(1, eps, num_steps + 1, device=x.device),
                   torch.ones(B, 1, device=x.device),
                   model.config.sampling.use_float64)
  for i in range(num_steps):
    # DUO_BASE returns log_softmax(logits).
    logp = model.forward(
      x, model._sigma_from_alphat(model.noise(ts[i] * ones)[1]))[:, start:]
    if temperature == 0:
      x0 = logp.argmax(-1)
    else:
      p = logp.exp() if temperature == 1.0 else (logp / temperature).softmax(-1)
      # float64 CDF: exact over the 49k vocabulary.
      x0 = _categorical_cdf(p.double() if f64 else p)
    if i < num_steps - 1:
      # Keep x0_hat with probability alpha_s, else a uniform token.
      x0 = torch.where(
        torch.rand(x0.shape, device=x0.device)
        < model.noise(ts[i + 1] * ones)[1],
        x0, torch.randint_like(x0, V))
    x[:, start:] = x0
    x[:, :P] = torch.where(keep, prefix, x[:, :P])
  return x


@torch.no_grad()
def greedy_tail_step(model, x, prefix, prefix_len, eps=1e-5):
  """One greedy-tail step (Eq. 7 of the CTR-Reg paper; DUO's greedy noise
  removal).

  A forward pass at the terminal time eps and a per-position argmax over the
  generated region, prompt clamped. Temperature-free.

  Returns: the new x and the number of changed positions per row.
  """
  P = prefix.shape[1]
  keep = torch.arange(P, device=x.device)[None] < prefix_len[:, None]
  start = int(prefix_len.min())
  y = x.clone()
  y[:, start:] = model.forward(x, model._sigma_from_alphat(model.noise(
    eps * torch.ones(x.shape[0], 1, device=x.device))[1]))[:, start:].argmax(-1)
  y[:, :P] = torch.where(keep, prefix, y[:, :P])
  return y, (y != x).sum(-1)


def _mcnemar_p(b, c):
  """Exact two-sided McNemar test on the discordant pairs.

  b: pairs where only A is right, c: pairs where only B is right.
  """
  n = b + c
  return 1.0 if n == 0 else min(
    1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


# ---------------------------------------------------------------------------
# mode=gsm8k_eval
# ---------------------------------------------------------------------------
@torch.no_grad()
def gsm8k_eval(diffusion_model, config, logger, tokenizer):
  """Conditional generation on the 1319 GSM8K test problems.

  For every value in gsm8k.steps, runs the sampler and then
  gsm8k.greedy_steps greedy-tail steps; the samples are scored after every
  greedy step k = 0..greedy_steps, and each k is written to its own JSON in
  gsm8k.output_dir.

  Config (`gsm8k.*`): data_path, output_dir, steps (int or list),
  temperature (0 = argmax), batch_size, timeout, and optionally greedy_steps
  (default 0 = S-FLM protocol), sampler ('ancestral' | 'confidence' |
  'renoise', default 'ancestral') and revise (confidence sampler, default
  True).
  """
  assert config.algo.name in ('duo', 'duo_base'), (
    'generate_with_prefix implements the uniform-state (DUO) posterior only')
  torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
  dev = 'cuda' if torch.cuda.is_available() else 'cpu'
  model = diffusion_model.load_from_checkpoint(
    config.eval.checkpoint_path, tokenizer=tokenizer, config=config).to(dev)
  if config.eval.disable_ema:
    model.ema = None
  model._eval_mode()
  g = config.gsm8k
  recs = json.load(open(g.data_path))
  sep = tokenizer(config.data.separator, add_special_tokens=False).input_ids
  prompts = [[tokenizer.bos_token_id]
             + tokenizer(r['prompt'].strip(), add_special_tokens=False).input_ids
             + sep
             for r in recs]
  os.makedirs(g.output_dir, exist_ok=True)
  summary = {}
  # Greedy-tail steps after the sampler (0 = S-FLM protocol); the samples are
  # scored after every step k = 0..G.
  G = int(g.get('greedy_steps', 0))
  S, rev = g.get('sampler', 'ancestral'), bool(g.get('revise', True))
  assert S in ('ancestral', 'confidence', 'renoise'), S
  assert g.temperature >= 0, 'temperature must be >= 0 (0 = argmax)'
  tag_s = f"{S}-{'revise' if rev else 'freeze'}" if S == 'confidence' else S
  for steps in ([g.steps] if isinstance(g.steps, int) else list(g.steps)):
    # Greedy steps draw no random numbers: k = 0 is the plain run.
    torch.manual_seed(config.seed)
    outs, chg = [[] for _ in range(G + 1)], [[] for _ in range(G)]
    for i in trange(0, len(recs), g.batch_size,
                    desc=f'GSM8K {tag_s} steps={steps} greedy={G}'):
      ids = prompts[i:i + g.batch_size]
      lens = torch.tensor([len(p) for p in ids], device=dev)
      pre = torch.zeros(len(ids), int(lens.max()), dtype=torch.long,
                        device=dev)
      for j, p in enumerate(ids):
        pre[j, :len(p)] = torch.tensor(p)
      if S == 'ancestral':
        x = generate_with_prefix(model, pre, lens, steps, g.temperature)
      elif S == 'renoise':
        x = generate_renoise(model, pre, lens, steps, g.temperature)
      else:
        x = generate_confidence(model, pre, lens, steps, g.temperature, rev)
      for k in range(G + 1):
        if k:
          x, c = greedy_tail_step(model, x, pre, lens)
          chg[k - 1] += c.tolist()
        xc = x.cpu()
        outs[k] += [tokenizer.decode(xc[j, len(p):].tolist(),
                                     skip_special_tokens=True)
                    for j, p in enumerate(ids)]
    oks = [[bool(sandbox_gsm8k.evaluate_samples(
              o, r['response_ground_truth'], timeout_s=g.timeout))
            for o, r in zip(outs[k], recs)]
           for k in range(G + 1)]
    for k, ok in enumerate(oks):
      acc = sum(ok) / len(ok)
      summary[(steps, k)] = acc
      tag = f'_greedy{k}' if k else ''
      mc = [float(np.mean(c)) for c in chg[:k]]
      # Discordant pairs vs k = 0, on the same samples.
      b, c = (sum(a and not o for a, o in zip(oks[0], ok)),
              sum(o and not a for a, o in zip(oks[0], ok)))
      logger.info(
        f'GSM8K accuracy ({tag_s}, steps={steps}, greedy={k}, '
        f'T={g.temperature}): {100 * acc:.2f}% ({sum(ok)}/{len(ok)})'
        + (f' | vs greedy=0: +{c}/-{b}, McNemar p={_mcnemar_p(b, c):.3g}'
           f' | positions changed at this greedy step: {mc[-1]:.2f}'
           if k else ''))
      out_path = os.path.join(
        g.output_dir, f'gsm8k_steps{steps}_T{g.temperature}{tag}.json')
      with open(out_path, 'w') as f:
        json.dump({
          'checkpoint': config.eval.checkpoint_path,
          'sampler': tag_s,
          'steps': steps,
          'greedy_steps': k,
          'nfe': steps + k,
          'temperature': g.temperature,
          'accuracy': acc,
          'num_correct': sum(ok),
          'num_total': len(ok),
          'changed_per_greedy_step': mc,
          'records': [
            dict(r, response=o, correct=q,
                 changed=[chg[s][n] for s in range(k)])
            for n, (r, o, q) in enumerate(zip(recs, outs[k], ok))]},
          f, indent=2)
  logger.info('GSM8K summary ((steps, greedy): accuracy %) '
              + ', '.join(f'{k}: {100 * v:.2f}' for k, v in summary.items()))
