"""Retain-Revise Sampler (RRS) for uniform-state DLMs trained with CTR-Reg.

Standalone: it only IMPORTS the codebase (configs, algo, dataloader, metrics)
and modifies nothing.

Per step t -> s (one forward pass, compute-matched with ancestral):
  1. Ancestral proposal from the exact uniform-state posterior
     q(z_s | z_t, x_theta) (Eq. 4), float64.
  2. Retention gate: where argmax x_theta == z_t and p(z_t) >= keep_tau,
     keep z_t (blocks the prior's 'jump-elsewhere' noise).
  3. Budgeted revision (t <= rev_t): at confident disagreements
     (p_max >= rev_tau) adopt the argmax, at most rev_frac*L per sequence,
     largest margin p_max - p(z) first. Ancestral alone adopts predictions
     only w.p. O(1/T) (App. D); the budget avoids the hundreds of
     simultaneous edits that collapse greedy decoding.
Optional mid-trajectory greedy correctors (extra NFEs) at times corr_at, each
budgeted and stopped at convergence.
Adaptive greedy tail at t=eps: full argmax, stops once fewer than tail_tol*L
positions change (CTR-Reg converges to ~3-11).

Options are `+rrs.<key>` overrides of DEFAULTS. Writes rrs_samples.json to
the Hydra run directory. Run from the repo root, e.g.:

  python -u experiments/rr_sampler.py data=openwebtext-split model=small \
    algo=duo_base eval.checkpoint_path=/path/to/last.ckpt \
    sampling.steps=128 +shortcut_removal=False +latent_noise=False \
    +rrs.rev_frac=0.02
"""
import json
import math
import os
import sys

import hydra
import lightning as L
import omegaconf
import torch

# Repo root on sys.path, so that the repo modules import from experiments/.
sys.path.insert(
  0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Registers the OmegaConf resolvers; main() itself is guarded by __name__.
import main  # noqa: E402,F401
import algo  # noqa: E402
import dataloader  # noqa: E402

NEG = -float('inf')
DEFAULTS = dict(eps=1e-5, temp=1.0, p_nucleus=1.0,
                keep_t=1.0, keep_tau=0.5,
                rev_t=0.5, rev_tau=0.9, rev_frac=0.02,
                corr_at=[0.5, 0.25, 0.1], corr_iters=2, corr_tau=0.9,
                corr_frac=0.05, corr_tol=0.002,
                tail_max=5, tail_tol=0.005)


def top_p(logp, p):
  """Nucleus filtering WITH renormalization (needed: the uniform posterior
  mixes x_theta with constants)."""
  if p >= 1:
    return logp
  s, idx = logp.sort(-1, descending=True)
  ps = s.exp()
  s = s.masked_fill(ps.cumsum(-1) - ps > p, NEG)
  return torch.full_like(logp, NEG).scatter(-1, idx, s).log_softmax(-1)


def gumbel_sample(q):
  """Categorical sample; works for unnormalized q."""
  return (q / (1e-10 - (torch.rand_like(q) + 1e-10).log())).argmax(-1)


class RRS:
  def __init__(self, model, cfg):
    self.m, self.K, self.c, self.nfe = model, model.vocab_size, cfg, 0
    self.stats = {k: [] for k in ['rescued', 'revised', 'corr_changes',
                                  'tail_changes']}

  def alpha(self, t, B):
    return self.m.noise(
      torch.full((B, 1), t, device=self.m.device))[1].double()

  def denoise(self, z, t):
    """Returns log x_theta (float64, tempered, nucleus-filtered) and
    alpha_t (B, 1)."""
    a = self.alpha(t, z.shape[0])
    logp = self.m.forward(z, self.m._sigma_from_alphat(a.float())).double()
    self.nfe += 1
    return top_p((logp / self.c.temp).log_softmax(-1), self.c.p_nucleus), a

  def revise(self, z, logp, budget, tau):
    """Adopts the argmax at confident disagreements: at most `budget` per
    sequence, largest margin first."""
    if budget <= 0:
      return z, 0.
    pmax, xhat = logp.max(-1)
    pmax, pz = pmax.exp(), logp.gather(-1, z[..., None]).squeeze(-1).exp()
    score = torch.where((xhat != z) & (pmax >= tau), pmax - pz,
                        torch.full_like(pz, NEG))
    v, i = score.topk(min(budget, z.shape[1]), -1)
    sel = torch.zeros_like(z, dtype=torch.bool).scatter(-1, i, v > NEG)
    return torch.where(sel, xhat, z), sel.sum().item() / z.shape[0]

  def step(self, z, t, t_next):
    c = self.c
    logp, a_t = self.denoise(z, t)
    p = logp.exp()
    a_s = self.alpha(t_next, z.shape[0])
    a_t, a_s = a_t[..., None], a_s[..., None]
    a_ts = a_t / a_s
    # Eq. 4 numerator without the z_t terms ...
    q = (a_s - a_t) * p + (1 - a_ts) * (1 - a_s) / self.K
    # ... plus the z_t terms.
    q = q.scatter_add(
      -1, z[..., None],
      a_t * self.K * p.gather(-1, z[..., None]) + (a_ts - a_t))
    z_new = gumbel_sample(q)
    if t <= c.keep_t:  # retention gate
      pmax, xhat = logp.max(-1)
      keep = (xhat == z) & (pmax.exp() >= c.keep_tau)
      self.stats['rescued'].append(
        ((z_new != z) & keep).sum().item() / z.shape[0])
      z_new = torch.where(keep, z, z_new)
    if t <= c.rev_t:  # budgeted revision
      z_new, n = self.revise(z_new, logp, math.ceil(c.rev_frac * z.shape[1]),
                             c.rev_tau)
      self.stats['revised'].append(n)
    return z_new

  def corrector(self, z, t):
    """Greedy, budgeted corrector at the current noise level (extra NFEs)."""
    for _ in range(self.c.corr_iters):
      logp, _ = self.denoise(z, t)
      z, n = self.revise(z, logp, math.ceil(self.c.corr_frac * z.shape[1]),
                         self.c.corr_tau)
      self.stats['corr_changes'].append(n)
      if n <= self.c.corr_tol * z.shape[1]:
        break
    return z

  def tail(self, z):
    """Adaptive greedy tail at t = eps (Eq. 7); stops at a near-fixed
    point."""
    for _ in range(self.c.tail_max):
      z_new = self.denoise(z, self.c.eps)[0].argmax(-1)
      n = (z_new != z).sum().item() / z.shape[0]
      self.stats['tail_changes'].append(n)
      z = z_new
      if n <= self.c.tail_tol * z.shape[1]:
        break
    return z

  @torch.no_grad()
  def sample(self, B, L):
    c = self.c
    z = torch.randint(0, self.K, (B, L), device=self.m.device)
    ts = torch.linspace(1, c.eps, c.steps + 1).tolist()
    corr = sorted(c.corr_at, reverse=True)
    for i in range(c.steps):
      z = self.step(z, ts[i], ts[i + 1])
      while corr and ts[i + 1] <= corr[0]:
        corr.pop(0)
        z = self.corrector(z, ts[i + 1])
    return self.tail(z)


@hydra.main(version_base=None, config_path='../configs', config_name='config')
def run(config):
  L.seed_everything(config.seed)
  tok = dataloader.get_tokenizer(config)
  c = omegaconf.OmegaConf.merge(
    omegaconf.OmegaConf.create({**DEFAULTS, 'steps': config.sampling.steps}),
    config.get('rrs') or {})
  model = algo.DUO_BASE.load_from_checkpoint(
    config.eval.checkpoint_path, tokenizer=tok, config=config).to('cuda')
  if config.eval.disable_ema:
    model.ema = None
  model._eval_mode()
  model.metrics.gen_ppl.reset()
  model.metrics.sample_entropy.reset()
  sampler, texts = RRS(model, c), []
  for b in range(config.sampling.num_sample_batches):
    x = sampler.sample(config.loader.eval_batch_size, config.model.length)
    model.metrics.record_entropy(x)
    t = tok.batch_decode(x)
    model.metrics.record_generative_perplexity(t, config.model.length,
                                               model.device)
    texts += t
    print(f'batch {b}: NFE so far {sampler.nfe}', flush=True)
  ppl, ent = (model.metrics.gen_ppl.compute().item(),
              model.metrics.sample_entropy.compute().item())

  def mean(v):
    return sum(v) / max(len(v), 1)

  st = sampler.stats
  nfe = sampler.nfe / config.sampling.num_sample_batches
  out = {'gen_ppl': ppl, 'entropy': ent, 'nfe_per_batch': nfe,
         'rrs_config': omegaconf.OmegaConf.to_container(c),
         'rescued_per_step': mean(st['rescued']),
         'revised_per_step': mean(st['revised']),
         'corr_changes': st['corr_changes'],
         'tail_changes': st['tail_changes'],
         'checkpoint': config.eval.checkpoint_path,
         'generated_seqs': texts}
  with open('rrs_samples.json', 'w') as f:
    json.dump(out, f, indent=2)
  print(f"GenPPL {ppl:.2f} | entropy {ent:.3f} | NFE {nfe:.0f} | "
        f"rescued/step {out['rescued_per_step']:.2f} | "
        f"revised/step {out['revised_per_step']:.2f} | tail changes "
        f"{[round(v, 1) for v in st['tail_changes'][-c.tail_max:]]}")


if __name__ == '__main__':
  run()
