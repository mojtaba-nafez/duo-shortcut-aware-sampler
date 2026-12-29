#!/usr/bin/env python3
"""Multi-step greedy-tail sampling for DUO checkpoints in the duo codebase (CTR-Reg paper, Sec. 3.1). Put in the duo repo root or one folder below it.
Takes the same Hydra overrides as main.py. Per sample: n ancestral steps of the model's OWN sampler (model._ancestral_update
on model._get_sampling_time_profile), then g greedy-tail steps (the 'greedy' noise-removal step of generate_samples, repeated).
Logs positions changed at every greedy step, saves samples / ids / entropy at save_g, then Gen PPL with the duo metric logic.
Outputs match greedy_tail_sdllm.py (so report_greedy_tail.py works). Resumable per batch; split over GPUs with +rank / +world.
Extra keys: +n_ancestral=500 +g_max=20 '+save_g=[0,1,2,...]' +num_samples=1024 +batch_size=8 +out_dir=/abs/path +eval_ppl=true"""
import inspect, json, math, os, sys, time
from pathlib import Path
import hydra, lightning as L, omegaconf, torch, torch.nn.functional as F, transformers
from tqdm import tqdm
HERE = Path(__file__).resolve().parent  # find the duo repo (has configs/ and algo.py): this folder, its parent, or the cwd
ROOT = next((p for p in (HERE, HERE.parent, Path.cwd()) if (p / "configs").is_dir() and (p / "algo.py").is_file()), None)
assert ROOT is not None, "place the script in the duo repo root or one folder below it"
sys.path.insert(0, str(ROOT))
import algo, dataloader

for k, fn in {"cwd": os.getcwd, "device_count": torch.cuda.device_count, "eval": eval, "div_up": lambda x, y: (x + y - 1) // y}.items():
    if not omegaconf.OmegaConf.has_resolver(k): omegaconf.OmegaConf.register_new_resolver(k, fn)  # same resolvers as main.py

def entropy(ids): return [torch.special.entr(c.double() / c.sum()).sum().item() for c in (torch.unique(s, return_counts=True)[1] for s in ids)]  # = metrics.record_entropy

@torch.no_grad()
def gen_ppl(texts, name, max_length, batch_size, dev):  # = metrics.record_generative_perplexity (retokenize, truncate, chunk, first-EOS mask), fp32
    tok = transformers.AutoTokenizer.from_pretrained(name); tok.pad_token = tok.pad_token or tok.eos_token; eos = tok.eos_token_id
    lm = transformers.AutoModelForCausalLM.from_pretrained(name).eval().to(dev); ctx = 4096 if ("llama-2" in name.lower() or "llama2" in name.lower()) else 1024; s, n = 0.0, 0.0
    for i in tqdm(range(0, len(texts), batch_size), desc=f"Gen PPL ({name})", leave=False):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", return_token_type_ids=False, return_attention_mask=True, truncation=True, padding=True, max_length=max_length)
        for c, m in zip(enc["input_ids"].to(dev).split(ctx, -1), enc["attention_mask"].to(dev).split(ctx, -1)):
            nll = F.cross_entropy(lm(c, attention_mask=m)[0].float()[:, :-1].transpose(1, 2), c[:, 1:], reduction="none")
            valid = (((c == eos).cumsum(-1) == 1) | (c != eos))[:, 1:].double(); s += (nll.double() * valid).sum().item(); n += valid.sum().item()
    del lm; torch.cuda.empty_cache(); return math.exp(s / n)

@hydra.main(version_base=None, config_path=str(ROOT / "configs"), config_name="config")
def main(config):
    L.seed_everything(config.seed); get = lambda k, d: getattr(config, k, d)  # as in your perturbation script
    n, g, N, B, eps = int(get("n_ancestral", 500)), int(get("g_max", 20)), int(get("num_samples", 1024)), int(get("batch_size", 8)), float(get("eps", 1e-5))
    S = get("save_g", None); save_g = sorted({int(v) for v in (S.split(",") if isinstance(S, str) else S)}) if S is not None else [g]
    assert n >= 1 and all(0 <= v <= g for v in save_g), "need n_ancestral >= 1 and every save_g in [0, g_max]"
    rank, world, tag = int(get("rank", 0)), int(get("world", 1)), get("tag", None) or f"n{n}_g{g}"
    out = Path(hydra.utils.to_absolute_path(get("out_dir", "greedy_tail_duo"))); shard_dir = out / f"{tag}_shards"; shard_dir.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, N, B)); shard = lambda b: shard_dir / f"b{b:06d}.pt"

    tokenizer = dataloader.get_tokenizer(config); cls = {"duo_base": algo.DUO_BASE, "duo": algo.DUO}[config.algo.name]
    model = cls(config, tokenizer=tokenizer) if "hf" in config.algo.backbone else cls.load_from_checkpoint(config.eval.checkpoint_path, tokenizer=tokenizer, config=config)
    model = model.to("cuda")
    if config.eval.disable_ema: model.ema = None
    model._eval_mode(); model.eval(); dev, Lq = model.device, model.num_tokens
    ts = (model._get_sampling_time_profile(eps, n) if hasattr(model, "_get_sampling_time_profile") else torch.linspace(1, eps, n + 1)).to(dev)
    kw = {"labels": None} if "labels" in inspect.signature(model._ancestral_update).parameters else {}
    print(f"algo={config.algo.name} backbone={config.algo.backbone} ckpt={config.eval.checkpoint_path} V={model.vocab_size} L={Lq} | n={n} g={g} save_g={save_g} N={N} B={B} "
          f"| p_nucleus={config.sampling.p_nucleus} float64={config.sampling.use_float64} predictor={config.sampling.predictor}", flush=True)

    @torch.no_grad()
    def ancestral(x, i): return model._ancestral_update(x=x, t=ts[i] * torch.ones(len(x), 1, device=dev), dt=ts[i] - ts[i + 1], p_x0=None, **kw)[1]  # model's own step

    @torch.no_grad()
    def greedy(x): return model.forward(xt=x, sigma=model._sigma_from_alphat(model.noise(ts[-1] * torch.ones(len(x), 1, device=dev))[1])).argmax(-1)  # = noise_removal 'greedy'

    def decode(x):
        try: return model.tokenizer.batch_decode(x)  # as in main.py
        except Exception: return [model.tokenizer.decode([t for t in r if t < len(model.tokenizer)]) for r in x.tolist()]

    t_start = time.time()
    for j, b in enumerate(starts):
        if j % world != rank or shard(b).exists(): continue
        Bj = min(B, N - b); torch.manual_seed(config.seed * 1_000_003 + b); tb = time.time(); x = model.prior_sample(Bj, Lq)
        for i in tqdm(range(n), desc=f"batch {j + 1}/{len(starts)}", leave=False): x = ancestral(x, i)
        ch, rec = [], {}
        for k in range(g + 1):
            if k > 0: x_new = greedy(x); ch.append((x_new != x).sum(-1).cpu()); x = x_new
            if k in save_g: rec[k] = {"ids": x.to(torch.int32).cpu(), "entropy": entropy(x), "text": decode(x)}
        tmp = shard(b).with_suffix(".tmp"); torch.save({"changes": torch.stack(ch, 1) if ch else torch.zeros(Bj, 0, dtype=torch.long), "rec": rec}, tmp); tmp.replace(shard(b))
        print(f"batch {j + 1}/{len(starts)} done in {(time.time() - tb) / 60:.2f} min | changed at greedy steps 1..{g} (of {Lq}): {[round(v) for v in torch.stack(ch, 1).double().mean(0).tolist()] if ch else []}", flush=True)

    if not all(shard(b).exists() for b in starts): print("Shards missing (other workers still running); exiting without merge."); return
    Sh = [torch.load(shard(b), weights_only=False) for b in starts]; C = torch.cat([s["changes"] for s in Sh]).double()
    res = {"model": str(config.eval.checkpoint_path), "n_ancestral": n, "g": g, "budget": n + g, "num_samples": len(C), "length": Lq, "eps": eps, "seed": config.seed,
           "p_nucleus": float(config.sampling.p_nucleus), "changes_mean": C.mean(0).tolist(), "changes_std": C.std(0).tolist() if len(C) > 1 else [],
           "changes_pct_mean": (100 * C.mean(0) / Lq).tolist(), "entropy": {}, "samples": {}, "gen_ppl": {}}
    ev = get("ppl_evaluator", None) or config.eval.gen_ppl_eval_model_name_or_path; texts = {}
    for k in save_g:
        ents = [e for s in Sh for e in s["rec"][k]["entropy"]]; res["entropy"][str(k)] = sum(ents) / len(ents); res["samples"][str(k)] = f"{tag}_g{k}_samples.json"
        texts[k] = [t for s in Sh for t in s["rec"][k]["text"]]; torch.save(torch.cat([s["rec"][k]["ids"] for s in Sh]), out / f"{tag}_g{k}_ids.pt")
    for k in save_g:
        p = gen_ppl(texts[k], ev, Lq, int(config.eval.perplexity_batch_size), dev) if get("eval_ppl", True) else None
        if p is not None: res["gen_ppl"][str(k)] = p
        with open(out / res["samples"][str(k)], "w") as fh: json.dump({"n_ancestral": n, "g": k, "length": Lq, "entropy": res["entropy"][str(k)], "gen_ppl": {ev: p} if p is not None else {}, "text_samples": texts[k]}, fh)
    with open(out / f"{tag}.json", "w") as fh: json.dump(res, fh, indent=2)
    print(f"\n{'g':>3} | {'Gen PPL':>8} | {'entropy':>7} | changed at step g (of {Lq})")
    for k in save_g: print(f"{k:>3} | {res['gen_ppl'].get(str(k), float('nan')):8.2f} | {res['entropy'][str(k)]:7.3f} | " + ("--" if k == 0 else f"{res['changes_mean'][k - 1]:.0f} ({res['changes_pct_mean'][k - 1]:.1f}%)"))
    print(f"changed per greedy step 1..{g} (of {Lq}): {[round(v) for v in res['changes_mean']]}\nSaved {out / f'{tag}.json'} | {(time.time() - t_start) / 60:.1f} min")

if __name__ == "__main__":
    main()