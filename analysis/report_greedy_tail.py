#!/usr/bin/env python3
"""Builds (1) the LaTeX greedy-tail table (PPL / entropy / changed-positions rows, appendix style) and (2) the Figure-2-style
plot of positions changed per greedy-tail step, from run JSONs of greedy_tail_sdllm.py.
Table source: --table_run (one trajectory, samples saved at several g; default protocol) or --run_dir + --budget (compute-matched runs)."""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--table_run", default=None, help="one run JSON whose saved g values form the columns (same samples tracked across g)")
ap.add_argument("--run_dir", default=None, help="directory with compute-matched n*_g*.json runs (alternative to --table_run)")
ap.add_argument("--budget", type=int, default=512, help="with --run_dir: keep runs with n_ancestral + g == budget")
ap.add_argument("--reference", default=None, help="reference JSON from gen_ppl_eval.py --reference_text")
ap.add_argument("--ref_entropy", type=float, default=None, help="reference entropy given directly (e.g. 5.40 for DUO-524B at length 1024)")
ap.add_argument("--evaluator", default="meta-llama/Llama-2-7b-hf", help="which gen_ppl entry fills the PPL row")
ap.add_argument("--evaluator_label", default="Llama-2-7B")
ap.add_argument("--preset", default="duo17b", choices=["duo17b", "duo524b"], help="caption wording and label")
ap.add_argument("--figure", nargs="*", default=[], help="LABEL=run.json entries to plot (e.g. DUO-1.7B=.../n500_g20.json)")
ap.add_argument("--out", required=True, help="output prefix, e.g. .../report/duo17b")
args = ap.parse_args()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
load = lambda p: json.loads(Path(p).read_text())
ref = load(args.reference) if args.reference else {}; ref_ent = args.ref_entropy if args.ref_entropy is not None else ref.get("entropy")
assert ref_ent is not None, "give --reference or --ref_entropy"
P = {"duo17b": dict(title="Greedy-tail sampling at the 1.7B scale.", label="tab:appendix-17b-greedy-tail",
                    desc="the officially released DUO-1.7B checkpoint \\citep{sahoo2026scaling} (1.7B non-embedding parameters, 2.1T training tokens",
                    cmp="Because tokenizer, sequence length and PPL evaluator differ from our 20B-token models"),
     "duo524b": dict(title="Greedy-tail sampling collapses diversity at scale, too.", label="tab:appendix-524b-greedy-tail",
                     desc="the officially released DUO checkpoint \\citep{sahoo2025the} (524B training tokens",
                     cmp="Because this checkpoint's native sequence length differs from our 20B-token models (512)")}[args.preset]

# ---------------- table ----------------
if args.table_run:  # one trajectory: column g = the same samples after g greedy steps
    r = load(args.table_run); base = Path(args.table_run).parent; G = sorted(int(k) for k in r["samples"]); ns = r["num_samples"]; L = r["length"]
    ppl = [load(base / r["samples"][str(g)])["gen_ppl"][args.evaluator] for g in G]; ent = [r["entropy"][str(g)] for g in G]
    chg = [(r["changes_mean"][g - 1], r["changes_pct_mean"][g - 1]) if g > 0 else None for g in G]  # (count, %) changed at the g-th greedy step
    proto = f"{r['n_ancestral']} ancestral steps followed by $g$ greedy-tail steps, tracking the same samples across $g$"
else:  # compute-matched: one run per g with n + g = budget
    runs = [load(p) for p in Path(args.run_dir).glob("n*_g*.json") if not p.name.endswith("_samples.json")]
    runs = sorted((r for r in runs if r["n_ancestral"] + r["g"] == args.budget), key=lambda r: r["g"])
    assert runs, f"no compute-matched runs with budget {args.budget} in {args.run_dir}"
    G = [r["g"] for r in runs]; ns = runs[0]["num_samples"]; L = runs[0]["length"]; ent = [r["entropy"][str(r["g"])] for r in runs]
    ppl = [load(Path(args.run_dir) / r["samples"][str(r["g"])])["gen_ppl"][args.evaluator] for r in runs]
    chg = [(r["changes_mean"][-1], r["changes_pct_mean"][-1]) if r["g"] > 0 else None for r in runs]  # (count, %) at the g-th (last) greedy step
    proto = f"total step budget {args.budget}"
best = min(range(len(ppl)), key=ppl.__getitem__); n = len(G)
ppl_cells = [f"\\textbf{{{v:.2f}}}" if i == best else f"{v:.2f}" for i, v in enumerate(ppl)]
ent_cells = [f"\\entokB{{{v:.2f}}}" if v >= ref_ent else f"\\enbadB{{{v:.2f}}}" for v in ent]
chg_cells = ["--" if v is None else f"{v[0]:.0f}{{\\scriptsize\\,({v[1]:.1f}\\%)}}" for v in chg]  # e.g. 811 (39.6%)
row = lambda label, cells: "\\cellcolor{labelgray}\\textbf{" + label + "} & " + " & ".join(cells) + " \\\\"
mid = "\\cmidrule(lr){1-" + str(n + 1) + "}"
caption = (f"\\caption{{\\textbf{{{P['title']}}} PPL ({args.evaluator_label}, {ns} generated samples), generation entropy, and the number (percentage) of the {L} positions "
           f"changed at the $g$-th greedy-tail step for {P['desc']}, sequence length {L}; {proto}) across greedy-tail step counts $g$. Entropy is colored \\entokB{{green}} when it "
           f"meets or exceeds the real-OpenWebText reference entropy computed with this model's tokenizer at sequence length {L} (${ref_ent:.2f}$) and \\enbadB{{red}} when it falls "
           f"short, following the convention of Table~\\ref{{tab:appendix-greedy-tail-ppl}}. The \\textbf{{bolded}} PPL is the lowest across all $g$. {P['cmp']}, magnitudes are "
           f"\\emph{{not}} directly comparable to Table~\\ref{{tab:appendix-greedy-tail-ppl}}; only the trends, and each model's standing relative to its own reference entropy, should be compared.}}")
lines = ["\\providecommand{\\entokB}[1]{\\textcolor{entokB}{#1}}", "\\providecommand{\\enbadB}[1]{\\textcolor{enbadB}{#1}}", "\\definecolor{entokB}{HTML}{2E7D32}",
         "\\definecolor{enbadB}{HTML}{C62828}", "\\definecolor{labelgray}{HTML}{F2F2F2}", "", "\\begin{table}[t]", "\\centering", "\\small", "\\renewcommand{\\arraystretch}{1.3}",
         "\\setlength{\\tabcolsep}{5pt}", caption, "\\label{" + P["label"] + "}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l|" + "c" * n + "}",
         "\\specialrule{1.1pt}{2pt}{2pt}", row("Greedy-Tail Steps ($g$)", [f"\\textbf{{{g}}}" for g in G]), "\\specialrule{0.9pt}{1pt}{1pt}",
         row("PPL ($\\downarrow$)", ppl_cells), mid, row("Entropy", ent_cells), mid, row(f"Changed Positions (of {L})", chg_cells),
         "\\specialrule{1.1pt}{2pt}{2pt}", "\\end{tabular}%", "}", "\\end{table}"]
tex = "\n".join(lines) + "\n"
Path(f"{args.out}_table.tex").write_text(tex); print(tex)
print(f"reference: entropy {ref_ent:.3f}, gen_ppl {ref.get('gen_ppl', {})}")

# ---------------- figure ----------------
if args.figure:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "axes.spines.top": False})
    F = [(i.split("=", 1)[0], load(i.split("=", 1)[1])) for i in args.figure]; lens = {r["length"] for _, r in F}; one = len(lens) == 1; Lf = next(iter(lens))
    colors = ["#E66100", "#1F5FA6", "#2E7D32", "#7B3294"]  # orange = NELBO-only, as in Figure 1
    fig, ax = plt.subplots(figsize=(4.8, 3.1)); top = 0
    Y = [[v * (1 if one else 100 / r["length"]) for v in r["changes_mean"]] for _, r in F]  # counts (one length) or % (mixed lengths)
    for k, ((label, r), c, y) in enumerate(zip(F, colors, Y)):
        s = [v * (1 if one else 100 / r["length"]) for v in r["changes_std"]] or [0] * len(y); x = list(range(1, len(y) + 1))
        lo, hi = [max(a - b, 0) for a, b in zip(y, s)], [a + b for a, b in zip(y, s)]; top = max(top, max(hi))
        ax.fill_between(x, lo, hi, color=c, alpha=0.14, lw=0)
        ax.plot(x, y, ls="--", lw=1.8, color=c, marker="o", ms=4.2, mfc="white", mew=1.4, label=f"{label} (NELBO-only)", zorder=3)
        for i, ha in ((0, "left"), (len(y) - 1, "right")):
            up = y[i] >= max(yy[i] for yy in Y if len(yy) > i)  # label on the outer side: above the top curve, below the others
            ax.annotate(f"{r['changes_mean'][i]:.0f} / {r['length']}\n({r['changes_pct_mean'][i]:.1f}%)", (x[i], y[i]), xytext=(0, 12 if up else -30), textcoords="offset points", ha=ha, fontsize=7.5, color=c, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        print(f"{label}: n={r['n_ancestral']} g={r['g']} samples={r['num_samples']} | changed/step (of {r['length']}): {[round(v) for v in r['changes_mean']]}")
    gmax = max(len(r["changes_mean"]) for _, r in F)
    ax.set_xlabel("Greedy-tail step"); ax.set_xticks([1] + list(range(2, gmax + 1, 2))); ax.set_xlim(0.5, gmax + 0.5); ax.set_ylim(0, top * 1.3)
    ax.set_ylabel(f"Positions changed (of {Lf})" if one else "Positions changed (% of sequence)"); ax.grid(axis="y", alpha=0.25, lw=0.6)
    if one: ax.secondary_yaxis("right", functions=(lambda c: c * 100 / Lf, lambda p: p * Lf / 100)).set_ylabel("% of sequence")
    else: ax.spines["right"].set_visible(False)
    from matplotlib.patches import Patch; h, l = ax.get_legend_handles_labels(); h.append(Patch(facecolor="0.55", alpha=0.25, lw=0)); l.append("±1 s.d. over samples")
    ax.legend(h, l, fontsize=7.5, frameon=False, loc="upper right"); fig.tight_layout(); [fig.savefig(f"{args.out}_changes.{ext}", dpi=300, bbox_inches="tight") for ext in ("pdf", "png")]; print(f"Saved {args.out}_changes.pdf/.png")