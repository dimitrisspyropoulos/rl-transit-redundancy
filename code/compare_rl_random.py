# -*- coding: utf-8 -*-
"""RL εναντι τυχαιας αναζητησης: ζευγαρωτη συγκριση.

Διαβαζει τους φακελους batch του RL (v6.py / v7.py) και της τυχαιας αναζητησης
(random_search.py) και ζευγαρωνει τα τρεξιματα με ΙΔΙΟ μοντελο, seed, σεναριο και p.

Κριτηριο (επιλογη 1): ενωνουμε τα 4 επιπεδα p -> 3 seeds x 4 p = 12 ζευγαρια
ανα (μοντελο, σεναριο), και κανουμε Wilcoxon signed-rank στις διαφορες
CEF2(RL) - CEF2(random). Ανα p δινονται μονο περιγραφικα (με 5 ζευγαρια ο
Wilcoxon δεν μπορει να πεσει κατω απο p = 0.0625).

Χρηση:
    python compare_rl_random.py --rl results/v7_batch_... --random results/v7_random_batch_...
    (δεχεται και πολλους φακελους: --rl A B --random C D, π.χ. v6 και v7 μαζι)

Εξοδος (στο --out, προεπιλογη results/compare_<ημερομηνια>/):
    rl_vs_random_pairs.csv       ενα ζευγαρι ανα γραμμη
    rl_vs_random_report.txt      ο πινακας για το paper, σε κειμενο
    rl_vs_random_table.csv       ο ιδιος πινακας σε CSV
    learning_curves_<model>.png  καλυτερος CEF2 ανα βημα, μεσος ± σ στα seeds
"""
import argparse
import csv
import json
import statistics as st
from datetime import datetime
from pathlib import Path

METRICS = [  # (στηλη, ονομα, "higher" ή "lower" ειναι καλυτερο)
    ("best_CEF2", "CEF2", "higher"),
    ("best_CEF", "CEF", "higher"),
    ("best_exposure", "exposure %", "lower"),
    ("best_att", "ATT (min)", "lower"),
    ("cost_vs_R0_pct", "κοστος vs R0 %", "lower"),
]

SEG = 200                 # σημεια ανα επιπεδο p στο διαγραμμα
RL_COLOR = "#2a78d6"      # μπλε
RND_COLOR = "#eb6834"     # πορτοκαλι
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"


def read_rows(folders):
    rows = []
    for folder in folders:
        files = sorted(Path(folder).glob("summary_all_runs_*.csv"))
        if not files:
            raise SystemExit(f"Δεν βρεθηκε summary_all_runs_*.csv στο {folder}")
        for f in files:
            with open(f, encoding="utf-8") as fh:
                rows += list(csv.DictReader(fh))
    return rows


def key(r):
    return (r["model"], int(r["seed"]), r["scenario"], round(float(r["p"]), 4))


def fmt(x, nd=4):
    return "NA" if x is None else f"{x:.{nd}f}"


def wilcoxon_p(diffs):
    try:
        from scipy.stats import wilcoxon
    except Exception:
        return None
    if not any(abs(d) > 1e-12 for d in diffs):
        return 1.0
    return float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)


def mean_sd(v):
    if not v:
        return None, None
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def compare(rl_rows, rnd_rows, out_dir):
    rl = {key(r): r for r in rl_rows if r["policy"] == "rl"}
    rnd = {key(r): r for r in rnd_rows if r["policy"] == "random"}

    pairs = []
    for k, r in sorted(rl.items()):
        q = rnd.get(k)
        if q is None:
            # η τυχαια αναζητηση δεν κοιταει την ανταμοιβη: S1 και S2 ειναι το ιδιο
            # τρεξιμο, οποτε αν λειπει το ενα σεναριο χρησιμοποιουμε το αλλο
            other = "S2_energy" if k[2] == "S1_service" else "S1_service"
            q = rnd.get((k[0], k[1], other, k[3]))
        if q is None:
            continue
        pair = {"model": k[0], "seed": k[1], "scenario": k[2], "p": k[3]}
        for col, _, _ in METRICS:
            a, b = float(r[col]), float(q[col])
            pair[col + "_rl"] = a
            pair[col + "_random"] = b
            pair[col + "_diff"] = a - b
        pairs.append(pair)
    if not pairs:
        raise SystemExit("Κανενα ζευγαρι: ελεγξε οτι τα seeds, τα p και το μοντελο ταιριαζουν.")

    with open(out_dir / "rl_vs_random_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
        w.writeheader()
        w.writerows(pairs)

    table, lines = [], []
    lines.append("RL εναντι τυχαιας αναζητησης - ζευγαρωτη συγκριση (ιδιο seed, σεναριο, p)")
    lines.append("διαφορα = RL - random · νικη = το RL καλυτερο στην κατευθυνση του δεικτη")
    lines.append("")
    for model in sorted({p["model"] for p in pairs}):
        for sc in sorted({p["scenario"] for p in pairs if p["model"] == model}):
            grp = [p for p in pairs if p["model"] == model and p["scenario"] == sc]
            lines.append(f"=== {model} | {sc} | {len(grp)} ζευγαρια "
                         f"({len({g['seed'] for g in grp})} seeds x {len({g['p'] for g in grp})} p) ===")
            for col, name, better in METRICS:
                d = [g[col + "_diff"] for g in grp]
                sign = 1 if better == "higher" else -1
                wins = sum(1 for x in d if sign * x > 1e-12)
                ties = sum(1 for x in d if abs(x) <= 1e-12)
                m_rl, s_rl = mean_sd([g[col + "_rl"] for g in grp])
                m_rn, s_rn = mean_sd([g[col + "_random"] for g in grp])
                m_d, s_d = mean_sd(d)
                pv = wilcoxon_p(d)
                table.append({"model": model, "scenario": sc, "p": "ολα", "metric": name,
                              "n_pairs": len(d), "rl_mean": m_rl, "rl_sd": s_rl,
                              "random_mean": m_rn, "random_sd": s_rn,
                              "diff_mean": m_d, "diff_sd": s_d, "rl_wins": wins, "ties": ties,
                              "random_wins": len(d) - wins - ties, "wilcoxon_p": pv})
                lines.append(f"  {name:<15} RL {fmt(m_rl)} ± {fmt(s_rl)} | random {fmt(m_rn)} ± {fmt(s_rn)}"
                             f" | διαφορα {m_d:+.4f} ± {fmt(s_d)} | RL νικα {wins}/{len(d)} (ισοπ. {ties})"
                             f" | Wilcoxon p = {fmt(pv) if pv is not None else 'NA (χωρις scipy)'}")
            lines.append("  ανα p (μονο CEF2, περιγραφικα):")
            for pval in sorted({g["p"] for g in grp}):
                sub = [g for g in grp if g["p"] == pval]
                d = [g["best_CEF2_diff"] for g in sub]
                m_rl, s_rl = mean_sd([g["best_CEF2_rl"] for g in sub])
                m_rn, s_rn = mean_sd([g["best_CEF2_random"] for g in sub])
                wins = sum(1 for x in d if x > 1e-12)
                table.append({"model": model, "scenario": sc, "p": pval, "metric": "CEF2",
                              "n_pairs": len(d), "rl_mean": m_rl, "rl_sd": s_rl,
                              "random_mean": m_rn, "random_sd": s_rn,
                              "diff_mean": st.mean(d), "diff_sd": (st.stdev(d) if len(d) > 1 else 0.0),
                              "rl_wins": wins, "ties": sum(1 for x in d if abs(x) <= 1e-12),
                              "random_wins": sum(1 for x in d if x < -1e-12), "wilcoxon_p": None})
                lines.append(f"    p={pval:.2f}: RL {fmt(m_rl)} ± {fmt(s_rl)} | random {fmt(m_rn)} ± {fmt(s_rn)}"
                             f" | RL νικα {wins}/{len(d)}")
            lines.append("")

    with open(out_dir / "rl_vs_random_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    with open(out_dir / "rl_vs_random_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return pairs


def read_traces(folders, policy):
    """{(model, scenario): {seed: [καμπυλη p=0.05 | 0.10 | 0.15 | 0.20 στη σειρα]}}"""
    out = {}
    for folder in folders:
        for tf in Path(folder).glob("*/best_CEF2_trace.json"):
            model = tf.parent.name.split("_")[0]
            data = json.loads(tf.read_text(encoding="utf-8"))
            if data.get("policy") != policy:
                continue
            by_sc = {}
            for k, tr in data["traces"].items():
                sc, p = k.split("|p=")
                by_sc.setdefault(sc, []).append((float(p), tr))
            for sc, lst in by_sc.items():
                # Καθε p ξαναδειγματοληπτειται σε SEG σημεια: στο v8 το RL (δοκιμη) και η
                # τυχαια αναζητηση εχουν διαφορετικο πληθος βηματων ανα p αλλα ΙΔΙΟ
                # συνολικο πληθος αξιολογησεων, αρα καθε τμημα = ιδιος προυπολογισμος.
                chain = []
                for _, tr in sorted(lst):
                    if not tr:
                        continue
                    idx = [round(i * (len(tr) - 1) / (SEG - 1)) for i in range(SEG)]
                    chain += [tr[i] for i in idx]
                out.setdefault((model, sc), {})[int(data["seed"])] = chain
            out.setdefault(("_R0", model), data.get("R0_CEF2"))
    return out


def plot_curves(rl_dirs, rnd_dirs, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print("Χωρις διαγραμμα:", e)
        return
    tr_rl = read_traces(rl_dirs, "rl")
    tr_rn = read_traces(rnd_dirs, "random")
    models = sorted({m for (m, _) in tr_rl if m != "_R0"})
    for model in models:
        scs = sorted({sc for (m, sc) in tr_rl if m == model})
        fig, axes = plt.subplots(1, len(scs), figsize=(6.9, 2.6), sharey=True, squeeze=False)
        for ax, sc in zip(axes[0], scs):
            finals = []
            for tr, color, label in ((tr_rl, RL_COLOR, "RL (Q-learning)"),
                                     (tr_rn, RND_COLOR, "Τυχαία αναζήτηση")):
                runs = tr.get((model, sc)) or tr.get((model, "S1_service")) or {}
                if not runs:
                    continue
                n = min(len(v) for v in runs.values())
                arr = np.array([v[:n] for v in runs.values()], dtype=float)
                m, s = arr.mean(axis=0), arr.std(axis=0, ddof=1) if len(arr) > 1 else np.zeros(n)
                x = np.arange(n)
                ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, linewidth=0)
                ax.plot(x, m, color=color, linewidth=2, label=f"{label} (n={len(arr)})")
                finals.append((m[-1], x[-1]))
            # τελικες τιμες διπλα στις γραμμες: η μεγαλυτερη λιγο πανω, η μικροτερη λιγο κατω
            for rank, (val, xe) in enumerate(sorted(finals, reverse=True)):
                dy = 0 if len(finals) == 1 else (6 if rank == 0 else -6)
                ax.annotate(f"{val:.3f}", xy=(xe, val), xytext=(4, dy),
                            textcoords="offset points", va="center", fontsize=8, color=INK)
            r0 = tr_rl.get(("_R0", model))
            if r0:
                ax.axhline(r0, color=INK2, linewidth=1, linestyle=":")
                ax.annotate("R₀", xy=(0, r0), xytext=(2, 3), textcoords="offset points",
                            fontsize=8, color=INK2)
            steps_per_p = n // 4 if runs else 0
            for j in range(1, 4):
                ax.axvline(j * steps_per_p, color=GRID, linewidth=1)
            ax.set_xticks([steps_per_p * (j + 0.5) for j in range(4)])
            ax.set_xticklabels(["p=0.05", "p=0.10", "p=0.15", "p=0.20"], fontsize=8, color=INK2)
            ax.set_title(sc.replace("_", " "), fontsize=9, color=INK)
            ax.tick_params(axis="y", labelsize=8, colors=INK2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(GRID)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
        axes[0][0].set_ylabel("Καλύτερος CEF₂", fontsize=9, color=INK)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, 1.02))
        fig.suptitle(f"{model}: καλύτερος CEF₂ (μέσος ± σ στα seeds) · κάθε τμήμα p = ίδιος αριθμός αξιολογήσεων",
                     fontsize=9, color=INK, y=1.10)
        fig.tight_layout()
        path = out_dir / f"learning_curves_{model}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RL εναντι τυχαιας αναζητησης")
    ap.add_argument("--rl", nargs="+", required=True, help="φακελος/οι batch του RL")
    ap.add_argument("--random", nargs="+", required=True, help="φακελος/οι batch της τυχαιας αναζητησης")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else (Path(__file__).resolve().parent / "results" /
                                     f"compare_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
    out.mkdir(parents=True, exist_ok=True)
    compare(read_rows(a.rl), read_rows(a.random), out)
    plot_curves(a.rl, a.random, out)
    print("\nCOMPARE DONE ->", out)
