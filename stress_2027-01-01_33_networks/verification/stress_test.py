# -*- coding: utf-8 -*-
"""ΤΕΣΤ ΑΝΤΟΧΗΣ των δικτυων που σχεδιασε το v8 (μετα τον σχεδιασμο, χωρις αποκατασταση).

Απαντα στο ερωτημα: «το δικτυο με υψηλοτερο CEF / CEF2 αντεχει πραγματικα περισσοτερο;»

Πρωτοκολλο ιδιο με Iliopoulou, Makridis & Kouvelas (2025):
  - τυχαιες επιθεσεις: κλεινουν k τυχαιες οδικες συνδεσεις (k = 1..10)· τα ΙΔΙΑ σεναρια
    για ολα τα δικτυα, ωστε η συγκριση με το R0 να ειναι ζευγαρωτη
  - στοχευμενες επιθεσεις: κλεινουν οι k πιο «φορτωμενες» συνδεσεις καθε δικτυου
    (passenger betweenness centrality)
  - μετραμε: % ζητησης που εξυπηρετειται ακομη (εως 2 μετεπιβιβασεις) και
    σταθμισμενη αποδοτικοτητα E = Σ d/t / Σ d

ΑΠΟ ΤΟ SPYDER: ανοιγεις ΜΟΝΟ αυτο το αρχειο, ελεγχεις τις ΡΥΘΜΙΣΕΙΣ πιο κατω, F5.
Στον ιδιο φακελο πρεπει να ειναι: stress_core.py, v8.py, seekallpaths.py,
seekallpaths_fast.py, τα αρχεια Rivera και ο φακελος results/ με τα τρεξιματα του v8.

Βγαζει στον φακελο results/stress_<ημερομηνια>/:
  stress_networks.csv   οι δεικτες καθε ακεραιου δικτυου (CEF, CEF2, εκθεση, ATT)
  stress_scenarios.csv  καθε σεναριο επιθεσης, καθε δικτυο
  stress_summary.csv    μεσος ορος ανα δικτυο / επιθεση / k
  stress_vs_R0.csv      ζευγαρωτη συγκριση καθε σχεδιασμενου δικτυου με το R0
  stress_report.txt     τα βασικα νουμερα για το paper + συσχετιση CEF/CEF2 με την αντοχη
  stress_random.png, stress_targeted.png
"""
import csv
import math
import multiprocessing
import os
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import stress_core as S

# =========================  ΡΥΘΜΙΣΕΙΣ  =========================
RESULTS_DIR = HERE / "results"   # εδω ψαχνει για τα best_solutions_v8.json (και σε υποφακελους)
POLICIES = ["rl"]                # ποιανου μεθοδου τα δικτυα (το paper: rl)
P_LEVELS = [0.05, 0.10, 0.15, 0.20]          # ποια επιπεδα προυπολογισμου
K_LIST = list(range(1, 11))      # ποσες συνδεσεις κλεινουν (1..10, οπως στο Iliopoulou et al.)
N_RANDOM = 100                   # τυχαια σεναρια ανα k (το Iliopoulou et al. εχει 300· 100 αρκουν)
SCENARIO_SEED = 2025             # για να ειναι τα σεναρια ιδια σε καθε τρεξιμο
WORKERS = 8                   # ποσες διεργασιες ταυτοχρονα (None = μισοι λογικοι πυρηνες)
# ================================================================


def _base(net):
    return S.job_base(net)


def _attack(args):
    return S.job_attack(*args)


def _write(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (float(v) if hasattr(v, "item") else v) for k, v in r.items() if k in fields})


def _rank(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = _rank(x), _rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else float("nan")


def plots(summary, groups, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"R0": "#52514e"}
    PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    STY = [("o", "-"), ("s", "--"), ("^", ":"), ("D", "-.")]
    for attack in ("random", "targeted"):
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), facecolor="#fcfcfb")
        for ax, (metric, lab) in zip(axes, [("served_pct", "Εξυπηρετούμενη ζήτηση (%)"),
                                             ("E", "Αποδοτικότητα δικτύου E")]):
            ax.set_facecolor("#fcfcfb")
            for gi, (g, names) in enumerate(groups.items()):
                ys_by_k = {}
                for k in K_LIST:
                    vals = [s[metric + "_mean"] for s in summary
                            if s["network"] in names and s["attack"] == attack and s["k"] == k]
                    if vals:
                        ys_by_k[k] = (st.mean(vals), min(vals), max(vals))
                if not ys_by_k:
                    continue
                ks = sorted(ys_by_k)
                m = [ys_by_k[k][0] for k in ks]
                c = COL.get(g, PAL[(gi - 1) % len(PAL)])
                mk, ls = ("x", "-") if g == "R0" else STY[(gi - 1) % len(STY)]
                if g != "R0" and len(names) > 1:
                    ax.fill_between(ks, [ys_by_k[k][1] for k in ks], [ys_by_k[k][2] for k in ks],
                                    color=c, alpha=0.15, linewidth=0)
                ax.plot(ks, m, color=c, marker=mk, linestyle=ls, linewidth=2, markersize=6,
                        label=f"{g} (n={len(names)})")
            ax.set_xlabel("Κλειστές συνδέσεις k", fontsize=9, color="#52514e")
            ax.set_title(lab, fontsize=10, loc="left")
            ax.set_xticks(K_LIST)
            ax.grid(axis="y", color="#e4e3df", linewidth=0.7)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.95))
        title = "τυχαίες" if attack == "random" else "στοχευμένες (PBC)"
        fig.suptitle(f"Τεστ αντοχής: {title} επιθέσεις · σκιά = εύρος στα seeds", fontsize=10.5, y=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.savefig(out_dir / f"stress_{attack}.png", dpi=200, bbox_inches="tight", facecolor="#fcfcfb")
        plt.close(fig)


def main():
    nets = S.find_networks(RESULTS_DIR, POLICIES, P_LEVELS)
    if len(nets) <= 1:
        print("Δεν βρεθηκαν δικτυα. Ελεγξε το RESULTS_DIR:", RESULTS_DIR)
        return
    out_dir = Path(RESULTS_DIR) / f"stress_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = WORKERS or max(1, (os.cpu_count() or 2) // 2)
    print(f"Δικτυα: {len(nets)} ({', '.join(n['name'] for n in nets)})")
    print(f"Ταυτοχρονες διεργασιες: {workers} | φακελος: {out_dir}")

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        # 1. ακεραια δικτυα
        base = {name: (res, rank) for name, res, rank in ex.map(_base, nets)}
        net_rows = []
        for n in nets:
            res = base[n["name"]][0]
            net_rows.append({"network": n["name"], "policy": n["policy"], "seed": n["seed"], "p": n["p"],
                             "routes": len(n["routes"]), **{k: res[k] for k in
                             ("served_pct", "att", "E", "CEF", "CEF2", "exposure_pct")}})
        _write(out_dir / "stress_networks.csv", net_rows)
        print("Ακεραια δικτυα: OK")

        # 2. σεναρια
        scen = S.random_scenarios(K_LIST, N_RANDOM, SCENARIO_SEED)
        tasks = [(n["name"], n["routes"], "random", k, i, [list(l) for l in links])
                 for n in nets for (k, i, links) in scen]
        for n in nets:
            rank = base[n["name"]][1]
            for k in K_LIST:
                tasks.append((n["name"], n["routes"], "targeted", k, 0, rank[:k]))
        print(f"Σεναρια επιθεσης: {len(tasks)}")
        t0 = time.time()
        rows = []
        for i, r in enumerate(ex.map(_attack, tasks, chunksize=8), 1):
            rows.append(r)
            if i in (50, 200) or i % 1000 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"  {i}/{len(tasks)} | {el / 60:.1f} λεπτα | εκτιμηση για το υπολοιπο: "
                      f"{el / i * (len(tasks) - i) / 60:.0f} λεπτα")
    _write(out_dir / "stress_scenarios.csv", rows)

    # 3. συνοψη
    summary = []
    for n in nets:
        for attack in ("random", "targeted"):
            for k in K_LIST:
                rr = [r for r in rows if r["network"] == n["name"] and r["attack"] == attack and r["k"] == k]
                if not rr:
                    continue
                sv = [float(r["served_pct"]) for r in rr]
                ee = [float(r["E"]) for r in rr]
                summary.append({"network": n["name"], "policy": n["policy"], "seed": n["seed"], "p": n["p"],
                                "attack": attack, "k": k, "n": len(rr),
                                "served_pct_mean": st.mean(sv), "served_pct_sd": st.stdev(sv) if len(sv) > 1 else 0.0,
                                "E_mean": st.mean(ee)})
    _write(out_dir / "stress_summary.csv", summary)

    # 4. ζευγαρωτα με το R0
    by = {(r["network"], r["attack"], r["k"], r["scenario"]): r for r in rows}
    vs = []
    for n in nets[1:]:
        for attack in ("random", "targeted"):
            for k in K_LIST:
                diffs, rel, wins = [], [], 0
                for (nm, a, kk, sc), r in by.items():
                    if nm != n["name"] or a != attack or kk != k:
                        continue
                    b = by.get(("R0", a, kk, sc))
                    if b is None:
                        continue
                    d = float(r["served_pct"]) - float(b["served_pct"])
                    diffs.append(d)
                    rel.append(100.0 * d / max(float(b["served_pct"]), 1e-9))
                    wins += d > 1e-9
                if diffs:
                    vs.append({"network": n["name"], "policy": n["policy"], "seed": n["seed"], "p": n["p"],
                               "attack": attack, "k": k, "d_served_pp": st.mean(diffs),
                               "d_served_rel_pct": st.mean(rel), "share_scenarios_better": wins / len(diffs)})
    _write(out_dir / "stress_vs_R0.csv", vs)

    # 5. αναφορα
    groups = {"R0": ["R0"]}
    for n in nets[1:]:
        groups.setdefault(f"{n['policy']} p={int(round(n['p'] * 100))}%", []).append(n["name"])
    lines = ["ΤΕΣΤ ΑΝΤΟΧΗΣ (πρωτοκολλο Iliopoulou et al., 2025)",
             f"Τυχαια σεναρια ανα k: {N_RANDOM} (ιδια για ολα τα δικτυα) · k = {K_LIST[0]}..{K_LIST[-1]}", ""]
    for attack in ("random", "targeted"):
        lines.append(f"=== {'Τυχαιες' if attack == 'random' else 'Στοχευμενες (PBC)'} επιθεσεις: "
                     f"εξυπηρετουμενη ζητηση %, μεσος ορος ομαδας ===")
        lines.append("k    " + "".join(f"{g:>18}" for g in groups))
        for k in K_LIST:
            vals = []
            for g, names in groups.items():
                v = [s["served_pct_mean"] for s in summary if s["network"] in names and s["attack"] == attack and s["k"] == k]
                vals.append(f"{st.mean(v):>18.1f}" if v else f"{'-':>18}")
            lines.append(f"{k:<5}" + "".join(vals))
        for g, names in list(groups.items())[1:]:
            rel = [v["d_served_rel_pct"] for v in vs if v["network"] in names and v["attack"] == attack]
            if rel:
                bestk = max(K_LIST, key=lambda k: st.mean([v["d_served_rel_pct"] for v in vs
                            if v["network"] in names and v["attack"] == attack and v["k"] == k] or [0]))
                bk = st.mean([v["d_served_rel_pct"] for v in vs if v["network"] in names
                              and v["attack"] == attack and v["k"] == bestk])
                lines.append(f"  {g}: εως {bk:+.1f}% περισσοτεροι επιβατες απο το R0 (στο k={bestk}) · "
                             f"μεσος ορος σε ολα τα k {st.mean(rel):+.1f}%")
        lines.append("")
    # συσχετιση δεικτων (ακεραιο δικτυο) με αντοχη
    lines.append("=== Ποιος δεικτης προβλεπει καλυτερα την αντοχη; (Spearman, σε ολα τα δικτυα) ===")
    for attack in ("random", "targeted"):
        res_m = [st.mean([s["served_pct_mean"] for s in summary if s["network"] == n["name"] and s["attack"] == attack])
                 for n in nets]
        for key in ("CEF", "CEF2", "exposure_pct"):
            x = [float(r[key]) for r in net_rows]
            lines.append(f"  {attack:<9} αντοχη ~ {key:<13} rho = {spearman(x, res_m):+.2f}")
    lines.append("  (η εκθεση μετραει ανοδα το κακο, αρα αναμενεται αρνητικο rho)")
    (out_dir / "stress_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    plots(summary, groups, out_dir)
    print("\nΤΕΣΤ ΑΝΤΟΧΗΣ: ΤΕΛΟΣ ->", out_dir)


if __name__ == "__main__":
    main()
