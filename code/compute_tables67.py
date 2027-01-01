# -*- coding: utf-8 -*-
"""Reproduce Tables 6 and 7 and Figure 8 from saved design results.

Usage:
    cd code
    cp ../data/* .
    python compute_tables67.py --results ..

Outputs (in the working directory):
    spatial_exposure.csv     Table 6: spatial distribution of exposure by OD category
    sensitivity_theta.csv    Table 7: sensitivity of CEF2 and exposure to theta
    figure8_spatial_exposure.eps / .pdf / .png   Figure 8

No network design or RL training is performed. The script loads the saved
best_solutions_v8.json for each (seed, p) and recomputes the indicators.
"""
import argparse
import copy
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import v8 as v8_mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_initial_routes():
    """Load the Rivera network and return R0 routes + network data."""
    data_files = ["RiveraTravel.txt", "RiveraDemand.txt", "Rivera_coords.txt"]
    for f in data_files:
        if not os.path.exists(f):
            alt = os.path.join(HERE, "..", "data", f)
            if os.path.exists(alt):
                import shutil
                shutil.copy2(alt, f)
    TT_dict, TD_dict, TT, TD = v8_mod.load_rivera()
    routes = v8_mod.ensure_initial_dun0(
        copy.deepcopy(v8_mod.RIVERA_ROUTES_ART7_SEED_1BASED),
        TT_dict, TD_dict, TT
    )
    return routes, TT_dict, TD_dict, TT, TD


def _find_networks(results_dir):
    """Find all RL best_solutions_v8.json files under results_dir."""
    results_dir = Path(results_dir)
    nets = []
    for js in sorted(results_dir.rglob("best_solutions_v8.json")):
        with open(js, "r") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            continue
        policy = data.get("policy", "")
        if policy != "rl":
            continue
        seed = data.get("seed", 0)
        for level in data.get("levels", []):
            p = level.get("p", 0)
            routes = level.get("best_routes", level.get("routes", []))
            if routes:
                nets.append({"seed": seed, "p": p, "routes": routes})
    return nets


def compute_spatial_exposure(routes, TT_dict, TD_dict, TT, coords_file="Rivera_coords.txt"):
    """Compute per-node and per-OD-category exposure (Table 6)."""
    v8_mod.ATTACK_EVAL_CACHE.clear()
    v8_mod.NODE_SCORE_CACHE.clear()
    routeset_key = v8_mod.canonical_routeset(routes)

    # Run full evaluation to populate NODE_SCORE_CACHE
    v8_mod.evaluateattacks_ext(routes, TT_dict, TD_dict, TT)

    node_exp, node_def, node_dem = v8_mod.NODE_SCORE_CACHE.get(routeset_key, ({}, {}, {}))
    totalpas = sum(sum(v.values()) for v in TD_dict.values())

    # Per-node exposure ratio
    node_exposure_ratio = {}
    for n in node_dem:
        if node_dem[n] > 0:
            node_exposure_ratio[n] = node_exp.get(n, 0) / node_dem[n]
        else:
            node_exposure_ratio[n] = 0.0

    # OD categories: intra-core vs peripheral
    # Core = nodes served by >=3 routes
    route_coverage = Counter()
    for r in routes:
        for n in set(r):
            route_coverage[n] += 1
    core_nodes = {n for n, c in route_coverage.items() if c >= 3}

    categories = {"core-core": 0.0, "core-periph": 0.0, "periph-periph": 0.0}
    cat_total = {"core-core": 0.0, "core-periph": 0.0, "periph-periph": 0.0}

    for ori in TD_dict:
        for dst, dem in TD_dict[ori].items():
            o_core = ori in core_nodes
            d_core = dst in core_nodes
            if o_core and d_core:
                cat = "core-core"
            elif o_core or d_core:
                cat = "core-periph"
            else:
                cat = "periph-periph"
            cat_total[cat] += dem

    # Recompute per-category exposure
    v8_mod.ATTACK_EVAL_CACHE.clear()
    # We need to re-evaluate to get per-OD exposure
    routeset = copy.deepcopy([list(t) for t in set(tuple(x) for x in routes)])
    routeset = [[i for i in r if i != -1] for r in routeset]

    trstops = {}
    for id1, r1 in enumerate(routeset):
        trstops[id1] = {}
        for id2, r2 in enumerate(routeset):
            trstops[id1][id2] = list(set(r1).intersection(r2)) if r2 != r1 else []

    cat_exposed = {"core-core": 0.0, "core-periph": 0.0, "periph-periph": 0.0}
    seenpairs = set()
    tt_matrix = TT

    if v8_mod.FAST_EVAL:
        from seekallpaths_fast import seekpathfr_fast, build_posmap
        TTl = v8_mod._fast_tt_list(tt_matrix)
        posmap = build_posmap(routeset)

    for ori in TD_dict:
        for dst, dem in TD_dict[ori].items():
            pair = (ori, dst)
            if pair in seenpairs:
                continue

            if v8_mod.FAST_EVAL:
                sp = v8_mod._fast_sp(TT_dict, ori, dst)
                paths = seekpathfr_fast(0, ori, dst, routeset, TTl, trstops, sp, 0, posmap)
            else:
                from seekallpaths import seekpathfr
                sp = v8_mod.shortestPath(TT_dict, ori, dst)
                paths = seekpathfr(0, ori, dst, routeset, tt_matrix, trstops, sp, 0)

            o_core = ori in core_nodes
            d_core = dst in core_nodes
            if o_core and d_core:
                cat = "core-core"
            elif o_core or d_core:
                cat = "core-periph"
            else:
                cat = "periph-periph"

            if paths and paths[0][0] < 1e7:
                t_best = paths[0][0]
                acceptable = [a for a in paths
                              if a[0] < 1e7 and a[0] <= (1.0 + v8_mod.CEF_THETA) * t_best]
                allp = set(tuple(a[1]) for a in acceptable)
                if len(allp) <= 1:
                    cat_exposed[cat] += dem
            else:
                cat_exposed[cat] += dem

            seenpairs.add(pair)

    # Gini coefficient of node exposure
    vals = sorted(node_exposure_ratio.values())
    n = len(vals)
    if n > 0 and sum(vals) > 0:
        gini = sum((2 * i - n - 1) * v for i, v in enumerate(vals, 1)) / (n * sum(vals))
    else:
        gini = 0.0

    return {
        "node_exposure_ratio": node_exposure_ratio,
        "categories": {cat: {"exposed_demand": cat_exposed[cat],
                             "total_demand": cat_total[cat],
                             "exposure_pct": 100.0 * cat_exposed[cat] / cat_total[cat] if cat_total[cat] > 0 else 0.0}
                       for cat in categories},
        "gini": gini,
        "core_nodes": sorted(core_nodes),
    }


def compute_sensitivity(routes, TT_dict, TD_dict, TT, thetas=(0.25, 0.50, 0.75)):
    """Compute CEF2 and exposure for different theta values (Table 7)."""
    results = []
    original_theta = v8_mod.CEF_THETA
    for theta in thetas:
        v8_mod.CEF_THETA = theta
        v8_mod.ATTACK_EVAL_CACHE.clear()
        v8_mod.NODE_SCORE_CACHE.clear()
        _, _, _, dun, att, cef, cef2, exp_pct = v8_mod.evaluateattacks_ext(
            routes, TT_dict, TD_dict, TT)
        results.append({"theta": theta, "CEF": cef, "CEF2": cef2,
                         "exposure_pct": exp_pct, "ATT": att})
    v8_mod.CEF_THETA = original_theta
    v8_mod.ATTACK_EVAL_CACHE.clear()
    v8_mod.NODE_SCORE_CACHE.clear()
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compute Tables 6-7 and Figure 8")
    parser.add_argument("--results", default="..", help="Root directory with v8_parallel_batch_* folders")
    parser.add_argument("--outdir", default=".", help="Output directory for CSV and figures")
    args = parser.parse_args()

    print("Loading Rivera network...")
    R0_routes, TT_dict, TD_dict, TT, TD = _get_initial_routes()

    # Find all RL networks
    nets = _find_networks(args.results)
    print(f"Found {len(nets)} RL networks")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # --- Table 6: Spatial exposure ---
    print("\n=== Table 6: Spatial distribution of exposure ===")
    rows6 = []
    # R0
    se = compute_spatial_exposure(R0_routes, TT_dict, TD_dict, TT)
    for cat, vals in se["categories"].items():
        rows6.append({"network": "R0", "seed": 0, "p": 0.0, "category": cat,
                       "exposed_demand": vals["exposed_demand"],
                       "total_demand": vals["total_demand"],
                       "exposure_pct": vals["exposure_pct"]})
    rows6.append({"network": "R0", "seed": 0, "p": 0.0, "category": "gini",
                   "exposed_demand": "", "total_demand": "", "exposure_pct": se["gini"]})
    print(f"  R0: Gini = {se['gini']:.3f}")
    for cat, vals in se["categories"].items():
        print(f"    {cat}: {vals['exposure_pct']:.1f}%")

    for n in nets:
        label = f"rl_seed{n['seed']}_p{int(round(n['p']*100)):02d}"
        se = compute_spatial_exposure(n["routes"], TT_dict, TD_dict, TT)
        for cat, vals in se["categories"].items():
            rows6.append({"network": label, "seed": n["seed"], "p": n["p"], "category": cat,
                           "exposed_demand": vals["exposed_demand"],
                           "total_demand": vals["total_demand"],
                           "exposure_pct": vals["exposure_pct"]})
        rows6.append({"network": label, "seed": n["seed"], "p": n["p"], "category": "gini",
                       "exposed_demand": "", "total_demand": "", "exposure_pct": se["gini"]})

    with open(outdir / "spatial_exposure.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["network", "seed", "p", "category",
                                           "exposed_demand", "total_demand", "exposure_pct"])
        w.writeheader()
        w.writerows(rows6)
    print(f"  -> {outdir / 'spatial_exposure.csv'}")

    # --- Table 7: Sensitivity to theta ---
    print("\n=== Table 7: Sensitivity to theta ===")
    rows7 = []
    thetas = [0.25, 0.50, 0.75]

    # R0
    sens = compute_sensitivity(R0_routes, TT_dict, TD_dict, TT, thetas)
    for s in sens:
        rows7.append({"network": "R0", "seed": 0, "p": 0.0, **s})
        print(f"  R0 theta={s['theta']}: CEF2={s['CEF2']:.3f}, exposure={s['exposure_pct']:.1f}%")

    for n in nets:
        label = f"rl_seed{n['seed']}_p{int(round(n['p']*100)):02d}"
        sens = compute_sensitivity(n["routes"], TT_dict, TD_dict, TT, thetas)
        for s in sens:
            rows7.append({"network": label, "seed": n["seed"], "p": n["p"], **s})

    with open(outdir / "sensitivity_theta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["network", "seed", "p", "theta",
                                           "CEF", "CEF2", "exposure_pct", "ATT"])
        w.writeheader()
        w.writerows(rows7)
    print(f"  -> {outdir / 'sensitivity_theta.csv'}")

    # --- Figure 8: Spatial exposure map ---
    print("\n=== Figure 8: Spatial exposure ===")
    try:
        _plot_figure8(R0_routes, nets, TT_dict, TD_dict, TT, outdir)
    except Exception as e:
        print(f"  Figure 8 skipped: {e}")

    print("\nDone.")


def _plot_figure8(R0_routes, nets, TT_dict, TD_dict, TT, outdir,
                  coords_file="Rivera_coords.txt"):
    """Plot spatial exposure heatmap (Figure 8)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["pdf.fonttype"] = 42

    if not os.path.exists(coords_file):
        alt = os.path.join(HERE, "..", "data", coords_file)
        if os.path.exists(alt):
            coords_file = alt

    coords = {}
    with open(coords_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                nid = int(float(parts[0]))
                coords[nid] = (float(parts[2]), float(parts[1]))  # lon, lat

    # R0 exposure
    se_r0 = compute_spatial_exposure(R0_routes, TT_dict, TD_dict, TT)
    # Best p=20% seed (use first available at p=20%)
    nets_p20 = [n for n in nets if abs(n["p"] - 0.20) < 0.01]
    if nets_p20:
        se_rl = compute_spatial_exposure(nets_p20[0]["routes"], TT_dict, TD_dict, TT)
    else:
        se_rl = se_r0

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (se, title) in zip(axes, [(se_r0, "R₀"), (se_rl, "RL p=20%")]):
        xs = [coords[n][0] for n in sorted(coords)]
        ys = [coords[n][1] for n in sorted(coords)]
        vals = [se["node_exposure_ratio"].get(n, 0.0) for n in sorted(coords)]
        sc = ax.scatter(xs, ys, c=vals, cmap="RdYlGn_r", vmin=0, vmax=1,
                        s=40, edgecolors="gray", linewidths=0.5, zorder=5)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect("equal")
    fig.colorbar(sc, ax=axes, label="Node exposure ratio", shrink=0.8)
    fig.tight_layout()
    for ext in ("eps", "pdf", "png"):
        fig.savefig(outdir / f"figure8_spatial_exposure.{ext}",
                    dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> figure8_spatial_exposure.eps/pdf/png")


if __name__ == "__main__":
    main()
