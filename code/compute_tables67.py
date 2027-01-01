# -*- coding: utf-8 -*-
"""Reproduce Tables 6 and 7 and Figure 8 from saved design results.

Usage:
    cd code
    cp ../data/* .
    python compute_tables67.py --results ..

Outputs (in the working directory):
    spatial_exposure.csv     Table 6: spatial distribution of exposure by distance zone
    sensitivity_theta.csv    Table 7: sensitivity of CEF2 and exposure to theta
    figure8_spatial_exposure.eps / .pdf / .png   Figure 8

No network design or RL training is performed. The script loads the saved
best_solutions_v8.json for each (seed, p) and recomputes the indicators.

Uses the verified reader from stress_core.find_networks() to locate networks.
"""
import argparse
import csv
import math
import os
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import stress_core as S

# Node 67 = city center of Rivera (reference point for distance zones)
CENTER_NODE = 67
# Distance zone boundaries in km
ZONE_INNER = 1.5   # 0 - 1.5 km
ZONE_MID = 3.0     # 1.5 - 3.0 km
# > 3.0 km = outer zone

# OD length categories (km)
OD_SHORT = 1.5
OD_MID = 3.0

# Expected: R0 + 8 seeds x 4 budget levels = 33 networks
EXPECTED_NETS = 33


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points in km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def load_coords(coords_file="Rivera_coords.txt"):
    """Load node coordinates as {node_id: (lat, lon)}."""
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
                coords[nid] = (float(parts[1]), float(parts[2]))  # lat, lon
    return coords


def node_distance_to_center(coords, center=CENTER_NODE):
    """Compute distance from each node to the center node in km."""
    clat, clon = coords[center]
    return {n: haversine_km(clat, clon, lat, lon)
            for n, (lat, lon) in coords.items()}


def zone_label(dist_km):
    """Assign a node to a distance zone."""
    if dist_km <= ZONE_INNER:
        return "inner"
    elif dist_km <= ZONE_MID:
        return "middle"
    else:
        return "outer"


def od_length_label(dist_km):
    """Classify OD pair by straight-line distance."""
    if dist_km <= OD_SHORT:
        return "short"
    elif dist_km <= OD_MID:
        return "medium"
    else:
        return "long"


def compute_spatial_exposure(routes, coords):
    """Compute Table 6: exposure by origin zone, OD category, and Gini.

    Uses evaluate_detailed from stress_core for exact evaluation.
    Exposure is counted per origin node (not both endpoints).
    Gini is weighted by origin demand.
    """
    c = S._ctx()
    TD_dict = c["TD_dict"]
    v8 = c["v8"]

    # Distance from center for each node
    dist_to_center = node_distance_to_center(coords)

    # OD straight-line distances
    od_dist = {}
    for o in TD_dict:
        for d in TD_dict[o]:
            olat, olon = coords.get(o, (0, 0))
            dlat, dlon = coords.get(d, (0, 0))
            od_dist[(o, d)] = haversine_km(olat, olon, dlat, dlon)

    # Evaluate network with fresh caches
    v8.ATTACK_EVAL_CACHE.clear()
    v8.NODE_SCORE_CACHE.clear()
    res = S.evaluate_detailed(routes)
    per_od = res.pop("per_od")

    # Per-origin exposure and demand
    origin_exposed = Counter()   # exposed demand by origin
    origin_total = Counter()     # total demand by origin

    for (o, d), (ok, t, m, path) in per_od.items():
        w = TD_dict[o].get(d, 0)
        if w <= 0:
            continue
        origin_total[o] += w
        if m <= 1.0 + 1e-9:  # single acceptable path
            origin_exposed[o] += w

    # Exposure ratio per origin
    origin_ratio = {}
    for n in origin_total:
        origin_ratio[n] = origin_exposed.get(n, 0) / origin_total[n] if origin_total[n] > 0 else 0.0

    # Distance zone categories for origins
    zone_exposed = Counter()
    zone_total = Counter()
    for o in origin_total:
        z = zone_label(dist_to_center.get(o, 999))
        zone_exposed[z] += origin_exposed.get(o, 0)
        zone_total[z] += origin_total[o]

    # OD category: origin zone x OD length x at least one end in inner zone
    cat_exposed = Counter()
    cat_total = Counter()
    for (o, d), (ok, t, m, path) in per_od.items():
        w = TD_dict[o].get(d, 0)
        if w <= 0:
            continue
        oz = zone_label(dist_to_center.get(o, 999))
        dz = zone_label(dist_to_center.get(d, 999))
        od_len = od_length_label(od_dist.get((o, d), 999))
        has_inner = (oz == "inner" or dz == "inner")
        cat = f"{oz}-origin_{od_len}_{('inner' if has_inner else 'no-inner')}"
        cat_total[cat] += w
        if m <= 1.0 + 1e-9:
            cat_exposed[cat] += w

    # Demand-weighted Gini of origin exposure ratio
    nodes = sorted(origin_total.keys())
    weights = [origin_total[n] for n in nodes]
    values = [origin_ratio.get(n, 0.0) for n in nodes]
    gini = _weighted_gini(values, weights)

    return {
        "zones": {z: {"exposed": zone_exposed.get(z, 0), "total": zone_total.get(z, 0),
                       "pct": 100.0 * zone_exposed.get(z, 0) / zone_total.get(z, 1) if zone_total.get(z, 0) > 0 else 0.0}
                  for z in ("inner", "middle", "outer")},
        "categories": {c: {"exposed": cat_exposed.get(c, 0), "total": cat_total.get(c, 0),
                            "pct": 100.0 * cat_exposed.get(c, 0) / cat_total.get(c, 1) if cat_total.get(c, 0) > 0 else 0.0}
                       for c in sorted(cat_total.keys())},
        "gini": gini,
        "exposure_pct": res["exposure_pct"],
        "origin_ratio": origin_ratio,
    }


def _weighted_gini(values, weights):
    """Weighted Gini coefficient."""
    n = len(values)
    if n == 0 or sum(weights) == 0:
        return 0.0
    pairs = sorted(zip(values, weights))
    cum_w = 0.0
    cum_vw = 0.0
    total_w = sum(w for _, w in pairs)
    total_vw = sum(v * w for v, w in pairs)
    if total_vw == 0:
        return 0.0
    B = 0.0
    for v, w in pairs:
        cum_w += w
        cum_vw += v * w
        B += w * (2 * cum_vw - v * w) / (total_vw * total_w)
    return 1.0 - B


def compute_sensitivity(routes, thetas=(0.25, 0.50, 0.75)):
    """Compute CEF2 and exposure for different theta values (Table 7)."""
    c = S._ctx()
    v8 = c["v8"]
    TT_dict, TD_dict, tt = c["TT_dict"], c["TD_dict"], c["tt"]

    results = []
    original_theta = v8.CEF_THETA
    for theta in thetas:
        v8.CEF_THETA = theta
        v8.ATTACK_EVAL_CACHE.clear()
        v8.NODE_SCORE_CACHE.clear()
        _, _, _, dun, att, cef, cef2, exp_pct = v8.evaluateattacks_ext(
            routes, TT_dict, TD_dict, tt)
        results.append({"theta": theta, "CEF": cef, "CEF2": cef2,
                         "exposure_pct": exp_pct, "ATT": att})
    v8.CEF_THETA = original_theta
    v8.ATTACK_EVAL_CACHE.clear()
    v8.NODE_SCORE_CACHE.clear()
    return results


def main():
    parser = argparse.ArgumentParser(description="Compute Tables 6-7 and Figure 8")
    parser.add_argument("--results", default="..",
                        help="Root directory with v8_parallel_batch_* folders")
    parser.add_argument("--outdir", default=".", help="Output directory")
    args = parser.parse_args()

    coords = load_coords()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Use the verified reader from stress_core
    nets = S.find_networks(args.results, ["rl"], [0.05, 0.10, 0.15, 0.20],
                           include_r0=True)
    print(f"Networks found: {len(nets)}")
    if len(nets) != EXPECTED_NETS:
        print(f"ERROR: expected {EXPECTED_NETS} networks, found {len(nets)}.")
        print("Names:", [n["name"] for n in nets])
        sys.exit(1)

    # --- Table 6: Spatial exposure ---
    print("\n=== Table 6: Spatial distribution of exposure ===")
    rows6 = []
    for n in nets:
        se = compute_spatial_exposure(n["routes"], coords)
        for z in ("inner", "middle", "outer"):
            rows6.append({"network": n["name"], "seed": n["seed"], "p": n["p"],
                           "zone": z, "exposed_demand": se["zones"][z]["exposed"],
                           "total_demand": se["zones"][z]["total"],
                           "exposure_pct": se["zones"][z]["pct"]})
        for cat, vals in sorted(se["categories"].items()):
            rows6.append({"network": n["name"], "seed": n["seed"], "p": n["p"],
                           "zone": cat, "exposed_demand": vals["exposed"],
                           "total_demand": vals["total"],
                           "exposure_pct": vals["pct"]})
        rows6.append({"network": n["name"], "seed": n["seed"], "p": n["p"],
                       "zone": "gini", "exposed_demand": "", "total_demand": "",
                       "exposure_pct": se["gini"]})
        if n["name"] == "R0":
            print(f"  R0: exposure={se['exposure_pct']:.1f}%, Gini={se['gini']:.2f}")
            for z in ("inner", "middle", "outer"):
                print(f"    {z}: {se['zones'][z]['pct']:.1f}%")

    # Group means
    print("\n  Group means (Gini):")
    for p in [0.0, 0.05, 0.10, 0.15, 0.20]:
        ginis = [float(r["exposure_pct"]) for r in rows6
                 if r["zone"] == "gini" and abs(float(r["p"]) - p) < 0.001]
        if ginis:
            label = "R0" if p == 0.0 else f"p={int(p*100)}%"
            print(f"    {label}: {st.mean(ginis):.2f}")

    with open(outdir / "spatial_exposure.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["network", "seed", "p", "zone",
                                           "exposed_demand", "total_demand",
                                           "exposure_pct"])
        w.writeheader()
        w.writerows(rows6)
    print(f"  -> {outdir / 'spatial_exposure.csv'}")

    # --- Table 7: Sensitivity to theta ---
    print("\n=== Table 7: Sensitivity to theta ===")
    rows7 = []
    thetas = [0.25, 0.50, 0.75]

    for n in nets:
        sens = compute_sensitivity(n["routes"], thetas)
        for s in sens:
            rows7.append({"network": n["name"], "seed": n["seed"], "p": n["p"], **s})
        if n["name"] == "R0":
            for s in sens:
                print(f"  R0 theta={s['theta']}: CEF2={s['CEF2']:.3f}, "
                      f"exposure={s['exposure_pct']:.1f}%")

    # Group means
    print("\n  Group means (theta=0.50):")
    for p in [0.0, 0.05, 0.10, 0.15, 0.20]:
        vals = [r for r in rows7 if abs(r["theta"] - 0.50) < 0.01
                and abs(float(r["p"]) - p) < 0.001]
        if vals:
            label = "R0" if p == 0.0 else f"p={int(p*100)}%"
            print(f"    {label}: CEF2={st.mean([v['CEF2'] for v in vals]):.3f}, "
                  f"exposure={st.mean([v['exposure_pct'] for v in vals]):.1f}%")

    # Verify against known values (theta=0.50 should match Key results table)
    print("\n  Verification (theta=0.50 vs Key results):")
    expected = {0.0: (1.183, 68.1), 0.05: (1.469, 36.6), 0.10: (1.552, 32.0),
                0.15: (1.588, 30.4), 0.20: (1.634, 27.5)}
    ok = True
    for p, (exp_cef2, exp_expo) in expected.items():
        vals = [r for r in rows7 if abs(r["theta"] - 0.50) < 0.01
                and abs(float(r["p"]) - p) < 0.001]
        if vals:
            got_cef2 = round(st.mean([v["CEF2"] for v in vals]), 3)
            got_expo = round(st.mean([v["exposure_pct"] for v in vals]), 1)
            match_c = "OK" if got_cef2 == exp_cef2 else "MISMATCH"
            match_e = "OK" if got_expo == exp_expo else "MISMATCH"
            label = "R0" if p == 0.0 else f"p={int(p*100)}%"
            print(f"    {label}: CEF2 {got_cef2} vs {exp_cef2} [{match_c}], "
                  f"exposure {got_expo} vs {exp_expo} [{match_e}]")
            if match_c == "MISMATCH" or match_e == "MISMATCH":
                ok = False
    if ok:
        print("  All theta=0.50 values match the Key results table.")
    else:
        print("  WARNING: Some values do not match — investigate before publishing.")

    with open(outdir / "sensitivity_theta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["network", "seed", "p", "theta",
                                           "CEF", "CEF2", "exposure_pct", "ATT"])
        w.writeheader()
        w.writerows(rows7)
    print(f"  -> {outdir / 'sensitivity_theta.csv'}")

    # --- Figure 8: Spatial exposure (5 panels) ---
    print("\n=== Figure 8: Spatial exposure ===")
    try:
        _plot_figure8(nets, coords, outdir)
    except Exception as e:
        print(f"  Figure 8 skipped: {e}")
        import traceback
        traceback.print_exc()

    print(f"\nDone. {len(nets)} networks, {len(rows7)} theta evaluations.")


def _plot_figure8(nets, coords, outdir):
    """Plot spatial exposure heatmap: 5 panels (R0, 5%, 10%, 15%, 20%)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["pdf.fonttype"] = 42

    panels = []  # (label, networks_or_routes)
    r0 = [n for n in nets if n["name"] == "R0"]
    if r0:
        panels.append(("R₀", [r0[0]]))
    for p in [0.05, 0.10, 0.15, 0.20]:
        group = [n for n in nets if abs(n["p"] - p) < 0.001 and n["name"] != "R0"]
        if group:
            panels.append((f"p = {int(p*100)}%", group))

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.5), constrained_layout=True)

    vmin, vmax = 0.0, 100.0  # common scale 0-100%
    sc = None
    for ax, (label, group) in zip(axes, panels):
        # Average exposure ratio across seeds for this budget level
        all_ratios = {}
        for n in group:
            se = compute_spatial_exposure(n["routes"], coords)
            for node, ratio in se["origin_ratio"].items():
                all_ratios.setdefault(node, []).append(ratio)
        avg_ratio = {n: 100.0 * st.mean(v) for n, v in all_ratios.items()}

        nodes = sorted(coords.keys())
        xs = [coords[n][1] for n in nodes]  # longitude
        ys = [coords[n][0] for n in nodes]  # latitude
        vals = [avg_ratio.get(n, 0.0) for n in nodes]

        sc = ax.scatter(xs, ys, c=vals, cmap="RdYlGn_r", vmin=vmin, vmax=vmax,
                        s=30, edgecolors="gray", linewidths=0.3, zorder=5)
        ax.set_title(label, fontsize=10)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        if ax != axes[0]:
            ax.set_yticklabels([])

    fig.text(0.99, 0.01, "Map data: OpenStreetMap contributors", fontsize=5,
             ha="right", va="bottom", color="gray")

    if sc is not None:
        cb = fig.colorbar(sc, ax=axes, label="Origin exposure (%)", shrink=0.85,
                          aspect=30, pad=0.02)
        cb.ax.tick_params(labelsize=7)

    for ext in ("eps", "pdf", "png"):
        fig.savefig(outdir / f"figure8_spatial_exposure.{ext}",
                    dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> figure8_spatial_exposure.eps/pdf/png (5 panels)")


if __name__ == "__main__":
    main()
