# -*- coding: utf-8 -*-
"""Τεστ αντοχης: η λογικη. Το τρεχεις απο το stress_test.py (οχι απο εδω).

Ιδιο πρωτοκολλο με τους Iliopoulou, Makridis & Kouvelas (2025), SEPS 100:102228:
  - τυχαιες επιθεσεις: αφαιρεση k τυχαιων οδικων συνδεσεων (k = 1..10), πολλα σεναρια
  - στοχευμενες επιθεσεις: αφαιρεση των k συνδεσεων με τη μεγαλυτερη
    «επιβατικη ενδιαμεσοτητα» (passenger betweenness centrality, PBC)
  - δεικτες: εξυπηρετουμενη ζητηση (%) και σταθμισμενη αποδοτικοτητα δικτυου
    E = Σ d_w / r_w / Σ d_w (r_w = χρονος του καλυτερου μονοπατιου, 0 αν δεν εξυπηρετειται)

Υποθεση για το τι παθαινει μια γραμμη οταν κλεινει μια συνδεση: η γραμμη ΚΟΒΕΤΑΙ
στο σημειο αυτο και λειτουργει ως δυο κομματια (short-turn), οπως στην πραξη
(Liu & Zuo, 2019). Οι μετρησεις γινονται με ακριβως τον ιδιο υπολογισμο μονοπατιων
(seekallpaths, εως 2 μετεπιβιβασεις, +5' ανα μετεπιβιβαση) με τον σχεδιασμο.
"""
import copy
import json
import os
import random
import re
import sys
from collections import Counter
from operator import itemgetter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

_CTX = {}


def _ctx():
    """Φορτωνει μια φορα ανα διεργασια το δικτυο Rivera και τις συναρτησεις του v8."""
    if not _CTX:
        os.chdir(HERE)
        import matplotlib
        matplotlib.use("Agg")
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            import v8
        TT_dict, TD_dict, tt, _ = v8.load_rivera(travel_file="RiveraTravel.txt",
                                                  demand_file="RiveraDemand.txt", n_nodes=84)
        _CTX.update(v8=v8, TT_dict=TT_dict, TD_dict=TD_dict, tt=tt,
                    TTl=v8._fast_tt_list(tt),
                    links=sorted({tuple(sorted((a, b))) for a in TT_dict for b in TT_dict[a]}))
    return _CTX


# ----------------------------------------------------------------------------------------
def evaluate_detailed(routes):
    """Ιδιος υπολογισμος με το v8.evaluateattacks_ext, αλλα κραταει και τα στοιχεια ανα ζευγος OD.

    Επιστρεφει dict με: served_pct, att, E, CEF, CEF2, exposure_pct και
    per_od[(o, d)] = (εξυπηρετειται, χρονος, m_od, καλυτερο μονοπατι)."""
    c = _ctx()
    v8, TT_dict, TD_dict, TTl = c["v8"], c["TT_dict"], c["TD_dict"], c["TTl"]
    routeset = copy.deepcopy([list(t) for t in set(tuple(x) for x in routes)])
    routeset = [[i for i in r if i != -1] for r in routeset if len(r) >= 2]
    trstops = {}
    for id1, r1 in enumerate(routeset):
        trstops[id1] = {}
        for id2, r2 in enumerate(routeset):
            trstops[id1][id2] = list(set(r1).intersection(r2)) if r2 != r1 else []
    posmap = v8.build_posmap(routeset)
    total = served = att = eff = cef = cef2 = expo = 0.0
    per_od = {}
    for o in TD_dict:
        for d, w in TD_dict[o].items():
            total += w
            sp = v8._fast_sp(TT_dict, o, d)
            paths = v8.seekpathfr_fast(0, o, d, routeset, TTl, trstops, sp, 0, posmap)
            ok = bool(paths) and paths[0][2] <= 2 and paths[0][0] < 1e7
            if not (paths and paths[0][0] < 1e7):
                per_od[(o, d)] = (False, None, 0.0, None)
                continue
            t_best = paths[0][0]
            best_path = list(paths[0][1])
            if ok:
                served += w
                att += t_best * w
                eff += w / max(t_best, 1e-9)
            paths.sort(key=itemgetter(0, 2))
            t_best = paths[0][0]
            acc = [a for a in paths if a[0] < 1e7 and a[0] <= (1.0 + v8.CEF_THETA) * t_best]
            allp = set(tuple(a[1]) for a in acc)
            pe = [[(l[n], l[n + 1]) for n in range(len(l) - 1)] for l in allp]
            ec = Counter(x for L in pe for x in L)
            m = sum(sum(1 / ec[x] for x in p) / max(1, len(p)) for p in pe)
            cef += w * m
            cef2 += w * min(m, v8.CEF_CAP)
            if len(allp) <= 1:
                expo += w
            per_od[(o, d)] = (ok, t_best if ok else None, m, best_path)
    return {"served_pct": 100.0 * served / total,
            "att": att / served if served > 0 else float("nan"),
            "E": eff / total, "CEF": cef / total, "CEF2": cef2 / total,
            "exposure_pct": 100.0 * expo / total, "per_od": per_od}


def cut_routes(routes, removed_links):
    """Καθε γραμμη κοβεται σε κομματια εκει που περναει απο κλειστη συνδεση."""
    rm = set(removed_links)
    out = []
    for r in routes:
        seg = [r[0]]
        for a, b in zip(r[:-1], r[1:]):
            if tuple(sorted((a, b))) in rm:
                if len(seg) >= 2:
                    out.append(seg)
                seg = [b]
            else:
                seg.append(b)
        if len(seg) >= 2:
            out.append(seg)
    return out


def passenger_betweenness(per_od):
    """PBC ανα οδικη συνδεση: μεριδιο της ζητησης που το καλυτερο μονοπατι της περναει απο εκει."""
    c = _ctx()
    TD = c["TD_dict"]
    total = sum(sum(v.values()) for v in TD.values())
    pbc = Counter()
    for (o, d), (ok, _, _, path) in per_od.items():
        if ok and path:
            for a, b in set(tuple(sorted(e)) for e in zip(path[:-1], path[1:])):
                pbc[(a, b)] += TD[o][d] / total
    return pbc


def random_scenarios(k_list, n_per_k, seed):
    """Τα ΙΔΙΑ σεναρια για ολα τα δικτυα (ζευγαρωτη συγκριση)."""
    links = _ctx()["links"]
    rng = random.Random(seed)
    return [(k, i, tuple(rng.sample(links, k))) for k in k_list for i in range(n_per_k)]


# ----------------------------------------------------------------------------------------
def job_base(net):
    """Ακεραιο δικτυο: δεικτες + κατάταξη PBC για τις στοχευμενες επιθεσεις."""
    res = evaluate_detailed(net["routes"])
    pbc = passenger_betweenness(res["per_od"])
    res.pop("per_od")
    return net["name"], res, [list(l) for l, _ in pbc.most_common()]


def job_attack(name, routes, attack, k, idx, links):
    res = evaluate_detailed(cut_routes(routes, [tuple(l) for l in links]))
    res.pop("per_od")
    return {"network": name, "attack": attack, "k": k, "scenario": idx,
            "served_pct": res["served_pct"], "E": res["E"], "att": res["att"]}


# ----------------------------------------------------------------------------------------
_PAT = re.compile(r"v8_(rl_online|random_short|rl|random)_seed(\d+)")


def find_networks(results_dir, policies, p_levels, include_r0=True):
    """Βρισκει τα δικτυα στα best_solutions_v8.json μεσα στον φακελο αποτελεσματων."""
    nets, r0 = [], None
    for f in sorted(Path(results_dir).rglob("best_solutions_v8.json")):
        mm = _PAT.search(str(f.parent.name))
        if not mm:
            continue
        pol, seed = mm.group(1), int(mm.group(2))
        d = json.loads(f.read_text(encoding="utf-8"))
        if r0 is None:
            r0 = d["R0"]["routes"]
        if pol not in policies:
            continue
        for p in p_levels:
            key = f"{p:.2f}"
            if key in d["by_p"]:
                nets.append({"name": f"{pol}_seed{seed}_p{int(round(p * 100)):02d}", "policy": pol,
                             "seed": seed, "p": p, "routes": d["by_p"][key]["routes"]})
    # αν το ιδιο seed υπαρχει σε δυο φακελους, κραταμε τον τελευταιο
    uniq = {}
    for n in nets:
        uniq[n["name"]] = n
    nets = sorted(uniq.values(), key=lambda n: (n["policy"], n["p"], n["seed"]))
    if include_r0 and r0 is not None:
        nets = [{"name": "R0", "policy": "R0", "seed": 0, "p": 0.0, "routes": r0}] + nets
    return nets
