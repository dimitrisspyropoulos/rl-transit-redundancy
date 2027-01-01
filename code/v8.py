# -*- coding: utf-8 -*-
"""Σχεδιασμος δικτυου αστικων συγκοινωνιων με ενισχυτικη μαθηση - Rivera, Uruguay.

Συνολο ενεργειων: δομικες παρεμβασεις βασισμενες σε αναλυση δικτυων (SNA), μεγιστο μηκος γραμμης 18 κομβοι.

Ο πρακτορας (tabular Q-learning) αναδιατασσει το υπαρχον δικτυο R0 υπο δυο
σκληρους περιορισμους: ολη η ζητηση εξυπηρετειται (DUN = 0) και το λειτουργικο
κοστος δεν ξεπερνα τον προυπολογισμο B. Εκτελειται για τεσσερα επιπεδα
προυπολογισμου p με warm start: η λυση καθε επιπεδου ξεκινα απο τη λυση του
προηγουμενου.

Δυο σεναρια:
  S1_service   r = dCEF + dATT + dCEF2
  S2_energy    r = dCEF + dATT + dCEF2 + dE
Οι οροι κανονικοποιουνται ως προς το αρχικο δικτυο R0. Η ενεργεια μετραει μονο
στο S2· η διαφορα των δυο σεναριων ειναι ακριβως το trade-off λειτουργικοτητας
και βιωσιμοτητας.

Δεικτες:
  CEF       σταθμισμενος με τη ζητηση πλεονασμος διαδρομων, με εκπτωση για
            επικαλυψη· μονοπατι μετραει μονο αν ο χρονος του <= (1+theta)*t_best
  CEF2      ο ιδιος δεικτης με ανω οριο CEF_CAP = 2. Η δευτερη ανεξαρτητη
            διαδρομη προστατευει απο αστοχια μιας συνδεσης· η εκτη δεν
            προσθετει τιποτα απεναντι στο ιδιο συμβαν
  exposure  % ζητησης της οποιας το ζευγος OD διαθετει ΜΙΑ μονο αποδεκτη
            διαδρομη - το ακαλυπτο μερος του δικτυου

Αρχεια στον ιδιο φακελο: RiveraTravel.txt, RiveraDemand.txt, Rivera_coords.txt,
seekallpaths.py
"""
import math
import numpy as np
import random
import copy
import collections
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime
from collections import Counter
import matplotlib.pyplot as plt
from operator import itemgetter

try:
    import geopandas as gpd
    import contextily as ctx
    from shapely.geometry import Point, LineString
except Exception:
    gpd = None
    ctx = None
    Point = None
    LineString = None
from typing import Dict, List, Tuple, Optional

from seekallpaths import seekpathfr

# [FAST] Γρηγορη αξιολογηση με ΤΑΥΤΟΣΗΜΑ αποτελεσματα (βλ. seekallpaths_fast.py
# και check_fast_equivalence.py). Αν λειπει το αρχειο, τρεχει το αρχικο.
try:
    from seekallpaths_fast import seekpathfr_fast, build_posmap
    FAST_EVAL = True
except ImportError:
    FAST_EVAL = False
_FAST_TT_LIST = {}   # id(tt) -> (tt, tt.tolist())
_FAST_SP = {}        # id(TT_dict) -> (TT_dict, {(o, d): shortestPath})


def _fast_tt_list(tt_matrix):
    ent = _FAST_TT_LIST.get(id(tt_matrix))
    if ent is None or ent[0] is not tt_matrix:
        ent = (tt_matrix, tt_matrix.tolist() if hasattr(tt_matrix, "tolist") else tt_matrix)
        _FAST_TT_LIST[id(tt_matrix)] = ent
    return ent[1]


def _fast_sp(TT_dict, ori, dst):
    # Ο συντομοτερος δρομος στο οδικο δικτυο δεν εξαρταται απο τις γραμμες:
    # υπολογιζεται μια φορα ανα ζευγος αντι σε καθε αξιολογηση.
    ent = _FAST_SP.get(id(TT_dict))
    if ent is None or ent[0] is not TT_dict:
        ent = (TT_dict, {})
        _FAST_SP[id(TT_dict)] = ent
    sp = ent[1].get((ori, dst))
    if sp is None:
        sp = shortestPath(TT_dict, ori, dst)
        ent[1][(ori, dst)] = sp
    return sp

# ΕΛΕΓΧΟΣ: επιβεβαιωνει οτι φορτωθηκε το ΔΙΟΡΘΩΜΕΝΟ seekallpaths.
# Η εντολη `from seekallpaths import ...` ψαχνει ΠΑΝΤΑ αρχειο με ονομα
# ακριβως `seekallpaths.py`. Αν εχεις το διορθωμενο με αλλο ονομα
# (π.χ. seekallpaths.r2.py) ΔΕΝ φορτωνεται - φορτωνεται το παλιο.
def _check_seekallpaths():
    import inspect, seekallpaths as _sk
    try:
        _src = inspect.getsource(_sk.seekpathfr)
    except Exception:
        return
    if "sum(TT[" not in _src:
        print("=" * 78)
        print("*** ΠΡΟΣΟΧΗ: φορτωθηκε το ΠΑΛΙΟ, ΜΗ ΔΙΟΡΘΩΜΕΝΟ seekallpaths!")
        print(f"***       αρχειο: {getattr(_sk, '__file__', '?')}")
        print("***       Το διορθωμενο πρεπει να ονομαζεται ΑΚΡΙΒΩΣ  seekallpaths.py")
        print("***       (οχι seekallpaths.r2.py - το import δεν το βρισκει).")
        print("***       Τα αποτελεσματα θα εχουν τον ΜΗ διορθωμενο υπολογισμο χρονου.")
        print("=" * 78)
    else:
        print("seekallpaths: διορθωμενη εκδοση, ΟΚ")


_check_seekallpaths()

# ============================================================================
# [ΝΕΕΣ ΠΑΡΑΜΕΤΡΟΙ] Ολες οι υπολοιπες παραμετροι της μεθοδολογιας μενουν ιδιες.
# ============================================================================
# Κατωφλι αποδεκτου εναλλακτικου μονοπατιου για τον CEF:
#      δεκτο αν  χρονος <= (1 + CEF_THETA) * συντομοτερος χρονος.
#      Το §3.1.2 της διπλωματικης το δηλωνει ηδη· ο κωδικας δεν το ειχε.
CEF_THETA = 0.5

# Ποσα διαδοχικα βηματα χωρις βελτιωση πριν επιστρεψουμε στην καλυτερη λυση.
# Ανω οριο του περιορισμενου δεικτη CEF2. Με k = 2 ο στοχος γινεται
# «καθε ζευγος να εχει τουλαχιστον ΔΥΟ διαδρομες», που ειναι ακριβως η
# προστασια απεναντι στην αστοχια ΜΙΑΣ συνδεσης.
# Ετικετα του συνολου ενεργειων. Μπαινει στον φακελο και σε καθε αρχειο
# εξοδου, ωστε τα αποτελεσματα των δυο παραλλαγων να μη συγχεονται ποτε.
MODEL_TAG = "v8"

CEF_CAP = 2.0

# Μερος του προυπολογισμου που ΔΕΝ επιτρεπεται να δεσμευσει ο σχεδιασμος.
# Ειναι η εφεδρεια που ξοδευει ο πρακτορας αποκαταστασης οταν συμβει η ζημια:
# το δικτυο αντεχει την ακραια διαταραχη ΧΩΡΙΣ αυξηση του προυπολογισμου.
# [JOURNAL] Το paper δεν εχει σταδιο αποκαταστασης, αρα δεν παρακρατειται
# τιποτα: ο σχεδιασμος μπορει να δεσμευσει ολο το B = C0 * (1 + p).
BUDGET_RESERVE = 0.0

# [JOURNAL] Πολιτικη επιλογης ενεργειας. "rl" = ε-greedy Q-learning.
# "random" = τυχαια αναζητηση: ιδιες ενεργειες, ιδιοι περιορισμοι, ιδιος
# κανονας αποδοχης, ιδιος αριθμος βηματων, αλλα ενεργεια στην τυχη και
# καμια μαθηση. Οριζεται απο το CLI (--policy).
POLICY_MODE = "rl"

# Σχετικη ανοχη στον CEF2. Μεσα σε αυτη τη ζωνη δυο λυσεις θεωρουνται ισοδυναμες
# ως προς τον πλεονασμο και αποφασιζει ο χρονος διαδρομης.
CEF2_TOL = 0.005

# Ανωτατη επιτρεπομενη επιδεινωση του μεσου χρονου διαδρομης εναντι του
# υπαρχοντος δικτυου R0. Ειναι προτυπο εξυπηρετησης, οχι στοχος: μεσα σε αυτο
# το περιθωριο ο πρακτορας ειναι ελευθερος να ανταλλαξει χρονο με πλεονασμο,
# που ειναι ακριβως το ζητουμενο trade-off. Δεσμευοντας τον χρονο πιο σφιχτα -
# π.χ. απαιτωντας μονοτονη πτωση ως προς p - η ανταλλαγη απαγορευεται και η
# εκτεθειμενη ζητηση μενει σημαντικα υψηλοτερη.
ATT_TOLERANCE = 0.10

STAGNATION_LIMIT = 15


# Πληθος bins για τη διακριτοποιηση της κατασταστης ΣΧΕΤΙΚΑ με την R0.
STATE_BINS_ATT = 50
STATE_BINS_CEF = 20
STATE_BINS_COST = 20

# ============================================================================
# [v8] RL με στοχευμενες ενεργειες, καταστασεις που βοηθουν την αποφαση,
#      ανταμοιβη ιδια με τον στοχο (CEF2, CEF) και εκπαιδευση -> δοκιμη.
# ============================================================================
SCENARIO_NAME = "design"            # ενα σεναριο: σχεδιασμος με υψηλο CEF και CEF2
P_LIST = [0.05, 0.10, 0.15, 0.20]
TARGETS = ("exposed", "surplus", "random")   # πού εφαρμοζεται ο τελεστης
TRAIN_EPISODES = 4                  # επεισοδια εκπαιδευσης (ολη η αλυσιδα p απο το R0)
TRAIN_STEPS = 200                   # βηματα ανα p σε καθε επεισοδιο εκπαιδευσης
EPS_START = 0.30                    # ε στην αρχη της εκπαιδευσης
EPS_MIN = 0.05                      # ε στο τελος της εκπαιδευσης και σε ολη τη δοκιμη
GAMMA = 0.90
VERBOSE_STEPS = False               # True: μια γραμμη ανα βημα στο log
REJECT_PENALTY = -0.01              # κινηση που παραβιαζει DUN=0 ή τον προυπολογισμο
OPERATOR_RETRIES = 10               # [v8.1] ποσες φορες δοκιμαζει ο τελεστης (αλλη θεση/κομβο) πριν δηλωσει αποτυχια
V8_VERSION = "8.1"
NODE_SCORE_CACHE = {}               # routeset -> (εκτεθειμενη ζητηση, ελλειμμα, ζητηση) ανα κομβο

# ===================== Global caches for speed =====================
ROUTE_METRIC_CACHE: Dict[Tuple[int, ...], Tuple[float, float]] = {}
ATTACK_EVAL_CACHE: Dict[Tuple[Tuple[int, ...], ...], Tuple[float, float, float]] = {}
SOLUTION_EVAL_CACHE: Dict[Tuple, Tuple[float, float, float, float, float, Optional[float], Tuple]] = {}
INITIAL_FEASIBLE_ROUTESET_CACHE: Dict[str, List[List[int]]] = {}


def canonical_route(route: List[int]) -> Tuple[int, ...]:
    return tuple(int(x) for x in route if x != -1)


def canonical_routeset(routeset: List[List[int]]) -> Tuple[Tuple[int, ...], ...]:
    uniq = {canonical_route(r) for r in routeset if len(r) > 0}
    return tuple(sorted(uniq))


# ===================== 0. Rivera "bibliography-inspired" initial routeset =====
# NOTE:
# Rivera benchmark does not ship with an official published "best" routeset the way
# Mandl does. To operationalize paper [7] (resilience via redundancy), we seed a
# skeleton routeset: (i) a backbone through the dense core, (ii) coverage routes for
# peripheral clusters, and (iii) at least one redundancy/bridge corridor.

# Node IDs in the Rivera files are 1..84 and are kept 1-based throughout the file.
RIVERA_ROUTES_ART7_SEED_1BASED = [
    # Backbone through core (dense grid)
    [9, 12, 13, 15, 16, 14, 10, 8, 5, 4, 3],
    # East / NE coverage
    [32, 33, 34, 67, 68, 69, 64, 63, 62],
    # South axis
    [70, 73, 75, 76, 77, 78, 79, 84],
    # West connector into core
    [1, 2, 3, 7, 9],
    # Redundancy bridge corridor
    [23, 24, 27, 28, 29, 30, 31],
]

RIVERA_ROUTES_ART7_SEED = copy.deepcopy(RIVERA_ROUTES_ART7_SEED_1BASED)


# ===================== 1. Load network Rivera (TT, TD) ========================

def _infer_n_from_coords(coords_file: str) -> int:
    mx = 0
    with open(coords_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                node_id = int(float(parts[0]))
                mx = max(mx, node_id)
            except Exception:
                continue
    return mx


def load_rivera(
    travel_file: str = "RiveraTravel.txt",
    demand_file: str = "RiveraDemand.txt",
    coords_file: Optional[str] = "Rivera_coords.txt",
    n_nodes: Optional[int] = None,
) -> Tuple[Dict[int, Dict[int, float]], Dict[int, Dict[int, float]], np.ndarray, np.ndarray]:
    """
    RiveraTravel.txt is an edge list: from  to  time (1-based node ids).
    RiveraDemand.txt is an NxN matrix (space-separated floats).

    All returned structures follow the same 1-based logic:
      - TT, TD are (N+1)x(N+1) arrays with row/column 0 unused
      - TT_dict, TD_dict have keys 1..N
    """
    TD_raw = np.loadtxt(demand_file)
    # Rivera demand values are given as passengers per minute; convert
    # to total passengers over the 12-hour operating horizon.
    TD_raw = TD_raw * 12.0 * 60.0
    if n_nodes is not None:
        N = int(n_nodes)
        if TD_raw.shape[0] != N:
            N = TD_raw.shape[0]
    elif coords_file is not None:
        N = _infer_n_from_coords(coords_file)
        if TD_raw.shape[0] != N:
            N = TD_raw.shape[0]
    else:
        N = TD_raw.shape[0]

    TT = np.full((N + 1, N + 1), float("inf"), dtype=float)
    TD = np.zeros((N + 1, N + 1), dtype=float)

    for i in range(1, N + 1):
        TT[i, i] = 0.0

    for i in range(1, N + 1):
        for j in range(1, N + 1):
            TD[i, j] = float(TD_raw[i - 1, j - 1])

    with open(travel_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            a, b, t = line.split()
            i = int(float(a))
            j = int(float(b))
            if 1 <= i <= N and 1 <= j <= N:
                TT[i, j] = float(t)

    TT_dict: Dict[int, Dict[int, float]] = {}
    TD_dict: Dict[int, Dict[int, float]] = {}

    for i in range(1, N + 1):
        TT_dict[i] = {}
        TD_dict[i] = {}
        for j in range(1, N + 1):
            if i == j:
                continue
            if TT[i, j] != float("inf") and TT[i, j] != 0:
                TT_dict[i][j] = TT[i, j]
            if TD[i, j] > 0:
                TD_dict[i][j] = TD[i, j]

    return TT_dict, TD_dict, TT, TD


# ===================== 2. Helper: Shortest Path (Dijkstra-like) ===============

def shortestPath(graph: Dict[int, Dict[int, float]], start: int, end: int) -> Tuple[float, List[int]]:
    import heapq
    queue = [(0.0, start, [])]
    seen = set()
    while queue:
        cost, v, path = heapq.heappop(queue)
        if v in seen:
            continue
        path = path + [v]
        seen.add(v)
        if v == end:
            return cost, path
        for nxt, c in graph.get(v, {}).items():
            if nxt not in seen:
                heapq.heappush(queue, (cost + c, nxt, path))
    return float("inf"), []


def make_route_feasible(route, TT_dict, max_len=14):
    """Repair a route so every consecutive pair is a valid directed edge.
    If an edge is missing, we splice in the shortest path nodes (excluding the start node).
    If no path exists, we truncate at the last feasible node.
    """
    if not route or len(route) < 2:
        return route

    repaired = [route[0]]
    for k in range(1, len(route)):
        a = repaired[-1]
        b = route[k]
        if b in TT_dict.get(a, {}):
            repaired.append(b)
        else:
            cost, path = shortestPath(TT_dict, a, b)
            if not path or cost == float("inf"):
                break
            # splice path excluding the first node (a)
            for node in path[1:]:
                if node != repaired[-1]:
                    repaired.append(node)
        if len(repaired) >= max_len:
            repaired = repaired[:max_len]
            break

    # remove immediate duplicates
    cleaned = [repaired[0]]
    for n in repaired[1:]:
        if n != cleaned[-1]:
            cleaned.append(n)
    return cleaned


def make_routeset_feasible(routeset, TT_dict, max_len=14):
    return [make_route_feasible(r, TT_dict, max_len=max_len) for r in routeset]


# ===================== 3. Evaluate Attacks/Redundancy =========================


def evaluateattacks(routeset, TT_dict, TD_dict, tt_matrix):
    """ΣΥΜΒΑΤΟΤΗΤΑ: επιστρεφει ΑΚΡΙΒΩΣ τις 6 τιμες που επεστρεφε παντα.

    Τα disruption.py, recovery.py και what_if_*.py κανουν
        _, _, _, dun, att, cef = evaluateattacks(...)
    Αν αλλαζε ο αριθμος των τιμων, θα εσκαγαν ολα. Ο νεος δεικτης δινεται απο
    την evaluateattacks_ext."""
    d0, d1, d2, dun, att, cef, _cef2, _exp = evaluateattacks_ext(
        routeset, TT_dict, TD_dict, tt_matrix)
    return d0, d1, d2, dun, att, cef


def evaluateattacks_ext(routeset, TT_dict, TD_dict, tt_matrix):
    """Compute dun, att, CEF for a routeset using 1-based Rivera node ids."""
    routeset_key = canonical_routeset(routeset)
    cached = ATTACK_EVAL_CACHE.get(routeset_key)
    if cached is not None:
        dun, att, CEF_ave, CEF2_ave, exposure_pct = cached
        return 0.0, 0.0, 0.0, dun, att, CEF_ave, CEF2_ave, exposure_pct

    # Τα BC / WBC / EF / UEF υπολογιζονταν σε καθε κληση αλλα ΔΕΝ
    # επιστρεφονταν και δεν χρησιμοποιουνταν πουθενα. Αφαιρεθηκαν.
    # Τα αποτελεσματα ειναι ταυτοσημα· η αξιολογηση ~4% ταχυτερη.
    CEF = {}
    CEF2 = {}                 # περιορισμενος πλεονασμος
    exposure = 0.0            # ζητηση που εξαρταται απο ΜΙΑ διαδρομη
    node_exp = Counter()      # [v8] εκτεθειμενη ζητηση ανα κομβο (αρχη ή τελος του ζευγους)
    node_def = Counter()      # [v8] ελλειμμα πλεονασμου: ζητηση * (CEF_CAP - min(m, CEF_CAP))
    node_dem = Counter()      # [v8] συνολικη ζητηση ανα κομβο
    totalpas = sum(sum(v.values()) for v in TD_dict.values())

    n_nodes = len(tt_matrix) - 1
    for node in range(1, n_nodes + 1):
        CEF[node] = {}
        CEF2[node] = {}

    routeset = copy.deepcopy([list(t) for t in set(tuple(x) for x in routeset)])
    routeset = copy.deepcopy([[i for i in r if i != -1] for r in routeset])

    d0 = d1 = d2 = dun = att = 0.0

    trstops = {}
    for id1, r1 in enumerate(routeset):
        trstops[id1] = {}
        for id2, r2 in enumerate(routeset):
            trstops[id1][id2] = list(set(r1).intersection(r2)) if r2 != r1 else []

    seenpairs = set()

    if FAST_EVAL:                                   # [FAST]
        TTl = _fast_tt_list(tt_matrix)
        posmap = build_posmap(routeset)

    for ori in TD_dict:
        for (dst, _) in TD_dict[ori].items():
            pair = (ori, dst)
            if pair in seenpairs:
                continue

            doit = 0
            if FAST_EVAL:                           # [FAST]
                sp = _fast_sp(TT_dict, ori, dst)
                paths = seekpathfr_fast(0, ori, dst, routeset, TTl, trstops, sp, doit, posmap)
            else:
                sp = shortestPath(TT_dict, ori, dst)
                paths = seekpathfr(0, ori, dst, routeset, tt_matrix, trstops, sp, doit)

            # FIX: RiveraDemand.txt is NOT symmetric (TD[ori][dst] != TD[dst][ori]
            # for ~67 of 311 OD pairs). The previous version processed each
            # unordered pair once (skipping the reverse direction entirely via
            # seenpairs.add((dst, ori))) and multiplied by 2 to approximate
            # "both directions", which silently discarded ~20% of total demand
            # mass and mis-weighted the rest. Each directed (ori, dst) pair with
            # TD_dict[ori][dst] > 0 is now evaluated independently, with no x2
            # factor, so both directions of every OD pair contribute their own
            # real demand and their own real shortest path / route-finding.
            if (not paths) or (paths[0][2] > 2) or (paths[0][0] >= 1e7):
                dun += 100 * TD_dict[ori][dst]
            elif paths[0][2] == 0:
                d0 += 100 * TD_dict[ori][dst]
            elif paths[0][2] == 1:
                d1 += 100 * TD_dict[ori][dst]
            elif paths[0][2] == 2:
                d2 += 100 * TD_dict[ori][dst]

            if paths and paths[0][0] < 1e7:
                att += paths[0][0] * TD_dict[ori][dst]

            if paths and paths[0][0] < 1e7:
                paths.sort(key=itemgetter(0, 2))
                # Ο ελεγχος 1e7 γινοταν ΜΟΝΟ στο paths[0]· ολα τα υπολοιπα
                #      μπαιναν στον CEF, ακομη και μονοπατια με ΑΠΕΙΡΟ χρονο
                #      (945 απο 25859 στο S2 -> 152 απο τα 378 ζευγη OD).
                # Εφαρμογη του κατωφλιου (1+θ) που δηλωνει το §3.1.2.
                t_best = paths[0][0]
                acceptable = [a for a in paths
                              if a[0] < 1e7 and a[0] <= (1.0 + CEF_THETA) * t_best]
                allp = set(tuple(a[1]) for a in acceptable)
                path_edges = [[(l[n], l[n + 1]) for n in range(len(l) - 1)] for l in allp]
                unique_pathedges = [x for L in path_edges for x in L]
                edgecounts = Counter(unique_pathedges)

                overlap_in = 0.0
                for path in path_edges:
                    overlap_in += sum((1 / edgecounts[x]) for x in path) / max(1, len(path))

                # Only write the (ori, dst) entry now - the reverse direction
                # (dst, ori), if it also has demand, gets its own independent
                # entry when it is processed as its own pair.
                CEF[ori][dst] = TD_dict[ori][dst] * overlap_in

                # Με ανω οριο, ο στοχος σταματα να ανταμειβει το πυκνωμα
                # εκει που ειναι ηδη πυκνα και ανταμειβει τη διασωση των
                # ζευγων που εξαρτωνται απο μια μονο διαδρομη.
                CEF2[ori][dst] = TD_dict[ori][dst] * min(overlap_in, CEF_CAP)
                # Ζητηση που εξαρταται απο ΜΙΑ και μονο διαδρομη.
                if len(allp) <= 1:
                    exposure += TD_dict[ori][dst]
                _w = TD_dict[ori][dst]
                _deficit = _w * (CEF_CAP - min(overlap_in, CEF_CAP))
                for _n in (ori, dst):
                    node_dem[_n] += _w
                    node_def[_n] += _deficit
                    if len(allp) <= 1:
                        node_exp[_n] += _w

                # Οι ενημερωσεις WBC / EF / UEF αφαιρεθηκαν (νεκρος κωδικας).

            seenpairs.add(pair)

    if totalpas > 0:
        d0 /= totalpas
        d1 /= totalpas
        d2 /= totalpas
        dun /= totalpas
    else:
        d0 = d1 = d2 = dun = 0.0

    sat = ((100 - dun) / 100.0) * totalpas
    att = att / sat if sat > 0 else float("inf")

    CEF_sum = sum(x for counter in CEF.values() for x in counter.values())
    CEF_ave = CEF_sum / totalpas if totalpas > 0 else 0.0
    # Ο περιορισμενος δεικτης και η εκτεθειμενη ζητηση (%).
    CEF2_sum = sum(x for counter in CEF2.values() for x in counter.values())
    CEF2_ave = CEF2_sum / totalpas if totalpas > 0 else 0.0
    exposure_pct = 100.0 * exposure / totalpas if totalpas > 0 else 0.0

    ATTACK_EVAL_CACHE[routeset_key] = (dun, att, CEF_ave, CEF2_ave, exposure_pct)
    NODE_SCORE_CACHE[routeset_key] = (dict(node_exp), dict(node_def), dict(node_dem))
    return d0, d1, d2, dun, att, CEF_ave, CEF2_ave, exposure_pct


# ========================== 4. Solution & Actions ============================

class Solution:
    """Solution container with tabular Q-learning (state-action table).

    We store Q as a mapping:  Q[state_key][action_index] -> value
    where state_key is a discretized tuple derived from (CEF, ATT, DUN).

    This is a *state x action* table (tabular RL), but implemented as a dict to
    handle a large/combinatorial state space.
    """

    def __init__(self, routes, actions):
        self.Routes = copy.deepcopy(routes)
        self.actions = list(actions)
        self.nA = len(self.actions)

        # Q[state_key] = np.array(nA)
        self.Q = collections.defaultdict(lambda: np.zeros(self.nA, dtype=float))

        self.gamma = 0.90
        self.epsilon = 0.30  # exploration

        # Latest evaluated metrics
        self.att = None
        self.CEF = None
        self.CEF2 = None        # περιορισμενος πλεονασμος (min(m, CEF_CAP))
        self.exposure = None    # % ζητησης που εξαρταται απο ΜΙΑ διαδρομη
        self.dun = None

        # Current discretized state key
        self.state_key = None

    @staticmethod
    def make_state_key(att, cef, dun):
        # Discretize to keep the table compact.
        # - ATT: 0.1 resolution
        # - CEF: 0.01 resolution
        # - DUN: integer (it is already scaled by demand in this code)
        return (round(float(att), 1), round(float(cef), 2), int(round(float(dun))))


def neighbors(TT_dict, node):
    return list(TT_dict.get(node, {}).keys())


# ---------------- Action constraints ----------------
DEFAULT_MAX_ROUTE_LEN = 18   # prevents unrealistic long routes while allowing bridge actions to be feasible
DEFAULT_MIN_ROUTE_LEN = 3
DEFAULT_MAX_INSERT_TRIES = 40

def _route_is_edge_feasible(route: List[int], TT_dict: Dict[int, Dict[int, float]]) -> bool:
    """Every consecutive pair must be a directed edge in TT_dict."""
    if len(route) < 2:
        return True
    for i in range(len(route) - 1):
        a, b = route[i], route[i + 1]
        if b not in TT_dict.get(a, {}):
            return False
    return True

def _route_sanitize(route: List[int]) -> List[int]:
    """Remove consecutive duplicates; keep order."""
    if not route:
        return route
    out = [route[0]]
    for x in route[1:]:
        if x != out[-1]:
            out.append(x)
    return out

def _routeset_sanitize(routeset: List[List[int]]) -> List[List[int]]:
    rs = []
    seen = set()
    for r in routeset:
        r2 = tuple(_route_sanitize([int(x) for x in r if x != -1]))
        if len(r2) == 0:
            continue
        if r2 in seen:
            continue
        seen.add(r2)
        rs.append(list(r2))
    return rs


def bridge_two_routes(sol, TT_dict, TD_dict=None, max_len=DEFAULT_MAX_ROUTE_LEN, ri=None):
    """Merge two routes when a feasible bridge exists between them.

    This version keeps the same action logic and constraints, but it searches
    across route pairs instead of trying only one random pair. This makes the
    bridge action much less likely to fail just because an unlucky pair was
    sampled.

    The inserted bridge may be either a direct edge or a shortest-path segment.
    """
    new_sol = copy.deepcopy(sol)
    if len(new_sol.Routes) < 2:
        return sol, 0

    routes = [_route_sanitize(list(r)) for r in new_sol.Routes]
    route_indices = list(range(len(routes)))
    random.shuffle(route_indices)

    best_candidate = None  # (merged_length, idx_a, idx_b, combined_route)

    # [v8] με στοχο: η γραμμη ri ενωνεται με οποια αλλη δινει την πιο κοντη ενωση
    outer = route_indices if (ri is None or ri >= len(routes)) else [ri]
    for idx_a in outer:
        for idx_b in route_indices:
            if idx_a == idx_b:
                continue

            r1 = routes[idx_a]
            r2 = routes[idx_b]
            if not r1 or not r2:
                continue

            candidates = [
                (r1, r2),
                (r2, r1),
                (list(reversed(r1)), r2),
                (r1, list(reversed(r2))),
                (list(reversed(r1)), list(reversed(r2))),
            ]
            random.shuffle(candidates)

            for left, right in candidates:
                if not left or not right:
                    continue

                a, b = left[-1], right[0]
                if b in TT_dict.get(a, {}):
                    bridge = [a, b]
                else:
                    cost, sp = shortestPath(TT_dict, a, b)
                    if not sp or cost == float("inf"):
                        continue
                    bridge = sp

                combined = _route_sanitize(left + bridge[1:] + right[1:])
                if len(combined) > max_len:
                    continue
                if not _route_is_edge_feasible(combined, TT_dict):
                    continue

                candidate = (len(combined), idx_a, idx_b, combined)
                if best_candidate is None or candidate[0] < best_candidate[0]:
                    best_candidate = candidate

    if best_candidate is None:
        return sol, 0

    _, idx_a, idx_b, combined = best_candidate
    new_sol.Routes[idx_a] = combined
    new_sol.Routes.pop(idx_b)
    new_sol.Routes = _routeset_sanitize(new_sol.Routes)
    return new_sol, 1


def shorten_route_via_shortest_path(sol, TT_dict, TD_dict=None, max_len=DEFAULT_MAX_ROUTE_LEN, ri=None):
    """Replace an internal subpath with a shorter directed shortest path."""
    new_sol = copy.deepcopy(sol)
    if not new_sol.Routes:
        return sol, 0
    if ri is None or ri >= len(new_sol.Routes):     # [v8] χωρις στοχο: τυχαια γραμμη (οπως v7)
        ri = random.randint(0, len(new_sol.Routes) - 1)
    route = list(new_sol.Routes[ri])
    if len(route) < 4:
        return sol, 0

    idx1 = random.randint(0, len(route) - 3)
    idx2 = random.randint(idx1 + 2, len(route) - 1)

    cost, sp = shortestPath(TT_dict, route[idx1], route[idx2])
    if not sp or cost == float("inf"):
        return sol, 0

    current_segment_len = idx2 - idx1 + 1
    if len(sp) >= current_segment_len:
        return sol, 0

    new_route = route[:idx1] + sp + route[idx2 + 1:]
    new_route = _route_sanitize(new_route)
    if len(new_route) > max_len:
        return sol, 0
    if not _route_is_edge_feasible(new_route, TT_dict):
        return sol, 0

    new_sol.Routes[ri] = new_route
    new_sol.Routes = _routeset_sanitize(new_sol.Routes)
    return new_sol, 1


def swap_terminal_to_high_demand_neighbor(sol, TT_dict, TD_dict=None, max_len=DEFAULT_MAX_ROUTE_LEN, ri=None):
    """Move one terminal to a feasible neighboring node with higher aggregate demand."""
    if TD_dict is None:
        return sol, 0

    new_sol = copy.deepcopy(sol)
    if not new_sol.Routes:
        return sol, 0
    if ri is None or ri >= len(new_sol.Routes):     # [v8] χωρις στοχο: τυχαια γραμμη (οπως v7)
        ri = random.randint(0, len(new_sol.Routes) - 1)
    route = list(new_sol.Routes[ri])
    if len(route) < 2:
        return sol, 0

    term_idx = random.choice([0, -1])
    old_node = route[term_idx]

    if term_idx == 0:
        anchor = route[1]
        candidates = [n for n in TT_dict.keys() if anchor in TT_dict.get(n, {}) and n not in route[1:]]
    else:
        anchor = route[-2]
        candidates = [n for n in TT_dict.get(anchor, {}).keys() if n not in route[:-1]]

    if not candidates:
        return sol, 0

    def node_demand(n):
        return float(sum(TD_dict.get(n, {}).values())) + float(sum(row.get(n, 0.0) for row in TD_dict.values()))

    best_n = max(candidates, key=node_demand)
    if best_n == old_node:
        return sol, 0

    route[term_idx] = best_n
    new_route = _route_sanitize(route)
    if len(new_route) > max_len:
        return sol, 0
    if not _route_is_edge_feasible(new_route, TT_dict):
        return sol, 0

    new_sol.Routes[ri] = new_route
    new_sol.Routes = _routeset_sanitize(new_sol.Routes)
    return new_sol, 1


def insert_transfer_hub(sol, TT_dict, TD_dict=None, max_len=DEFAULT_MAX_ROUTE_LEN, ri=None):
    """Reroute a segment through a high-demand / high-connectivity hub candidate."""
    new_sol = copy.deepcopy(sol)
    if not new_sol.Routes:
        return sol, 0
    if ri is None or ri >= len(new_sol.Routes):     # [v8] χωρις στοχο: τυχαια γραμμη (οπως v7)
        ri = random.randint(0, len(new_sol.Routes) - 1)
    route = list(new_sol.Routes[ri])
    if len(route) < 3:
        return sol, 0

    if TD_dict:
        hub_pool = sorted(
            TT_dict.keys(),
            key=lambda n: (len(TT_dict.get(n, {})) + len([u for u in TT_dict if n in TT_dict.get(u, {})]), sum(TD_dict.get(n, {}).values())),
            reverse=True,
        )[:10]
    else:
        hub_pool = sorted(TT_dict.keys(), key=lambda n: len(TT_dict.get(n, {})), reverse=True)[:10]

    hub_pool = [h for h in hub_pool if h not in route]
    if not hub_pool:
        return sol, 0

    hub = random.choice(hub_pool)
    pos = random.randint(1, len(route) - 2)
    u, v = route[pos - 1], route[pos]

    c1, path1 = shortestPath(TT_dict, u, hub)
    c2, path2 = shortestPath(TT_dict, hub, v)
    if not path1 or not path2 or c1 == float("inf") or c2 == float("inf"):
        return sol, 0

    new_segment = path1 + path2[1:]
    new_route = route[:pos - 1] + new_segment + route[pos + 1:]
    new_route = _route_sanitize(new_route)
    if len(new_route) > max_len:
        return sol, 0
    if not _route_is_edge_feasible(new_route, TT_dict):
        return sol, 0

    new_sol.Routes[ri] = new_route
    new_sol.Routes = _routeset_sanitize(new_sol.Routes)
    return new_sol, 1


ACTION_FUNCS = {
    "bridge_two_routes": bridge_two_routes,
    "shorten_route_via_shortest_path": shorten_route_via_shortest_path,
    "swap_terminal_to_high_demand_neighbor": swap_terminal_to_high_demand_neighbor,
    "insert_transfer_hub": insert_transfer_hub,
}


# ====================== 5. Physical distance / cost / energy helpers ======================

def read_coords_latlon(coords_file: str = "Rivera_coords.txt") -> Dict[int, Tuple[float, float]]:
    """Read Rivera node coordinates as {node_id: (lat, lon)} using 1-based ids."""
    coords: Dict[int, Tuple[float, float]] = {}
    with open(coords_file, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            parts = raw.split()
            if len(parts) < 3:
                continue
            node = int(float(parts[0]))
            lat = float(parts[1])
            lon = float(parts[2])
            coords[node] = (lat, lon)
    return coords


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


def build_directed_dist_km(TT_dict: Dict[int, Dict[int, float]], coords: Dict[int, Tuple[float, float]]) -> Dict[int, Dict[int, float]]:
    """Directed distance matrix in km for the same directed edges that exist in TT_dict."""
    dist_km: Dict[int, Dict[int, float]] = {}
    for i, nbrs in TT_dict.items():
        dist_km[i] = {}
        if i not in coords:
            continue
        lat1, lon1 = coords[i]
        for j in nbrs:
            if j not in coords:
                continue
            lat2, lon2 = coords[j]
            dist_km[i][j] = haversine_km(lat1, lon1, lat2, lon2)
    return dist_km


def get_route_length_time(route: List[int], TT_dict, dist_km) -> Tuple[float, float]:
    route_key = canonical_route(route)
    cached = ROUTE_METRIC_CACHE.get(route_key)
    if cached is not None:
        return cached

    if len(route_key) < 2:
        ROUTE_METRIC_CACHE[route_key] = (0.0, 0.0)
        return 0.0, 0.0

    total_km = 0.0
    total_min = 0.0
    for k in range(len(route_key) - 1):
        a, b = route_key[k], route_key[k + 1]
        if b in dist_km.get(a, {}) and b in TT_dict.get(a, {}):
            total_km += dist_km[a][b]
            total_min += TT_dict[a][b]
        else:
            c, sp = shortestPath(TT_dict, a, b)
            if c == float("inf") or len(sp) < 2:
                continue
            total_min += c
            for m in range(len(sp) - 1):
                u, v = sp[m], sp[m + 1]
                total_km += dist_km.get(u, {}).get(v, 0.0)

    ROUTE_METRIC_CACHE[route_key] = (total_km, total_min)
    return total_km, total_min


def route_length_km(route: List[int], TT_dict, dist_km) -> float:
    """Directed route length in km; cached per route tuple."""
    total_km, _ = get_route_length_time(route, TT_dict, dist_km)
    return total_km


def route_time_min(route: List[int], TT_dict, dist_km=None) -> float:
    if dist_km is None:
        total = 0.0
        if len(route) < 2:
            return 0.0
        for k in range(len(route) - 1):
            a, b = route[k], route[k + 1]
            if b in TT_dict.get(a, {}):
                total += TT_dict[a][b]
            else:
                c, _ = shortestPath(TT_dict, a, b)
                total += c
        return total
    _, total_min = get_route_length_time(route, TT_dict, dist_km)
    return total_min


def compute_vkm_vh(routeset: List[List[int]], TT_dict, dist_km,
                   operating_hours: float = 12.0,
                   headway_min: float = 10.0,
                   assume_bidirectional: bool = True) -> Tuple[float, float]:
    """Return total vehicle-km and vehicle-hours over the operating horizon."""
    trips_per_route_per_direction = (operating_hours * 60.0) / float(headway_min)
    direction_factor = 2.0 if assume_bidirectional else 1.0
    trips = trips_per_route_per_direction * direction_factor

    vkm = 0.0
    vh = 0.0
    for r in routeset:
        Lr, Tr_min = get_route_length_time(r, TT_dict, dist_km)
        vkm += Lr * trips
        vh += (Tr_min / 60.0) * trips
    return vkm, vh


def compute_operating_cost(routeset: List[List[int]], TT_dict, dist_km,
                           c_km: float, c_h: float,
                           operating_hours: float = 12.0,
                           headway_min: float = 10.0,
                           assume_bidirectional: bool = True) -> Tuple[float, float, float]:
    vkm, vh = compute_vkm_vh(
        routeset, TT_dict, dist_km,
        operating_hours=operating_hours,
        headway_min=headway_min,
        assume_bidirectional=assume_bidirectional,
    )
    cost = float(c_km) * float(vkm) + float(c_h) * float(vh)
    return cost, vkm, vh


def compute_energy_kwh(routeset: List[List[int]], TT_dict, dist_km,
                       e_km: float,
                       operating_hours: float = 12.0,
                       headway_min: float = 10.0,
                       assume_bidirectional: bool = True) -> float:
    vkm, _ = compute_vkm_vh(
        routeset, TT_dict, dist_km,
        operating_hours=operating_hours,
        headway_min=headway_min,
        assume_bidirectional=assume_bidirectional,
    )
    return float(e_km) * float(vkm)


def under_operating_budget(routeset: List[List[int]], TT_dict, dist_km,
                           B: float, c_km: float, c_h: float,
                           operating_hours: float = 12.0,
                           headway_min: float = 10.0,
                           assume_bidirectional: bool = True) -> bool:
    cost, _, _ = compute_operating_cost(
        routeset, TT_dict, dist_km, c_km, c_h,
        operating_hours=operating_hours,
        headway_min=headway_min,
        assume_bidirectional=assume_bidirectional,
    )
    return cost <= (B + 1e-9)


# ====================== 6. RL evaluation / reward ====================

def make_state_key_extended(att: float, cef: float, dun: float, energy_kwh: Optional[float],
                            use_energy: bool, reference: Optional[dict] = None,
                            budget: Optional[float] = None, cost: Optional[float] = None,
                            cef2: Optional[float] = None, exposure: Optional[float] = None):
    """Διακριτοποιηση της καταστασης ΣΧΕΤΙΚΑ με την αρχικη λυση R0.

    ΠΡΟΒΛΗΜΑ: με απολυτες τιμες, και ειδικα με την ενεργεια στρογγυλοποιημενη
    στο 0.1 kWh (τιμες ~30000), ΚΑΘΕ λυση εδινε μοναδικη κατασταση. Ο πινακας Q
    δεν ξαναεβλεπε ποτε την ιδια κατασταση, αρα max_a Q(s',a) = 0 παντα και
    το S2 ηταν στην πραξη τυχαια αναζητηση. Μετρημενο: 35 επισκεψεις -> 34
    μοναδικες καταστασεις. Με τα bins: 5 -> 81 καταστασεις με επαναληψεις.

    Αν δεν δοθει reference/budget/cost διατηρειται η ΠΑΛΙΑ συμπεριφορα, ωστε
    τα what_if_v6.py / disruption.py / recovery.py να δουλευουν αμεταβλητα.
    """
    if reference is None or budget is None or cost is None:
        if use_energy:
            return (round(float(att), 1), round(float(cef), 2), int(round(float(dun))), round(float(energy_kwh or 0.0), 1))
        return (round(float(att), 1), round(float(cef), 2), int(round(float(dun))))

    # [v8] 4 ποσοτητες, λιγες κλασεις η καθεμια:
    #   κερδος CEF2 επι του R0 (ανα 10%), εκτεθειμενη ζητηση (ανα 10 μοναδες %),
    #   προυπολογισμος που απομενει, περιθωριο ATT που εχει χρησιμοποιηθει.
    g = float(cef2 or 0.0) / max(float(reference["CEF2"]), 1e-9) - 1.0
    b_gain = min(int(max(g, 0.0) / 0.10), 5)
    b_exp = min(int(float(exposure or 0.0) / 10.0), 7)
    slack = 100.0 * (float(budget) - float(cost)) / max(float(budget), 1e-9)
    b_slack = 0 if slack < 0.5 else (1 if slack < 2.0 else (2 if slack < 5.0 else 3))
    u = (float(att) - float(reference["att"])) / (ATT_TOLERANCE * float(reference["att"]))
    b_att = 0 if u <= 0 else (1 if u < 0.5 else (2 if u < 0.8 else 3))
    return (b_gain, b_exp, b_slack, b_att)


def evaluate_solution(sol, TT_dict, TD_dict, tt, dist_km,
                      c_km: float, c_h: float, e_km: float,
                      operating_hours: float = 12.0,
                      headway_min: float = 10.0,
                      assume_bidirectional: bool = True,
                      use_energy_in_state: bool = False,
                      compute_energy: bool = True,
                      state_reference: Optional[dict] = None,
                      state_budget: Optional[float] = None):
    # Τα state_reference / state_budget ειναι ΠΡΟΑΙΡΕΤΙΚΑ. Οταν λειπουν,
    # η συναρτηση συμπεριφερεται ακριβως οπως πριν (συμβατοτητα με what_if /
    # disruption / recovery, που την καλουν χωρις αυτα).
    routeset_key = canonical_routeset(sol.Routes)
    cache_key = (
        routeset_key,
        float(c_km), float(c_h), float(e_km),
        float(operating_hours), float(headway_min),
        bool(assume_bidirectional), bool(use_energy_in_state), bool(compute_energy),
        float(state_budget) if state_budget is not None else 0.0,
    )
    cached = SOLUTION_EVAL_CACHE.get(cache_key)
    if cached is not None:
        att, CEF_ave, dun, cost, vkm, vh, energy_kwh, state_key, CEF2_ave, exposure = cached
        sol.att = att
        sol.CEF = CEF_ave
        sol.CEF2 = CEF2_ave
        sol.exposure = exposure
        sol.dun = dun
        sol.cost = cost
        sol.vkm = vkm
        sol.vh = vh
        sol.energy_kwh = energy_kwh
        sol.state_key = state_key
        return att, CEF_ave, dun

    d0, d1, d2, dun, att, CEF_ave, CEF2_ave, exposure = evaluateattacks_ext(
        sol.Routes, TT_dict, TD_dict, tt)
    sol.att = att
    sol.CEF = CEF_ave
    sol.CEF2 = CEF2_ave          # περιορισμενος πλεονασμος
    sol.exposure = exposure      # ζητηση με ΜΙΑ διαδρομη (%)
    sol.dun = dun
    sol.vkm, sol.vh = compute_vkm_vh(
        sol.Routes, TT_dict, dist_km,
        operating_hours=operating_hours,
        headway_min=headway_min,
        assume_bidirectional=assume_bidirectional,
    )
    sol.cost = float(c_km) * float(sol.vkm) + float(c_h) * float(sol.vh)
    sol.energy_kwh = (float(e_km) * float(sol.vkm)) if compute_energy else None
    sol.state_key = make_state_key_extended(att, CEF_ave, dun, sol.energy_kwh, use_energy_in_state,
                                            reference=state_reference, budget=state_budget,
                                            cost=sol.cost, cef2=CEF2_ave, exposure=exposure)
    SOLUTION_EVAL_CACHE[cache_key] = (att, CEF_ave, dun, sol.cost, sol.vkm, sol.vh,
                                      sol.energy_kwh, sol.state_key, CEF2_ave, exposure)
    return att, CEF_ave, dun


def compute_reward(prev_sol, new_sol, norm: Dict[str, float], scenario_name: str) -> float:
    """Ανταμοιβη κανονικοποιημενη ως προς την αρχικη λυση R0, χωρις χειροκινητα βαρη.

        S1_service   r = dCEF + dATT + dCEF2
        S2_energy    r = dCEF + dATT + dCEF2 + dE

    Ο ορος dCEF2 στοχευει τα ζευγη που εξαρτωνται απο μια μονο διαδρομη. Μενει
    ομως και ο dCEF: ο CEF2 ειναι ανω φραγμενος, οποτε μονος του βαθμολογει με
    μηδεν καθε κινηση σε ηδη καλυμμενο ζευγος και η αναζητηση δεν εχει κλιση να
    ακολουθησει.
    """
    eps = 1e-9
    dCEF = (float(new_sol.CEF) - float(prev_sol.CEF)) / max(norm["CEF"], eps)
    dATT = (float(prev_sol.att) - float(new_sol.att)) / max(norm["ATT"], eps)
    dCEF2 = (float(new_sol.CEF2 or 0.0) - float(prev_sol.CEF2 or 0.0)) / max(norm["CEF2"], eps)
    r = dCEF + dATT + dCEF2
    if scenario_name == "S2_energy":
        dE = (float(prev_sol.energy_kwh) - float(new_sol.energy_kwh)) / max(norm["E"], eps)
        r += dE
    return float(r)


# ====================== 7. Training with operating budget + scenarios =======================


def choose_action(sol):
    """ε-greedy action selection from the state-action Q-table."""
    if sol.state_key is None:
        return random.choice(sol.actions)
    if random.random() < sol.epsilon:
        return random.choice(sol.actions)
    q_row = sol.Q[sol.state_key]
    max_q = np.max(q_row)
    best_candidates = np.flatnonzero(q_row == max_q)
    best_idx = int(random.choice(best_candidates))
    return sol.actions[best_idx]


def decay_epsilon(sol, decay_rate=0.997, min_epsilon=0.05):
    """Gradually reduce exploration while preserving a minimum epsilon."""
    sol.epsilon = max(min_epsilon, sol.epsilon * decay_rate)


def q_update(sol, state_key, action_idx, reward, next_state_key, alpha):
    """Tabular Q-learning update on a state-action table."""
    q_sa = sol.Q[state_key][action_idx]
    target = float(reward) + sol.gamma * float(np.max(sol.Q[next_state_key]))
    sol.Q[state_key][action_idx] = q_sa + alpha * (target - q_sa)


# [v8] η εκπαιδευση βρισκεται στο τελος του αρχειου (search_p_level, run_chain, main)


def _build_transfer_stops(routeset: List[List[int]]) -> Dict[int, Dict[int, List[int]]]:
    trstops = {}
    for id1, r1 in enumerate(routeset):
        trstops[id1] = {}
        s1 = set(r1)
        for id2, r2 in enumerate(routeset):
            trstops[id1][id2] = list(s1.intersection(r2)) if id2 != id1 else []
    return trstops


def _find_unserved_od_pair(routeset, TT_dict, TD_dict, tt_matrix):
    """
    Return the first OD pair that is still unserved under the DUN rule
    (no feasible path, >2 transfers, or path cost >= 1e7).
    """
    routeset = _routeset_sanitize(copy.deepcopy(routeset))
    trstops = _build_transfer_stops(routeset)
    seenpairs = set()

    for ori in sorted(TD_dict):
        for dst in sorted(TD_dict[ori]):
            if ori == dst:
                continue
            pair = (ori, dst)
            if pair in seenpairs:
                continue
            sp = shortestPath(TT_dict, ori, dst)
            paths = seekpathfr(0, ori, dst, routeset, tt_matrix, trstops, sp, 0)
            bad = (not paths) or (paths[0][2] > 2) or (paths[0][0] >= 1e7)
            if bad:
                return ori, dst
            seenpairs.add(pair)
            seenpairs.add((dst, ori))
    return None


def _augment_routeset_until_dun0(routeset, TT_dict, TD_dict, tt, max_routes=80, verbose=True):
    """
    Add directed shortest-path routes for OD pairs that remain unserved until
    DUN becomes 0 or no further progress is possible.
    """
    routes = _routeset_sanitize(copy.deepcopy(routeset))
    routes = make_routeset_feasible(routes, TT_dict)

    prev_signature = None
    while True:
        try:
            _, _, _, dun, _, _ = evaluateattacks(routes, TT_dict, TD_dict, tt)
        except Exception:
            dun = None

        if dun is not None and dun <= 0.0:
            return routes, 0.0

        if len(routes) >= max_routes:
            raise RuntimeError(
                f"ensure_initial_dun0 could not reach DUN=0 before hitting max_routes={max_routes}. "
                f"Current DUN={dun!r} and route_count={len(routes)}."
            )

        od = _find_unserved_od_pair(routes, TT_dict, TD_dict, tt)
        if od is None:
            if dun is None:
                raise RuntimeError("ensure_initial_dun0 could not verify DUN and found no augmenting OD pair.")
            return routes, dun

        ori, dst = od
        _, sp_nodes = shortestPath(TT_dict, ori, dst)
        if not sp_nodes:
            raise RuntimeError(f"ensure_initial_dun0 found unreachable OD pair ({ori}, {dst}) in TT graph.")

        new_route = make_route_feasible(sp_nodes, TT_dict)
        routes2 = _routeset_sanitize(routes + [new_route])

        signature = canonical_routeset(routes2)
        if signature == prev_signature or signature == canonical_routeset(routes):
            raise RuntimeError(
                f"ensure_initial_dun0 could not make progress while repairing OD pair ({ori}, {dst})."
            )
        prev_signature = signature
        routes = routes2

        if verbose:
            print(f"Augmented initial routeset with shortest-path route for OD ({ori}, {dst}); routes={len(routes)}")


# ====================== 7b. Initial routeset cache =======================


INITIAL_FEASIBLE_ROUTESET_CACHE = {}

def _initial_routes_cache_digest(initial_routes: List[List[int]]) -> str:
    payload = json.dumps(initial_routes, sort_keys=False)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]


def _initial_routes_cache_path(initial_routes: List[List[int]]) -> str:
    payload = json.dumps(initial_routes, sort_keys=False)
    digest = hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]
    return f"rivera_initial_feasible_cache_{digest}.json"


def ensure_initial_dun0(initial_routes, TT_dict, TD_dict, tt, max_routes=80, verbose=True):
    """
    Guarantee that the initial routeset is both edge-feasible and truly DUN=0.
    A repaired seed is reused from the in-memory cache only if a fresh
    evaluation still confirms DUN=0.
    """
    cache_key = _initial_routes_cache_digest(initial_routes)
    cached = INITIAL_FEASIBLE_ROUTESET_CACHE.get(cache_key)
    if cached is not None:
        cached_routes = _routeset_sanitize(copy.deepcopy(cached))
        try:
            _, _, _, dun_cached, _, _ = evaluateattacks(cached_routes, TT_dict, TD_dict, tt)
        except Exception:
            dun_cached = None
        if dun_cached is not None and dun_cached <= 0.0:
            if verbose:
                print("Loaded initial feasible routeset from in-memory cache (verified DUN=0)")
            return cached_routes
        if verbose:
            print("Ignoring stale in-memory initial routeset cache because DUN=0 was not verified")

    routes = _routeset_sanitize(copy.deepcopy(initial_routes))
    routes = make_routeset_feasible(routes, TT_dict)
    routes, dun = _augment_routeset_until_dun0(
        routes, TT_dict, TD_dict, tt, max_routes=max_routes, verbose=verbose
    )

    if dun is None or dun > 0.0:
        raise RuntimeError(f"ensure_initial_dun0 failed: final DUN={dun!r}")

    INITIAL_FEASIBLE_ROUTESET_CACHE[cache_key] = copy.deepcopy(routes)

    if verbose:
        print(f"Initial routeset after one-time repair/augmentation: DUN={dun:.3f}")

    return routes


def _safe_tag(s: str) -> str:
    return str(s).replace(" ", "_").replace(".", "_").replace("/", "_")


def save_best_scenarios_json(output_dir: str, param_set_name: str, initial_sol, best_by_scenario: Dict[str, dict]):
    """
    Save the overall best solution for S1 and S2 in the SAME JSON file.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    payload = {
        "param_set": param_set_name,
        "initial_solution": {
            "att": initial_sol.att,
            "CEF": initial_sol.CEF,
            "CEF2": getattr(initial_sol, "CEF2", None),
            "exposure": getattr(initial_sol, "exposure", None),
            "dun": initial_sol.dun,
            "cost": initial_sol.cost,
            "energy": initial_sol.energy_kwh,
            "vkm": initial_sol.vkm,
            "vh": initial_sol.vh,
            "routes": initial_sol.Routes,
        },
        "best_scenarios": {}
    }

    for scenario_name, overall_best in best_by_scenario.items():
        payload["best_scenarios"][scenario_name] = {
            "p": overall_best["p"],
            "C0": overall_best["C0"],
            "B": overall_best["B"],
            "best_ep": overall_best["best_ep"],
            "best_att": overall_best["best_att"],
            "best_CEF": overall_best["best_CEF"],
            # Ο περιορισμενος πλεονασμος και η εκτεθειμενη ζητηση - τα
            # δυο μεγεθη πανω στα οποια κρινεται η ανθεκτικοτητα.
            "best_CEF2": overall_best.get("best_CEF2"),
            "best_exposure": overall_best.get("best_exposure"),
            "best_dun": overall_best["best_dun"],
            "best_cost": overall_best["best_cost"],
            "best_energy": overall_best["best_energy"],
            "best_routes": overall_best["best_sol"].Routes,
        }

    out_path = Path(output_dir) / f"best_scenarios_{_safe_tag(param_set_name)}_{MODEL_TAG}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved best S1/S2 solutions to {out_path}")


def plot_metrics_vs_p(output_dir: str, param_set_name: str, results_by_scenario: Dict[str, List[dict]]):
    """Ενα διαγραμμα ανα δεικτη, με τα δυο σεναρια μαζι.

    Η ταυτοτητα του σεναριου δινεται και με σχημα σημειου και με τυπο γραμμης,
    οχι μονο με χρωμα, ωστε τα σχηματα να διαβαζονται και τυπωμενα ασπρομαυρα.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    scenario_order = ["S1_service", "S2_energy"]
    STYLE = {
        "S1_service": {"color": "#2563eb", "marker": "o", "linestyle": "-"},
        "S2_energy":  {"color": "#ea580c", "marker": "s", "linestyle": "--"},
    }
    GRID = "#d4d4d4"
    REF = "#737373"
    P_TICKS = sorted({float(r["p"]) for rows in results_by_scenario.values() for r in rows})

    metrics = [
        ("best_att", "ATT (min)", "att_vs_p"),
        ("best_exposure", "Exposure (% of demand)", "exposure_vs_p"),
        ("best_energy", "Energy (kWh)", "energy_vs_p"),
    ]

    for metric_key, ylabel, stem in metrics:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        plotted_any = False
        for scenario_name in scenario_order:
            rows = sorted(results_by_scenario.get(scenario_name, []), key=lambda r: r["p"])
            if not rows:
                continue
            xs, ys = [], []
            for r in rows:
                val = r.get(metric_key)
                if val is None:
                    xs, ys = [], []
                    break
                xs.append(float(r["p"]))
                ys.append(float(val))
            if not ys:
                continue
            st = STYLE[scenario_name]
            ax.plot(xs, ys, linewidth=2, markersize=6, label=scenario_name, **st)
            plotted_any = True

        ax.set_xlabel("Budget expansion p", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(P_TICKS)
        ax.margins(y=0.10)
        ax.tick_params(labelsize=9)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if plotted_any:
            ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        out_path = Path(output_dir) / f"{stem}_{_safe_tag(param_set_name)}_{MODEL_TAG}.png"
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"Saved plot to {out_path}")

    # Πλεονασμος: ο CEF και ο περιορισμενος CEF2 στους ιδιους αξονες. Ιδιο
    # χρωμα ανα σεναριο, διαφορετικο παχος και διαφανεια ανα δεικτη - η αποσταση
    # των δυο καμπυλων ειναι το μερος του πλεονασμου που ΔΕΝ προσθετει προστασια.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for scenario_name in scenario_order:
        rows = sorted(results_by_scenario.get(scenario_name, []), key=lambda r: r["p"])
        if not rows:
            continue
        xs = [float(r["p"]) for r in rows]
        st = STYLE[scenario_name]
        ax.plot(xs, [float(r["best_CEF"]) for r in rows], linewidth=2, markersize=6,
                label=f"{scenario_name} - CEF", **st)
        ax.plot(xs, [float(r["best_CEF2"]) for r in rows], linewidth=1.4, markersize=5,
                alpha=0.55, color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                label=f"{scenario_name} - CEF2")
    ax.axhline(CEF_CAP, linewidth=1.0, linestyle=":", color=REF)
    ax.annotate("CEF2 cap", xy=(P_TICKS[0], CEF_CAP), xytext=(0, 4),
                textcoords="offset points", fontsize=8, color=REF)
    ax.set_xlabel("Budget expansion p", fontsize=10)
    ax.set_ylabel("Path redundancy", fontsize=10)
    ax.set_xticks(P_TICKS)
    ax.margins(y=0.10)
    ax.tick_params(labelsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=2)
    fig.tight_layout()
    out_path = Path(output_dir) / f"cef_vs_p_{_safe_tag(param_set_name)}_{MODEL_TAG}.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved plot to {out_path}")

    # Κοστος: το μονο διαγραμμα με γραμμες αναφορας. Η αποσταση της καμπυλης
    # απο το B_total ειναι η εφεδρεια που μενει διαθεσιμη για την αποκατασταση.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ref_rows = None
    for scenario_name in scenario_order:
        rows = sorted(results_by_scenario.get(scenario_name, []), key=lambda r: r["p"])
        if not rows:
            continue
        ref_rows = ref_rows or rows
        st = STYLE[scenario_name]
        ax.plot([float(r["p"]) for r in rows], [float(r["best_cost"]) for r in rows],
                linewidth=2, markersize=6, label=scenario_name, **st)
    if ref_rows:
        xs = [float(r["p"]) for r in ref_rows]
        ax.plot(xs, [float(r["B_total"]) for r in ref_rows], linewidth=1.2,
                linestyle=":", color=REF, label="B (approved budget)")
        ax.plot(xs, [float(r["B"]) for r in ref_rows], linewidth=1.2,
                linestyle="-.", color=REF, label="B design (after reserve)")
    ax.set_xlabel("Budget expansion p", fontsize=10)
    ax.set_ylabel("Operating cost (EUR)", fontsize=10)
    ax.set_xticks(P_TICKS)
    ax.margins(y=0.10)
    ax.tick_params(labelsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=2)
    fig.tight_layout()
    out_path = Path(output_dir) / f"cost_vs_p_{_safe_tag(param_set_name)}_{MODEL_TAG}.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved plot to {out_path}")

def _build_routes_geodataframes(coords: Dict[int, Tuple[float, float]],
                               TT_dict: Dict[int, Dict[int, float]],
                               routeset: List[List[int]]):
    if gpd is None or Point is None or LineString is None:
        raise ImportError(
            "Geospatial plotting requires geopandas, shapely and contextily. "
            "Install them with: pip install geopandas contextily shapely pyproj"
        )

    node_rows = []
    for node, (lat, lon) in sorted(coords.items()):
        node_rows.append({"node": int(node), "lat": float(lat), "lon": float(lon), "geometry": Point(float(lon), float(lat))})

    edge_rows = []
    seen_edges = set()
    for i, nbrs in TT_dict.items():
        if i not in coords:
            continue
        for j in nbrs:
            if j not in coords:
                continue
            edge_key = tuple(sorted((int(i), int(j))))
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            lat1, lon1 = coords[i]
            lat2, lon2 = coords[j]
            edge_rows.append({
                "u": int(i),
                "v": int(j),
                "geometry": LineString([(float(lon1), float(lat1)), (float(lon2), float(lat2))])
            })

    route_rows = []
    for ridx, route in enumerate(routeset, 1):
        valid_nodes = [int(n) for n in route if int(n) in coords]
        if len(valid_nodes) < 2:
            continue
        pts = [(float(coords[n][1]), float(coords[n][0])) for n in valid_nodes]
        route_rows.append({
            "route_id": int(ridx),
            "geometry": LineString(pts)
        })

    nodes_gdf = gpd.GeoDataFrame(node_rows, geometry="geometry", crs="EPSG:4326")
    edges_gdf = gpd.GeoDataFrame(edge_rows, geometry="geometry", crs="EPSG:4326")
    routes_gdf = gpd.GeoDataFrame(route_rows, geometry="geometry", crs="EPSG:4326")
    return nodes_gdf, edges_gdf, routes_gdf


def plot_routeset_network_comparison(output_dir: str, param_set_name: str, coords: Dict[int, Tuple[float, float]],
                                     TT_dict: Dict[int, Dict[int, float]], initial_routes: List[List[int]],
                                     best_s1_routes: List[List[int]], best_s2_routes: List[List[int]]):
    """Plot three Rivera routesets on top of a real web basemap."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if not coords:
        print("Skipping network comparison plot: empty coordinates.")
        return

    try:
        nodes_gdf, edges_gdf, initial_gdf = _build_routes_geodataframes(coords, TT_dict, initial_routes)
        _, _, s1_gdf = _build_routes_geodataframes(coords, TT_dict, best_s1_routes)
        _, _, s2_gdf = _build_routes_geodataframes(coords, TT_dict, best_s2_routes)

        nodes_plot = nodes_gdf.to_crs(epsg=3857)
        edges_plot = edges_gdf.to_crs(epsg=3857)
        initial_plot = initial_gdf.to_crs(epsg=3857)
        s1_plot = s1_gdf.to_crs(epsg=3857)
        s2_plot = s2_gdf.to_crs(epsg=3857)

        panels = [
            ("Initial routeset", initial_plot),
            ("Best S1_service routeset", s1_plot),
            ("Best S2_energy routeset", s2_plot),
        ]

        xmin, ymin, xmax, ymax = nodes_plot.total_bounds
        dx = xmax - xmin
        dy = ymax - ymin
        pad_x = max(dx * 0.08, 500.0)
        pad_y = max(dy * 0.08, 500.0)
        xlim = (xmin - pad_x, xmax + pad_x)
        ylim = (ymin - pad_y, ymax + pad_y)

        fig, axes = plt.subplots(1, 3, figsize=(19, 7), sharex=True, sharey=True)
        basemap_ok = True

        for ax, (title, routes_plot) in zip(axes, panels):
            if not edges_plot.empty:
                edges_plot.plot(ax=ax, linewidth=0.7, alpha=0.20, color="dimgray", zorder=1)

            if not routes_plot.empty:
                cmap = plt.get_cmap("tab20")
                for idx, row in enumerate(routes_plot.itertuples()):
                    gpd.GeoSeries([row.geometry], crs=routes_plot.crs).plot(
                        ax=ax,
                        linewidth=2.2,
                        alpha=0.90,
                        color=cmap(idx % 20),
                        zorder=3,
                    )

            if not nodes_plot.empty:
                nodes_plot.plot(ax=ax, markersize=14, alpha=0.85, color="black", zorder=4)
                for row in nodes_plot.itertuples():
                    ax.text(row.geometry.x, row.geometry.y, str(row.node), fontsize=5.5,
                            ha="center", va="bottom", alpha=0.80, zorder=5)

            if ctx is not None:
                try:
                    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, attribution_size=5, zoom='auto')
                except Exception as exc:
                    basemap_ok = False
                    print(f"Basemap tiles could not be loaded ({exc}). Saving plain network overlay instead.")

            ax.set_title(title)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_axis_off()

        mode = "with basemap" if basemap_ok and ctx is not None else "without basemap"
        fig.suptitle(f"Rivera network comparison ({mode}) | param_set={param_set_name}")
        fig.tight_layout()
        out_path = Path(output_dir) / f"network_comparison_{_safe_tag(param_set_name)}_{MODEL_TAG}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved network comparison to {out_path}")

    except ImportError as exc:
        print(str(exc))
        print("Falling back to a plain latitude/longitude comparison plot.")

        lats = [coords[n][0] for n in sorted(coords)]
        lons = [coords[n][1] for n in sorted(coords)]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)
        pad_lat = max((max_lat - min_lat) * 0.08, 0.002)
        pad_lon = max((max_lon - min_lon) * 0.08, 0.002)

        def draw_plain_panel(ax, title, routeset):
            for i, nbrs in TT_dict.items():
                if i not in coords:
                    continue
                x1, y1 = coords[i][1], coords[i][0]
                for j in nbrs:
                    if j not in coords or j < i:
                        continue
                    x2, y2 = coords[j][1], coords[j][0]
                    ax.plot([x1, x2], [y1, y2], linewidth=0.35, alpha=0.15, color="dimgray", zorder=1)

            cmap = plt.get_cmap("tab20")

            for idx, route in enumerate(routeset):
                route = [int(n) for n in route if int(n) in coords]
                if len(route) < 2:
                    continue
                xs = [coords[n][1] for n in route]
                ys = [coords[n][0] for n in route]
                ax.plot(xs, ys, linewidth=2.0, alpha=0.90, color=cmap(idx % 20), zorder=3)

            ax.scatter(lons, lats, s=10, alpha=0.85, color="black", zorder=4)
            for n in sorted(coords):
                ax.text(coords[n][1], coords[n][0], str(n), fontsize=5.5, ha="center", va="bottom", alpha=0.8)
            ax.set_title(title)
            ax.set_xlim(min_lon - pad_lon, max_lon + pad_lon)
            ax.set_ylim(min_lat - pad_lat, max_lat + pad_lat)
            ax.set_axis_off()

        fig, axes = plt.subplots(1, 3, figsize=(19, 7), sharex=True, sharey=True)
        draw_plain_panel(axes[0], "Initial routeset", initial_routes)
        draw_plain_panel(axes[1], "Best S1_service routeset", best_s1_routes)
        draw_plain_panel(axes[2], "Best S2_energy routeset", best_s2_routes)
        fig.suptitle(f"Rivera network comparison | param_set={param_set_name}")
        fig.tight_layout()
        out_path = Path(output_dir) / f"network_comparison_{_safe_tag(param_set_name)}_{MODEL_TAG}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved network comparison to {out_path}")


# ====================== 8. Main =============================================


def choose_action_q(Q, state_key, actions, eps):
    """ε-greedy πανω στον πινακα Q (ο Q ζει εκτος της λυσης)."""
    if state_key is None or random.random() < eps:
        return random.choice(actions)
    q_row = Q[state_key]
    max_q = np.max(q_row)
    best_candidates = np.flatnonzero(q_row == max_q)
    return actions[int(random.choice(best_candidates))]


def q_update_table(Q, state_key, action_idx, reward, next_state_key, alpha, gamma=GAMMA):
    q_sa = Q[state_key][action_idx]
    target = float(reward) + gamma * float(np.max(Q[next_state_key]))
    Q[state_key][action_idx] = q_sa + alpha * (target - q_sa)


class Agent:
    """Το επιπεδο εξερευνησης ε και ο ρυθμος μειωσης του."""

    def __init__(self, eps, rate, eps_min):
        self.eps, self.rate, self.eps_min = float(eps), float(rate), float(eps_min)

    def decay(self):
        self.eps = max(self.eps_min, self.eps * self.rate)


# ---------------------- [v8] στοχευμενες ενεργειες ----------------------

OPS = {
    "bridge_two_routes": bridge_two_routes,
    "shorten_route_via_shortest_path": shorten_route_via_shortest_path,
    "swap_terminal_to_high_demand_neighbor": swap_terminal_to_high_demand_neighbor,
    "insert_transfer_hub": insert_transfer_hub,
}
ACTIONS_V8 = [f"{op}@{tgt}" for op in OPS for tgt in TARGETS]


def target_route(sol, tgt):
    """Ποια γραμμη θα αλλαξει ο τελεστης.

    exposed : η γραμμη που περναει απο κομβους με τη μεγαλυτερη ΕΚΤΕΘΕΙΜΕΝΗ
              ζητηση (ζευγη OD με μια μονο αποδεκτη διαδρομη).
    surplus : η γραμμη με τον μικροτερο ΛΟΓΟ ελλειμματος πλεονασμου προς
              ζητηση: οι επιβατες της ηδη εχουν εναλλακτικες, αρα ειναι ο
              λιγοτερο κρισιμος πορος για να αλλαξει (π.χ. να κονταινει και να
              ελευθερωσει προυπολογισμο).
    random  : τυχαια γραμμη (αυτο ακριβως εκαναν οι τελεστες του v7).
    """
    if tgt == "random" or not sol.Routes:
        return None
    sc = NODE_SCORE_CACHE.get(canonical_routeset(sol.Routes))
    if sc is None:
        return None
    exp_n, def_n, dem_n = sc
    vals = []
    for r in sol.Routes:
        nodes = set(r)
        e = sum(exp_n.get(n, 0.0) for n in nodes)
        d = sum(def_n.get(n, 0.0) for n in nodes)
        m = sum(dem_n.get(n, 0.0) for n in nodes)
        if tgt == "exposed":
            vals.append((e, d))                   # ισοπαλια στο e -> μεγαλυτερο ελλειμμα
        else:
            vals.append((-(d / (m + 1e-9)), 0.0))  # μικροτερος λογος ελλειμματος
    best = max(vals)
    cands = [i for i, v in enumerate(vals) if abs(v[0] - best[0]) <= 1e-12 and abs(v[1] - best[1]) <= 1e-12]
    return random.choice(cands)


def apply_action(action, sol, TT_dict, TD_dict):
    """[v8.1] Ο τελεστης δοκιμαζει εως OPERATOR_RETRIES φορες στη γραμμη-στοχο
    (καθε φορα με αλλη τυχαια θεση / κομβο / κεντρο) πριν δηλωσει αποτυχια.

    Στο πιλοτικο του v8 το 82% των προσπαθειων αποτυγχανε με την πρωτη (π.χ.
    insert_transfer_hub: 83-98%), και στη θεση της επιλογης του πρακτορα
    εκτελουνταν μια ΤΥΧΑΙΑ αλλη ενεργεια. Ο πρακτορας δεν ελεγχε σχεδον ποτε
    τι γινεται. Η αποτυχια δεν κοστιζει αξιολογηση, αρα οι επαναληψεις ειναι φθηνες."""
    op, tgt = action.split("@")
    ri = target_route(sol, tgt)
    for _ in range(OPERATOR_RETRIES):
        new_sol, ok = OPS[op](sol, TT_dict, TD_dict, ri=ri)
        if ok:
            return new_sol, ok
    return sol, 0


def _phi(sol, ref):
    return float(sol.CEF2 or 0.0) / max(ref["CEF2"], 1e-9) + float(sol.CEF) / max(ref["CEF"], 1e-9)


def compute_reward_v8(new_sol, best, ref, att_ceiling):
    """Ανταμοιβη «νεου ρεκορ»:  r = max(0, Φ(νεα) - Φ(καλυτερη μεχρι τωρα)),
    Φ = CEF2/CEF2_R0 + CEF/CEF_R0, και r = 0 αν ο ATT ξεπερνα το ανω οριο.

    Γιατι οχι απλα Φ(νεα) - Φ(προηγουμενη): η αναζητηση κραταει την ΚΑΛΥΤΕΡΗ λυση,
    αρα μετραει μονο αν μια κινηση φερνει νεο ρεκορ. Με τη διαφορα απο την
    προηγουμενη ο πρακτορας μαθαινε «ασφαλεις» κινησεις με καλο μεσο ορο αλλα
    χωρις ανοδο, και εχανε απο την τυχαια αναζητηση (πιλοτικο: 0/8). Η ανταμοιβη
    ρεκορ ειναι η συνηθης πρακτικη στο RL για βελτιωση λυσεων (Wu et al. 2021,
    Learning improvement heuristics for solving routing problems, IEEE TNNLS).
    """
    if best is None:
        return 0.0
    if att_ceiling is not None and new_sol.att > att_ceiling + 1e-9:
        return 0.0
    return max(0.0, _phi(new_sol, ref) - _phi(best, ref))


def _is_better(new_sol, best, att_ceiling):
    """Λεξικογραφικα: CEF2 (με σχετικη ανοχη) -> CEF -> ATT. Ποτε μειωση CEF2."""
    if att_ceiling is not None and new_sol.att > att_ceiling + 1e-9:
        return False
    if best is None:
        return True
    c2_new, c2_best = float(new_sol.CEF2 or 0.0), float(best.CEF2 or 0.0)
    tol = CEF2_TOL * max(c2_best, 1e-9)
    d2 = c2_new - c2_best
    if d2 > tol:
        return True
    if d2 < -1e-12:
        return False
    if new_sol.CEF > best.CEF + 1e-9:
        return True
    return abs(new_sol.CEF - best.CEF) <= 1e-9 and new_sol.att < best.att - 1e-9


def search_p_level(start_routes, p, ctx, steps, policy, learn, Q, agent, alpha=0.1, verbose=False, tag=""):
    """Αναζητηση για ΕΝΑ επιπεδο προυπολογισμου p, ξεκινωντας απο start_routes."""
    ref = ctx["ref"]
    actions = ctx["actions"]
    TT_dict, TD_dict = ctx["TT_dict"], ctx["TD_dict"]
    C0 = ref["cost"]
    B = max(C0, C0 * (1.0 + p) * (1.0 - BUDGET_RESERVE))
    att_ceiling = ref["att"] * (1.0 + ATT_TOLERANCE)

    def ev(s):
        return evaluate_solution(s, TT_dict, TD_dict, ctx["tt"], ctx["dist_km"],
                                 ctx["c_km"], ctx["c_h"], ctx["e_km"],
                                 operating_hours=12.0, headway_min=10.0, assume_bidirectional=True,
                                 use_energy_in_state=False, compute_energy=True,
                                 state_reference=ref, state_budget=B)

    sol = Solution(_routeset_sanitize(copy.deepcopy(start_routes)), actions)
    ev(sol)
    feasible0 = (sol.dun == 0 and sol.cost <= B + 1e-9)
    best = copy.deepcopy(sol) if (feasible0 and sol.att <= att_ceiling + 1e-9) else None
    if best is None and feasible0:
        best = copy.deepcopy(sol)      # το R0 ειναι παντα αποδεκτο σημειο εκκινησης
    best_ep = 0

    steps_since = 0
    n_restarts = n_q_updates = n_rejected = n_fail = 0
    state_visits = Counter()
    used = Counter()
    trace = []

    for ep in range(steps):
        trace.append(round(float(best.CEF2 if best is not None else 0.0), 6))
        s_key = sol.state_key
        state_visits[s_key] += 1
        if policy == "random":
            action = random.choice(actions)
        else:
            action = choose_action_q(Q, s_key, actions, agent.eps)

        new_sol, ok = apply_action(action, sol, TT_dict, TD_dict)
        tried = {action}
        tries = 0
        while (not ok) and tries < DEFAULT_MAX_INSERT_TRIES:
            # [v8.1] Αν η ενεργεια δεν εφαρμοζεται σε αυτη την κατασταση, το RL
            # περνα στην ΕΠΟΜΕΝΗ καλυτερη κατα Q (οχι σε τυχαια): η αποφαση μενει
            # στον πρακτορα. Αποκλεισμος μη εφαρμοσιμων ενεργειων (action masking).
            # Η τυχαια αναζητηση διαλεγει τυχαια, οπως πριν.
            tries += 1
            remaining = [a for a in actions if a not in tried]
            if not remaining:
                break
            if policy == "random":
                action = random.choice(remaining)
            else:
                qs = Q[s_key]
                best_q = max(qs[actions.index(a)] for a in remaining)
                action = random.choice([a for a in remaining if qs[actions.index(a)] >= best_q - 1e-12])
            tried.add(action)
            new_sol, ok = apply_action(action, sol, TT_dict, TD_dict)

        if agent is not None:
            agent.decay()
        if not ok:
            n_fail += 1
            continue
        used[action.split("@")[1]] += 1
        a_idx = actions.index(action)
        ev(new_sol)

        if new_sol.dun > 0 or new_sol.cost > B + 1e-9:
            n_rejected += 1
            if learn:
                q_update_table(Q, s_key, a_idx, REJECT_PENALTY, s_key, alpha)
                n_q_updates += 1
            steps_since += 1
            if steps_since >= STAGNATION_LIMIT and best is not None:
                sol = copy.deepcopy(best)
                steps_since = 0
                n_restarts += 1
            continue

        r = compute_reward_v8(new_sol, best, ref, att_ceiling)
        if learn:
            q_update_table(Q, s_key, a_idx, r, new_sol.state_key, alpha)
            n_q_updates += 1

        if _is_better(new_sol, best, att_ceiling):
            best = copy.deepcopy(new_sol)
            best_ep = ep + 1
            steps_since = 0
        else:
            steps_since += 1

        sol = new_sol
        if steps_since >= STAGNATION_LIMIT and best is not None:
            sol = copy.deepcopy(best)
            steps_since = 0
            n_restarts += 1

        if verbose:
            print(f"{tag} p={p:.2f} | {ep + 1:04d} | {action:>48} | r={r:+.4f} | "
                  f"CEF2={new_sol.CEF2:.4f} CEF={new_sol.CEF:.4f} att={new_sol.att:.2f} "
                  f"cost={new_sol.cost:.0f}/{B:.0f} | best CEF2={best.CEF2:.4f} | "
                  f"eps={(agent.eps if agent else 1.0):.3f}")

    trace.append(round(float(best.CEF2), 6))
    n_used = max(sum(used.values()), 1)
    return {
        "scenario": SCENARIO_NAME, "p": p, "C0": C0, "B": B, "steps": steps,
        "best_sol": best, "best_ep": best_ep,
        "best_att": best.att, "best_CEF": best.CEF, "best_CEF2": best.CEF2,
        "best_exposure": best.exposure, "best_dun": best.dun,
        "best_cost": best.cost, "best_energy": best.energy_kwh,
        "n_restarts": n_restarts,
        "n_state_visits": int(sum(state_visits.values())),
        "n_unique_states": int(len(state_visits)),
        "state_reuse": 1.0 - len(state_visits) / max(sum(state_visits.values()), 1),
        "n_q_updates": n_q_updates, "n_rejected": n_rejected, "n_action_fail": n_fail,
        "share_exposed": used["exposed"] / n_used,
        "share_surplus": used["surplus"] / n_used,
        "share_random": used["random"] / n_used,
        "best_trace": trace,
        "policy": policy, "theta": CEF_THETA,
    }


def run_chain(R0_routes, ctx, steps, policy, learn, Q, agent, verbose=False, tag=""):
    """Ολη η αλυσιδα p = 0.05 -> 0.20 με warm start (το p ξεκινα απο την καλυτερη του προηγουμενου)."""
    out, start = [], R0_routes
    for p in P_LIST:
        r = search_p_level(start, p, ctx, steps, policy, learn, Q, agent, verbose=verbose, tag=tag)
        out.append(r)
        start = r["best_sol"].Routes
        print(f"  [{tag}] p={p:.2f}: CEF2={r['best_CEF2']:.4f} CEF={r['best_CEF']:.4f} "
              f"ATT={r['best_att']:.2f} exposure={r['best_exposure']:.1f}% cost={r['best_cost']:.0f}/{r['B']:.0f}")
    return out


def main(policy="rl", seed=42, episodes=800, out_root=None, run_tag=""):
    """Ενα τρεξιμο (πολιτικη, seed).

    RL (εκπαιδευση και μετα δοκιμη):
      - TRAIN_EPISODES επεισοδια εκπαιδευσης, το καθενα ολη η αλυσιδα p απο το R0
        με TRAIN_STEPS βηματα ανα p. Ο πινακας Q ειναι κοινος σε ολα. Το ε πεφτει
        απο EPS_START σε EPS_MIN μεχρι το τελος της εκπαιδευσης.
      - 1 επεισοδιο ΔΟΚΙΜΗΣ απο το R0, `episodes` βηματα ανα p, ε = EPS_MIN.
        Αυτο δινει τα αποτελεσματα του paper (best_*).
    RL online ("rl_online"): χωρις χωριστη εκπαιδευση· μια αλυσιδα με ολο τον
      προυπολογισμο (ιδιες αξιολογησεις), ο πρακτορας μαθαινει ενω ψαχνει.
    Τυχαια αναζητηση, ιδια βηματα ("random_short"): μια αλυσιδα με `episodes` βηματα
      ανα p, οσα και το επεισοδιο δοκιμης του RL.
    Τυχαια αναζητηση: μια αλυσιδα απο το R0 με episodes + TRAIN_EPISODES*TRAIN_STEPS
      βηματα ανα p, δηλαδη ΙΔΙΟ συνολικο πληθος αξιολογησεων με το RL.
    """
    print("MAIN STARTED | model =", MODEL_TAG, V8_VERSION, "| policy =", policy, "| seed =", seed,
          "| test steps/p =", episodes, "| train =", TRAIN_EPISODES, "x", TRAIN_STEPS,
          "| theta =", CEF_THETA)
    random.seed(seed)
    np.random.seed(seed)

    script_dir = Path(__file__).resolve().parent
    base_dir = Path(out_root) if out_root else (script_dir / "results")
    TT_dict, TD_dict, tt, td = load_rivera(travel_file="RiveraTravel.txt",
                                           demand_file="RiveraDemand.txt", n_nodes=84)
    coords = read_coords_latlon("Rivera_coords.txt")
    dist_km = build_directed_dist_km(TT_dict, coords)
    c_km, c_h, e_km = 0.8, 18.0, 1.2

    initial_routes = [
        [1, 2, 3, 7, 9, 14, 18, 22, 26, 34, 67],
        [4, 5, 6, 5, 8, 10, 23, 24, 29, 30, 32, 33, 34, 67],
        [11, 12, 13, 15, 16, 14, 18, 22, 26, 34, 67],
        [17, 21, 20, 22, 26, 34, 67, 68, 69, 65, 61, 58, 57, 55],
        [19, 18, 22, 26, 34, 67, 71, 74, 75, 76, 77, 78, 79, 84],
        [25, 27, 28, 31, 33, 34, 67, 68, 69, 70, 73, 72, 83, 84],
        [35, 36, 37, 38, 30, 32, 33, 34, 67, 68, 69, 65, 80, 81],
        [39, 40, 41, 42, 43, 44, 43, 42, 41, 40, 39, 59, 57, 55],
        [49, 48, 54, 55, 57, 58, 60, 64, 63, 66, 68, 67],
        [50, 51, 52, 53, 54, 55, 56, 55, 57, 58, 61, 65, 69, 68],
        [59, 63, 66, 68, 67, 34, 33, 32, 62, 39],
        [34, 67, 68, 69, 66, 63, 59],
        [33, 32, 62, 39, 59, 57, 55, 54, 48, 47, 46, 45],
        [67, 68, 69, 70, 82],
        [71, 67, 68, 69, 65, 61, 58, 57, 55, 54, 53, 52],
    ]
    initial_routes = ensure_initial_dun0(initial_routes, TT_dict, TD_dict, tt, max_routes=80, verbose=False)

    init_sol = Solution(copy.deepcopy(initial_routes), ACTIONS_V8)
    evaluate_solution(init_sol, TT_dict, TD_dict, tt, dist_km, c_km, c_h, e_km,
                      use_energy_in_state=False, compute_energy=True)
    ref = {"cost": float(init_sol.cost), "att": float(init_sol.att), "CEF": float(init_sol.CEF),
           "CEF2": float(init_sol.CEF2), "exposure": float(init_sol.exposure),
           "E": float(init_sol.energy_kwh or 0.0)}
    print(f"R0: ATT={ref['att']:.4f} CEF={ref['CEF']:.4f} CEF2={ref['CEF2']:.4f} "
          f"exposure={ref['exposure']:.2f}% cost={ref['cost']:.2f}")

    ctx = {"ref": ref, "actions": ACTIONS_V8, "TT_dict": TT_dict, "TD_dict": TD_dict, "tt": tt,
           "dist_km": dist_km, "c_km": c_km, "c_h": c_h, "e_km": e_km}

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = base_dir / f"{MODEL_TAG}_{policy}_seed{seed}{run_tag}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print("OUTPUT FOLDER:", output_dir)

    train_hist = []
    Q = None
    if policy == "rl":
        nA = len(ACTIONS_V8)
        Q = collections.defaultdict(lambda: np.zeros(nA, dtype=float))
        n_train_steps = max(1, TRAIN_EPISODES * len(P_LIST) * TRAIN_STEPS)
        agent = Agent(EPS_START, (EPS_MIN / EPS_START) ** (1.0 / n_train_steps), EPS_MIN)
        for e in range(TRAIN_EPISODES):
            print(f"\n--- ΕΚΠΑΙΔΕΥΣΗ {e + 1}/{TRAIN_EPISODES} (eps={agent.eps:.3f}) ---")
            train_hist.append(run_chain(initial_routes, ctx, TRAIN_STEPS, "rl", True, Q, agent,
                                        verbose=VERBOSE_STEPS, tag=f"train{e + 1}"))
        agent = Agent(EPS_MIN, 1.0, EPS_MIN)
        print(f"\n--- ΔΟΚΙΜΗ (eps={agent.eps:.3f}, καταστασεις στον Q: {len(Q)}) ---")
        test = run_chain(initial_routes, ctx, episodes, "rl", True, Q, agent,
                         verbose=VERBOSE_STEPS, tag="test")
    elif policy == "rl_online":
        # Χωρις χωριστη εκπαιδευση: μια αλυσιδα με ολο τον προυπολογισμο, ο πρακτορας
        # μαθαινει ενω ψαχνει. Το ε πεφτει απο EPS_START σε EPS_MIN σε ολη την αλυσιδα.
        nA = len(ACTIONS_V8)
        Q = collections.defaultdict(lambda: np.zeros(nA, dtype=float))
        total = episodes + TRAIN_EPISODES * TRAIN_STEPS
        agent = Agent(EPS_START, (EPS_MIN / EPS_START) ** (1.0 / max(1, total * len(P_LIST))), EPS_MIN)
        print(f"\n--- RL ONLINE: {total} βηματα ανα p (ιδιες αξιολογησεις με το RL εκπαιδευσης+δοκιμης) ---")
        test = run_chain(initial_routes, ctx, total, "rl", True, Q, agent,
                         verbose=VERBOSE_STEPS, tag="online")
    elif policy == "random_short":
        # Ιδια βηματα αναζητησης με το επεισοδιο δοκιμης του RL (η εκπαιδευση
        # θεωρειται εφαπαξ κοστος, οπως οταν η εκπαιδευμενη πολιτικη ξαναχρησιμοποιειται).
        print(f"\n--- ΤΥΧΑΙΑ ΑΝΑΖΗΤΗΣΗ (ιδια βηματα με τη δοκιμη του RL): {episodes} βηματα ανα p ---")
        test = run_chain(initial_routes, ctx, episodes, "random", False, None, None,
                         verbose=VERBOSE_STEPS, tag="random_short")
    else:
        total = episodes + TRAIN_EPISODES * TRAIN_STEPS
        print(f"\n--- ΤΥΧΑΙΑ ΑΝΑΖΗΤΗΣΗ: {total} βηματα ανα p (ιδιες αξιολογησεις με το RL) ---")
        test = run_chain(initial_routes, ctx, total, "random", False, None, None,
                         verbose=VERBOSE_STEPS, tag="random")

    # Η καλυτερη λυση ανα p σε ΟΛΕΣ τις αξιολογησεις (εκπαιδευση + δοκιμη)
    for i, r in enumerate(test):
        cands = [r] + [h[i] for h in train_hist]
        best = r
        for c in cands[1:]:
            if _is_better(c["best_sol"], best["best_sol"], ref["att"] * (1.0 + ATT_TOLERANCE)):
                best = c
        r["best_all_CEF2"], r["best_all_CEF"] = best["best_CEF2"], best["best_CEF"]
        r["best_all_att"], r["best_all_exposure"] = best["best_att"], best["best_exposure"]
        r["evals_per_p"] = episodes if policy == "random_short" else episodes + TRAIN_EPISODES * TRAIN_STEPS
        r["train_episodes"], r["train_steps"] = TRAIN_EPISODES, TRAIN_STEPS

    # αρχεια του τρεξιματος
    with open(output_dir / f"best_solutions_{MODEL_TAG}.json", "w", encoding="utf-8") as f:
        json.dump({"R0": {"routes": init_sol.Routes, **ref},
                   "by_p": {f"{r['p']:.2f}": {"routes": r["best_sol"].Routes, "CEF2": r["best_CEF2"],
                                               "CEF": r["best_CEF"], "att": r["best_att"],
                                               "exposure": r["best_exposure"], "cost": r["best_cost"]}
                            for r in test}}, f, indent=2)
    if Q is not None:
        with open(output_dir / "Q_table.json", "w", encoding="utf-8") as f:
            json.dump({"actions": ACTIONS_V8,
                       "Q": {str(k): [round(float(x), 5) for x in v] for k, v in Q.items()}}, f)
    _write_run_summary(output_dir, test, init_sol, policy, seed)
    print("\nOUTPUT:", output_dir)
    return test, init_sol, output_dir


# ====================== [JOURNAL] πολλαπλα τρεξιματα + συνοψη ======================

SUMMARY_FIELDS = [
    "model", "policy", "seed", "theta", "steps", "train_episodes", "train_steps", "evals_per_p",
    "scenario", "p", "B", "best_cost", "cost_vs_R0_pct", "best_CEF", "CEF_vs_R0_pct",
    "best_CEF2", "CEF2_vs_R0_pct", "best_exposure", "best_att", "att_vs_R0_min", "best_energy",
    "best_dun", "best_ep", "best_all_CEF2", "best_all_CEF", "best_all_att", "best_all_exposure",
    "share_exposed", "share_surplus", "share_random",
    "n_restarts", "n_state_visits", "n_unique_states", "state_reuse", "n_q_updates",
    "n_rejected", "n_action_fail",
]


def _summary_rows(all_results, init_sol, policy, seed):
    rows = []
    for r in all_results:
        row = {k: r.get(k) for k in SUMMARY_FIELDS}
        row.update({
            "model": MODEL_TAG, "policy": policy, "seed": seed, "theta": CEF_THETA,
            "cost_vs_R0_pct": 100.0 * (r["best_cost"] / init_sol.cost - 1.0),
            "CEF_vs_R0_pct": 100.0 * (r["best_CEF"] / init_sol.CEF - 1.0),
            "CEF2_vs_R0_pct": 100.0 * (r["best_CEF2"] / (init_sol.CEF2 or 1e-9) - 1.0),
            "att_vs_R0_min": r["best_att"] - init_sol.att,
        })
        rows.append(row)
    return rows


def _write_csv(path, rows, fields):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fields})


def _write_run_summary(output_dir, all_results, init_sol, policy, seed):
    rows = _summary_rows(all_results, init_sol, policy, seed)
    _write_csv(Path(output_dir) / "run_summary.csv", rows, SUMMARY_FIELDS)
    traces = {f"{r['scenario']}|p={r['p']:.2f}": r.get("best_trace", []) for r in all_results}
    with open(Path(output_dir) / "best_CEF2_trace.json", "w", encoding="utf-8") as f:
        json.dump({"policy": policy, "seed": seed, "R0_CEF2": init_sol.CEF2, "traces": traces}, f)
    with open(Path(output_dir) / "R0_reference.json", "w", encoding="utf-8") as f:
        json.dump({"att": init_sol.att, "CEF": init_sol.CEF, "CEF2": init_sol.CEF2,
                   "exposure": init_sol.exposure, "cost": init_sol.cost,
                   "energy_kwh": init_sol.energy_kwh, "dun": init_sol.dun}, f, indent=2)


def _aggregate(rows, out_dir):
    """Μεσος ± τυπικη αποκλιση ανα (policy, p) και ζευγαρωτη συγκριση RL εναντι random."""
    import statistics as st
    keys = ["best_CEF", "best_CEF2", "best_exposure", "best_att", "best_cost",
            "cost_vs_R0_pct", "CEF_vs_R0_pct", "CEF2_vs_R0_pct", "att_vs_R0_min",
            "best_all_CEF2", "best_all_CEF", "share_exposed", "share_surplus", "share_random",
            "state_reuse", "n_unique_states"]
    groups = {}
    for r in rows:
        groups.setdefault((r["policy"], r["scenario"], float(r["p"])), []).append(r)
    agg = []
    for (pol, sc, p), rs in sorted(groups.items()):
        row = {"model": MODEL_TAG, "policy": pol, "scenario": sc, "p": p, "n_seeds": len(rs)}
        for k in keys:
            vals = [float(x[k]) for x in rs if x.get(k) not in (None, "")]
            row[k + "_mean"] = st.mean(vals) if vals else None
            row[k + "_sd"] = st.stdev(vals) if len(vals) > 1 else 0.0
        agg.append(row)
    fields = ["model", "policy", "scenario", "p", "n_seeds"] + [k + s for k in keys for s in ("_mean", "_sd")]
    _write_csv(Path(out_dir) / f"summary_mean_sd_{MODEL_TAG}.csv", agg, fields)

    by = {(r["policy"], int(r["seed"]), r["scenario"], float(r["p"])): r for r in rows}
    def _f(x):
        return float(x) if x not in (None, "") else float("nan")
    BASES = {"random": "τυχαια αναζητηση, ιδιες ΣΥΝΟΛΙΚΕΣ αξιολογησεις (μετραει και η εκπαιδευση του RL)",
             "random_short": "τυχαια αναζητηση, ιδια βηματα ΑΝΑΖΗΤΗΣΗΣ με τη δοκιμη του RL (εκπαιδευση = εφαπαξ κοστος)"}
    comp = []
    for (pol, seed, sc, p), r in sorted(by.items()):
        if pol in BASES:
            continue
        for base in BASES:
            q = by.get((base, seed, sc, p))
            if q is None:
                continue
            comp.append({"model": MODEL_TAG, "policy": pol, "baseline": base, "seed": seed, "scenario": sc, "p": p,
                         "CEF2_rl": float(r["best_CEF2"]), "CEF2_random": float(q["best_CEF2"]),
                         "dCEF2": float(r["best_CEF2"]) - float(q["best_CEF2"]),
                         "CEF_rl": float(r["best_CEF"]), "CEF_random": float(q["best_CEF"]),
                         "dCEF": float(r["best_CEF"]) - float(q["best_CEF"]),
                         "att_rl": float(r["best_att"]), "att_random": float(q["best_att"]),
                         "exposure_rl": float(r["best_exposure"]), "exposure_random": float(q["best_exposure"]),
                         "CEF2_rl_all": _f(r["best_all_CEF2"]),
                         "dCEF2_all": _f(r["best_all_CEF2"]) - float(q["best_CEF2"])})
    if not comp:
        return
    _write_csv(Path(out_dir) / f"rl_vs_random_paired_{MODEL_TAG}.csv", comp, list(comp[0].keys()))
    lines = ["RL εναντι τυχαιας αναζητησης: ιδιες 12 ενεργειες, ζευγαρια ιδιου seed και p.",
             "Ανεξαρτητες επαναληψεις = πληθος seeds (τα 4 p ενος seed συνδεονται με warm start).", ""]
    names = {"rl": "RL εκπαιδευση -> δοκιμη", "rl_online": "RL online"}
    for pol in sorted({c["policy"] for c in comp}):
        for base in BASES:
            cp = [c for c in comp if c["policy"] == pol and c["baseline"] == base]
            if not cp:
                continue
            lines.append(f"=== {names.get(pol, pol)} ({pol})  εναντι  {base}: {BASES[base]} ===")
            tests = [("CEF2", "dCEF2"), ("CEF", "dCEF")]
            if pol == "rl" and base == "random":
                tests.append(("CEF2, καλυτερο σε εκπαιδευση+δοκιμη", "dCEF2_all"))
            for label, col in tests:
                d = [c[col] for c in cp]
                wins = sum(1 for x in d if x > 1e-12)
                ties = sum(1 for x in d if abs(x) <= 1e-12)
                txt = (f"{label}: {len(d)} ζευγη | RL καλυτερο σε {wins}, ισοπαλια {ties}, "
                       f"random καλυτερο σε {len(d) - wins - ties} | μεση διαφορα = {sum(d) / len(d):+.4f}")
                try:
                    from scipy.stats import wilcoxon
                    if any(abs(x) > 1e-12 for x in d):
                        txt += f" | Wilcoxon p = {wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue:.4f}"
                except Exception:
                    txt += " | (χωρις scipy: χωρις Wilcoxon)"
                lines.append(txt)
            lines.append("Ανα p (μεση διαφορα RL - random):")
            for p in sorted({c["p"] for c in cp}):
                cs = [c for c in cp if c["p"] == p]
                lines.append(f"  p={p:.2f}: dCEF2 = {st.mean([c['dCEF2'] for c in cs]):+.4f} | "
                             f"dCEF = {st.mean([c['dCEF'] for c in cs]):+.4f} | "
                             f"RL καλυτερο (CEF2) σε {sum(c['dCEF2'] > 1e-12 for c in cs)}/{len(cs)}")
            lines.append("")
    with open(Path(out_dir) / f"rl_vs_random_{MODEL_TAG}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def cli():
    import argparse
    global CEF_THETA, TRAIN_EPISODES, TRAIN_STEPS
    ap = argparse.ArgumentParser(description=f"Rivera RL design ({MODEL_TAG}) - ενα-ενα τρεξιματα")
    ap.add_argument("--policy", choices=["rl", "rl_online", "random", "random_short", "both", "all"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--steps", type=int, default=800, help="βηματα ανα p στη δοκιμη")
    ap.add_argument("--train-episodes", type=int, default=TRAIN_EPISODES)
    ap.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args, _ = ap.parse_known_args()
    CEF_THETA = float(args.theta)
    TRAIN_EPISODES, TRAIN_STEPS = int(args.train_episodes), int(args.train_steps)
    policies = {"both": ["rl", "random"], "all": ["rl", "random", "random_short"]}.get(args.policy, [args.policy])
    out_root = Path(args.out) if args.out else (Path(__file__).resolve().parent / "results")
    theta_tag = "" if abs(CEF_THETA - 0.5) < 1e-12 else f"_theta{CEF_THETA:g}"
    batch_dir = out_root / f"{MODEL_TAG}_batch{theta_tag}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    print("BATCH FOLDER:", batch_dir)
    all_rows = []
    for policy in policies:
        for seed in args.seeds:
            results, init_sol, _ = main(policy=policy, seed=seed, episodes=args.steps,
                                        out_root=batch_dir, run_tag=theta_tag)
            all_rows += _summary_rows(results, init_sol, policy, seed)
            _write_csv(batch_dir / f"summary_all_runs_{MODEL_TAG}.csv", all_rows, SUMMARY_FIELDS)
    _aggregate(all_rows, batch_dir)
    print("\nBATCH DONE ->", batch_dir)


if __name__ == "__main__":
    cli()
