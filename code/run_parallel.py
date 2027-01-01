# -*- coding: utf-8 -*-
"""Τρεχει ΠΟΛΛΑ τρεξιματα ταυτοχρονα, ενα σε καθε πυρηνα του επεξεργαστη.

Καθε τρεξιμο (μοντελο, πολιτικη, seed) ειναι ανεξαρτητο: ξεκινα απο το ιδιο R0
και βαζει το δικο του seed στην αρχη της εκπαιδευσης. Αρα τα αποτελεσματα
ειναι ΑΚΡΙΒΩΣ ιδια με το να τα ετρεχες ενα-ενα (python v8.py).
Αλλαζει μονο ο χρονος: με 6 πυρηνες, τα 6 τρεξιματα τελειωνουν στον χρονο του ενος.

Χρηση (στον ιδιο φακελο με v8.py, seekallpaths.py, seekallpaths_fast.py,
parallel_worker.py και τα αρχεια Rivera):

    python run_parallel.py                                   (v8: RL + τυχαια, 3 seeds = 6 τρεξιματα)
    python run_parallel.py --seeds 42 43 44 45 46            (τελικο, 5 seeds)
    python run_parallel.py --policy rl --theta 0.25          (ευαισθησια στο θ)
    python run_parallel.py --workers 4                       (ποσα τρεξιματα ταυτοχρονα)
    python run_parallel.py --steps 20 --train-steps 10 --seeds 42 43   (γρηγορη δοκιμη)

Απο το Spyder: ανοιγεις ΜΟΝΟ αυτο το αρχειο, αλλαζεις το SPYDER_WORKERS πιο
κατω και πατας F5. Τα υπολοιπα αρχεια απλως πρεπει να ειναι στον ιδιο φακελο.

Τα μηνυματα καθε τρεξιματος γραφονται στα log_*.txt μεσα στον φακελο του batch.
Στην οθονη βλεπεις μονο ποιο ξεκινησε / τελειωσε.
"""
import argparse
import os
import sys
import time
import traceback
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from parallel_worker import _job

# =====================  ΡΥΘΜΙΣΕΙΣ ΓΙΑ SPYDER  =====================
# Αν το τρεχεις απο το Spyder με F5 (χωρις ορισματα), χρησιμοποιουνται αυτες.
# Απο τερματικο, τα ορισματα (--model, --workers, ...) εχουν προτεραιοτητα.
SPYDER_MODELS = ["v8"]            # ποιο μοντελο
SPYDER_WORKERS = None             # ποσα τρεξιματα ταυτοχρονα: βαλε πυρηνες - 1 (π.χ. 5)
# ==================================================================


def main():
    ap = argparse.ArgumentParser(description="Παραλληλα τρεξιματα v6/v7 (ιδια αποτελεσματα, λιγοτερος χρονος)")
    ap.add_argument("--model", nargs="+", choices=["v6", "v7", "v8"], default=SPYDER_MODELS)
    ap.add_argument("--policy", nargs="+", choices=["rl", "rl_online", "random", "random_short"], default=None,
                    help="προεπιλογη: v8 -> rl random random_short · v6/v7 -> rl random")
    ap.add_argument("--seeds", type=int, nargs="+", default=[45, 46, 47, 48, 49])
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--train-episodes", type=int, default=None, help="μονο v8: επεισοδια εκπαιδευσης")
    ap.add_argument("--train-steps", type=int, default=None, help="μονο v8: βηματα ανα p στην εκπαιδευση")
    ap.add_argument("--workers", type=int, default=SPYDER_WORKERS,
                    help="ποσα τρεξιματα ταυτοχρονα (προεπιλογη: οι μισοι λογικοι πυρηνες)")
    ap.add_argument("--out", default=None)
    a, _ = ap.parse_known_args()      # parse_known_args: αγνοει οτι προσθετει το Spyder

    def _pols(m):
        if a.policy:
            return [p for p in a.policy if m == "v8" or p in ("rl", "random")]
        return ["rl", "random", "random_short"] if m == "v8" else ["rl", "random"]
    jobs = [(m, p, s) for m in a.model for p in _pols(m) for s in a.seeds]
    ncpu = os.cpu_count() or 2
    workers = a.workers or max(1, ncpu // 2)
    workers = min(workers, len(jobs))

    theta_tag = "" if abs(a.theta - 0.5) < 1e-12 else f"_theta{a.theta:g}"
    out_root = Path(a.out) if a.out else HERE / "results"
    ts = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    batch = {m: out_root / f"{m}_parallel_batch{theta_tag}_{ts}" for m in a.model}
    for d in batch.values():
        d.mkdir(parents=True, exist_ok=True)

    print(f"Λογικοι πυρηνες: {ncpu} | ταυτοχρονα τρεξιματα: {workers} | συνολο: {len(jobs)}")
    for m, d in batch.items():
        print(f"BATCH FOLDER {m}: {d}")
    print(f"Εκκινηση: {datetime.now().strftime('%H:%M:%S')}\n")

    rows_by_model = {m: [] for m in a.model}
    fields_by_model = {}
    t_start = time.time()
    done = 0
    # "spawn": ο ιδιος τροπος με τα Windows σε καθε συστημα
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        fut = {ex.submit(_job, m, p, s, a.steps, a.theta, str(batch[m]), theta_tag, a.train_episodes, a.train_steps): (m, p, s)
               for (m, p, s) in jobs}
        for f in as_completed(fut):
            m, p, s = fut[f]
            done += 1
            try:
                _, _, _, rows, fields, dt, out_dir = f.result()
            except Exception as e:
                print(f"[{done}/{len(jobs)}] ΑΠΕΤΥΧΕ {m} {p} seed{s}: {e}  (δες log_{m}_{p}_seed{s}.txt)")
                continue
            rows_by_model[m] += rows
            fields_by_model[m] = fields
            el = (time.time() - t_start) / 60
            print(f"[{done}/{len(jobs)}] {datetime.now().strftime('%H:%M:%S')}  τελειωσε {m} {p} seed{s} "
                  f"σε {dt / 60:.0f} λεπτα  (συνολικα {el:.0f} λεπτα)")
            # γραφεται μετα απο καθε run: αν σταματησει στη μεση, κρατας οσα εγιναν
            sys.path.insert(0, str(HERE))
            import importlib
            mod = importlib.import_module(m)
            key = lambda r: (r.get("policy"), r.get("seed"), r.get("scenario"), r.get("p"))
            mod._write_csv(batch[m] / f"summary_all_runs_{m}.csv",
                           sorted(rows_by_model[m], key=key), fields)

    for m in a.model:
        if rows_by_model[m]:
            import importlib
            mod = importlib.import_module(m)
            mod._aggregate(rows_by_model[m], batch[m])
            print(f"\nBATCH DONE {m} -> {batch[m]}")
    print(f"\nΣυνολικος χρονος: {(time.time() - t_start) / 60:.0f} λεπτα")


if __name__ == "__main__":
    main()
