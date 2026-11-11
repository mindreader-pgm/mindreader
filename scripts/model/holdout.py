"""Holdout evaluation of the adaptive need model on a site it has never seen.

    uv run python -I scripts/model/holdout.py bundle      # collect the shared parameters
    uv run python -I scripts/model/holdout.py structure   # participant and trial counts
    uv run python -I scripts/model/holdout.py score --confirm

`bundle` needs the jobs of scripts/model/adapt.py (em, refine). `score` refuses to overwrite
its output: a holdout is scored once.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script directory

from mindreader.infosearch.holdout import (
    load_krueger,
    role_of,
    score_site,
    structure,
)
from mindreader.infosearch.models import (
    ModeModel,
    balanced_weights,
    cluster_ci,
    step_metrics,
)

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "outputs" / "improve" / "holdout_shared.pkl"
DEST = ROOT / "outputs" / "holdout" / "infosearch_holdout.json"
GATES = (("system", "markov"), ("matched control", "markov+user"),
         ("latent structure", "Rh+split"))
SYSTEM = "M3h+c+hist"
USE_BINS = ((1, 1), (2, 3), (4, 6), (7, 12), (13, 20))
PRIMARY = "attr@2"  # the board has 4 attributes


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cmd_bundle(args):
    """Collect the shared models fit by adapt.py into one pickle. Uses the fit and dev splits
    of the five training datasets only; the holdout data is not read."""
    import adapt as imp

    if BUNDLE.exists():
        raise SystemExit(f"{BUNDLE} exists: {sha256(BUNDLE)}")
    fit, dev = imp.load()
    runs = [imp.em_job("M", s, None) for s in range(3)]
    frozen = max(runs, key=lambda r: r["checkpoints"][30]["objective"])
    cps = imp.refine_job("split")["checkpoints"]
    fit_h, dev_h = imp.hist_batches(fit, dev, None)
    dim = next(iter(fit_h.values())).Phi.shape[-1]
    rh = ModeModel(w=np.zeros(dim), u={d: np.zeros(dim) for d in imp.NAMES}, l2_u=100.0).fit(
        list(fit_h.values()), weights=balanced_weights(list(fit.values())))
    rh_dev = imp.macro({d: step_metrics(rh.predict(dev_h[d]), dev[d]) for d in imp.NAMES}, "attr@2")
    mh_dev = imp.macro(cps[max(cps)]["metrics"], "attr@2")
    print(f"dev macro attr@2: Rh+split {rh_dev:.4f} (expected 0.5624), M3h+c+hist "
          f"{mh_dev:.4f} (expected 0.584)")
    assert abs(rh_dev - 0.5624) < 5e-4 and abs(mh_dev - 0.584) < 1e-3
    shared = {"R": runs[0]["R"], "M3": frozen["checkpoints"][30]["model"], "Rh+split": rh,
              "M3h+c+hist": cps[max(cps)]["model"]}
    with open(BUNDLE, "wb") as fh:
        pickle.dump(shared, fh)
    print(f"wrote {BUNDLE}\nbundle sha256: {sha256(BUNDLE)}")


def cmd_structure(args):
    for exp in ("1.0", "2.3"):
        print(f"exp {exp}: " + json.dumps(structure(load_krueger(exp))))


def table(metrics, keys=("attr@1", "attr@2", "logp")):
    return {m: {k: float(v[k].mean()) for k in keys} for m, v in metrics.items()}


def diffs(res, a, others, key=PRIMARY):
    return {b: list(cluster_ci(res["metrics"][a][key] - res["metrics"][b][key], res["subject"]))
            for b in others if b in res["metrics"]}


def by_bins(res, values, bins, key=PRIMARY):
    return {m: [float(v[key][(values >= lo) & (values <= hi)].mean()) for lo, hi in bins]
            for m, v in res["metrics"].items()}


def split_roles(trials):
    return ([t for t in trials if role_of(t.subject) == "site"],
            [t for t in trials if role_of(t.subject) == "eval"])


def cmd_score(args):
    if not args.confirm:
        raise SystemExit("the holdout is scored once: pass --confirm")
    if DEST.exists():
        raise SystemExit(f"{DEST} exists: the holdout has been scored")
    with open(BUNDLE, "rb") as fh:
        shared = pickle.load(fh)
    t0 = time.perf_counter()
    out = {"bundle_sha256": sha256(BUNDLE)}

    print("== primary: exp 1.0, attribute = display row", flush=True)
    trials = load_krueger("1.0", by="row")
    site, ev = split_roles(trials)
    res = score_site(site, ev, shared)
    others = [m for m in res["metrics"] if m != SYSTEM]
    out["primary"] = {"table": table(res["metrics"]), "info": res["info"],
                      "n_steps": res["n_steps"], "n_site_steps": res["n_site_steps"],
                      "eval_participants": len(set(res["subject"])),
                      "diff": {k: diffs(res, SYSTEM, others, k) for k in ("attr@2", "attr@1", "logp")},
                      "by_trial": by_bins(res, res["trial_rank"], USE_BINS),
                      "by_cost": {str(c): {m: float(v[PRIMARY][res["cost"] == c].mean())
                                           for m, v in res["metrics"].items()}
                                  for c in sorted(set(res["cost"]))}}
    for m, r in out["primary"]["table"].items():
        print(f"   {m:20s} attr@1 {r['attr@1']:.3f}  attr@2 {r['attr@2']:.3f}  logp {r['logp']:.3f}")
    gates, open_gate = [], True
    for claim, other in GATES:
        ci = out["primary"]["diff"][PRIMARY][other]
        passed = ci[1] > 0
        status = ("supported" if open_gate and passed else "not supported" if open_gate
                  else "secondary (an earlier question failed)")
        gates.append({"claim": claim, "vs": other, PRIMARY: ci, "status": status})
        open_gate = open_gate and passed
        print(f"   {claim:17s} {SYSTEM} - {other:12s} {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]"
              f"  {status}", flush=True)
    out["primary"]["gates"] = gates

    print("== descriptive: 5 and 20 site users (five subsets each)", flush=True)
    users = sorted({t.subject for t in site})
    out["small_n"] = {}
    for n in (5, 20):
        acc = {}
        for rep in range(5):
            pick = set(np.random.default_rng(1000 + rep).permutation(users)[:n])
            r = score_site([t for t in site if t.subject in pick], ev, shared,
                           in_domain_modes=False)
            for m, v in r["metrics"].items():
                acc.setdefault(m, []).append(float(v[PRIMARY].mean()))
        out["small_n"][str(n)] = {m: [float(np.mean(v)), float(np.std(v))] for m, v in acc.items()}
        print(f"   n={n}: " + "  ".join(f"{m} {np.mean(v):.3f}" for m, v in acc.items()), flush=True)

    print("== secondary: attribute = probability rank", flush=True)
    site_p, ev_p = split_roles(load_krueger("1.0", by="prob"))
    rp = score_site(site_p, ev_p, shared)
    out["prob_rank"] = {"table": table(rp["metrics"]), "info": rp["info"],
                        "diff": diffs(rp, SYSTEM, [m for m in rp["metrics"] if m != SYSTEM]),
                        "by_trial": by_bins(rp, rp["trial_rank"], USE_BINS)}
    for m, r in out["prob_rank"]["table"].items():
        print(f"   {m:20s} attr@1 {r['attr@1']:.3f}  attr@2 {r['attr@2']:.3f}  logp {r['logp']:.3f}")

    print("== secondary: exp 2.3 participants, site = exp 1.0 site users", flush=True)
    t23 = load_krueger("2.3", by="row")
    out["exp2.3"] = {}
    for flag in (False, True):
        ev23 = [t for t in t23 if t.meta["display_ev"] == flag]
        if not ev23:
            continue
        r = score_site(site, ev23, shared, in_domain_modes=False)
        out["exp2.3"][f"display_ev={flag}"] = {
            "table": table(r["metrics"]), "n_steps": r["n_steps"],
            "diff": diffs(r, SYSTEM, [m for m in r["metrics"] if m != SYSTEM])}
        print(f"   display_ev={flag}: " + "  ".join(
            f"{m} {v[PRIMARY].mean():.3f}" for m, v in r["metrics"].items()), flush=True)

    out["seconds"] = time.perf_counter() - t0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {DEST} ({out['seconds']:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bundle").set_defaults(fn=cmd_bundle)
    sub.add_parser("structure").set_defaults(fn=cmd_structure)
    p = sub.add_parser("score")
    p.add_argument("--confirm", action="store_true")
    p.set_defaults(fn=cmd_score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
