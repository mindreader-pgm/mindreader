"""Adaptive extensions of the mode model on the information-search data.

Longer EM, features from a participant's earlier trials, per-dataset weight offsets, mode
carry-over between trials and site -> user history features; each is a cached job plus a
report. Fits on the fit split and scores on dev only: this script cannot score test.

    uv run python -I scripts/model/adapt.py em [--workers 8]     # EM budget
    uv run python -I scripts/model/adapt.py em-report
    uv run python -I scripts/model/adapt.py user                 # earlier trials
    uv run python -I scripts/model/adapt.py hier                 # dataset offsets
    uv run python -I scripts/model/adapt.py indomain             # per-dataset fits
    uv run python -I scripts/model/adapt.py curve                # cold -> warm
    uv run python -I scripts/model/adapt.py combo                # offsets + carry-over + user
    uv run python -I scripts/model/adapt.py usage                # accuracy by trial index
    uv run python -I scripts/model/adapt.py refine               # site -> user history features

Every job writes outputs/improve/<name>.pkl and is skipped when that file exists.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker process; set before numpy loads

import argparse
import copy
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from mindreader.infosearch.data import load_all, split_of
from mindreader.infosearch.models import (
    USER_FEATURES,
    Batch,
    Markov,
    MarkovUser,
    ModeModel,
    balanced_weights,
    chain_by_subject,
    cluster_ci,
    init_modes,
    macro_ci,
    step_metrics,
    subjects_per_step,
    unchain,
    with_history_features,
    with_user_features,
)

OUT = Path(__file__).resolve().parents[2] / "outputs" / "improve"
DOMAIN = {"hotel": "hotel", "carbon_milk": "carbon", "carbon_bread": "carbon", "tax": "tax",
          "gamble": "gamble"}
NAMES = sorted(DOMAIN)
TOP2 = [d for d in NAMES if d != "gamble"]  # gamble has 2 attributes: attr@2 is trivially 1
CHECKPOINTS = (30, 60, 120, 200, 300, 400)
K = 3


def load():
    """Fit and dev batches per dataset. There is deliberately no way to ask for test."""
    trials = load_all()
    part = {s: {d: Batch.build(d, [t for t in trials if t.dataset == d
                                   and split_of(t.subject) == s]) for d in NAMES}
            for s in ("fit", "dev")}
    return part["fit"], part["dev"]


def cached(name, fn):
    dest = OUT / f"{name}.pkl"
    if dest.exists():
        with open(dest, "rb") as fh:
            return pickle.load(fh)
    out = fn()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as fh:
        pickle.dump(out, fh)
    return out


def fit_long(m, batches, weights, score, checkpoints=CHECKPOINTS, tol=1e-6):
    """EM in chunks up to the last checkpoint; `score(m)` is recorded at each one."""
    cps, done, t0 = {}, 0, time.perf_counter()
    for cp in checkpoints:
        m.fit(batches, n_iter=cp - done, tol=tol, weights=weights)
        done += m.fit_info["iters"]
        cps[cp] = {"iters": done, "objective": m.fit_info["objective"],
                   "converged": m.fit_info["converged"], "seconds": time.perf_counter() - t0,
                   "metrics": score(m), "model": copy.deepcopy(m)}
        if m.fit_info["converged"]:
            break
    return cps


def macro(metrics, key):
    ds = [d for d in metrics if not (key == "attr@2" and d not in TOP2)]
    return float(np.mean([metrics[d][key].mean() for d in ds]))


def paired(a, b, subj, keys=("attr@2", "logp")):
    """Macro and per-dataset differences a - b with participant-cluster bootstrap CIs."""
    out = {}
    for k in keys:
        ds = [d for d in a if d in b and not (k == "attr@2" and d not in TOP2)]
        if len(ds) > 1:
            out[f"macro/{k}"] = macro_ci({d: a[d][k] - b[d][k] for d in ds},
                                         {d: subj[d] for d in ds}, DOMAIN)
        for d in ds:
            out[f"{d}/{k}"] = cluster_ci(a[d][k] - b[d][k], subj[d])
    return out


def fmt(ci):
    return f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]"


def show_pair(label, a, b, subj):
    p = paired(a, b, subj)
    head = "  ".join(f"{k} {fmt(p[f'macro/{k}'])}" for k in ("attr@2", "logp") if f"macro/{k}" in p)
    per = "  ".join(f"{d} {fmt(p[f'{d}/attr@2'])}" for d in TOP2 if f"{d}/attr@2" in p)
    print(f"   {label:24s} {head}\n   {'':24s} {per}", flush=True)
    return {k: list(v) for k, v in p.items()}


def em_job(kind, seed, lodo):
    """Long-EM fit of M3 (kind "M") or X3 (kind "X"), scored on dev at each checkpoint.
    `lodo` names a domain to leave out of the fit, or is None for the pooled fit."""
    def run():
        fit, dev = load()
        src = [fit[d] for d in NAMES if DOMAIN[d] != lodo]
        tgt = [d for d in NAMES if lodo is None or DOMAIN[d] == lodo]
        wts = balanced_weights(src)
        R = ModeModel().fit(src, weights=wts)

        def score(m):
            return {d: step_metrics(m.predict(dev[d]), dev[d]) for d in tgt}

        m = init_modes(K, R, seed, memoryless=kind == "X")
        return {"kind": kind, "seed": seed, "lodo": lodo, "R": R, "R_metrics": score(R),
                "checkpoints": fit_long(m, src, wts, score)}

    return cached(f"em_{kind}{K}{'_lodo-' + lodo if lodo else ''}_s{seed}", run)


EM_JOBS = [("M", s, None) for s in range(4)] + [("M", s, d) for d in ("hotel", "tax")
                                                for s in range(3)] + \
          [("X", s, None) for s in range(4)]


def cmd_em(args):
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(em_job, *j): j for j in EM_JOBS}
        for f in as_completed(futs):
            r = f.result()
            last = r["checkpoints"][max(r["checkpoints"])]
            print(f"  done {futs[f]}: {last['iters']} it, obj {last['objective']:.1f}, "
                  f"converged {last['converged']}, {last['seconds']:.0f}s "
                  f"(elapsed {time.perf_counter() - t0:.0f}s)", flush=True)


def best_final(runs):
    """The restart with the highest penalized objective at its last checkpoint."""
    r = max(runs, key=lambda r: r["checkpoints"][max(r["checkpoints"])]["objective"])
    return r, r["checkpoints"][max(r["checkpoints"])]


def cmd_em_report(args):
    fit, dev = load()
    subj = {d: subjects_per_step(dev[d]) for d in NAMES}
    mk = {d: step_metrics(Markov().fit(fit[d]).predict(dev[d]), dev[d]) for d in NAMES}
    runs = [em_job(*j) for j in EM_JOBS if (OUT / (
        f"em_{j[0]}{K}{'_lodo-' + j[2] if j[2] else ''}_s{j[1]}.pkl")).exists()]
    res = {"table": []}
    print("== pooled fits: objective and dev macro attr@2 / logp by EM iterations")
    for r in (r for r in runs if r["lodo"] is None):
        for cp, c in r["checkpoints"].items():
            row = {"model": f"{r['kind']}{K}", "seed": r["seed"], "checkpoint": cp,
                   "iters": c["iters"], "objective": c["objective"], "converged": c["converged"],
                   "attr@2": macro(c["metrics"], "attr@2"), "logp": macro(c["metrics"], "logp"),
                   "seconds": c["seconds"]}
            res["table"].append(row)
            print(f"   {row['model']} s{row['seed']} it {row['iters']:3d}  obj {row['objective']:11.1f}"
                  f"  attr@2 {row['attr@2']:.3f}  logp {row['logp']:.3f}"
                  f"{'  converged' if row['converged'] else ''}")
    pooled = {k: [r for r in runs if r["lodo"] is None and r["kind"] == k] for k in "MX"}
    if not pooled["M"]:
        return
    R = pooled["M"][0]["R_metrics"]
    frozen = max((r for r in pooled["M"] if r["seed"] < 3 and 30 in r["checkpoints"]),
                 key=lambda r: r["checkpoints"][30]["objective"])
    M30 = frozen["checkpoints"][30]["metrics"]
    rM, cM = best_final(pooled["M"])
    print(f"\n   30-iteration recipe (seeds 0-2): seed {frozen['seed']}, macro attr@2 "
          f"{macro(M30, 'attr@2'):.3f}")
    print(f"   M3L: seed {rM['seed']}, {cM['iters']} it, macro attr@2 "
          f"{macro(cM['metrics'], 'attr@2'):.3f}, logp {macro(cM['metrics'], 'logp'):.3f}; "
          f"markov {macro(mk, 'attr@2'):.3f}, R {macro(R, 'attr@2'):.3f}")
    print("   per dataset attr@2: " + "  ".join(
        f"{d} M3 {M30[d]['attr@2'].mean():.3f} -> M3L {cM['metrics'][d]['attr@2'].mean():.3f}"
        for d in TOP2))
    print("\n== paired differences on dev")
    res["pairs"] = {"M3L-M3": show_pair("M3L - M3 (frozen)", cM["metrics"], M30, subj),
                    "M3L-R": show_pair("M3L - R", cM["metrics"], R, subj),
                    "M3L-markov": show_pair("M3L - markov", cM["metrics"], mk, subj)}
    if pooled["X"]:
        rX, cX = best_final(pooled["X"])
        print(f"   X3L: seed {rX['seed']}, {cX['iters']} it, macro attr@2 "
              f"{macro(cX['metrics'], 'attr@2'):.3f}")
        res["pairs"]["M3L-X3L"] = show_pair("M3L - X3L", cM["metrics"], cX["metrics"], subj)
    print("\n== leave-one-domain-out under the long budget (dev attr@2 on the held-out domain)")
    res["lodo"] = {}
    for dom in ("hotel", "tax"):
        lr = [r for r in runs if r["lodo"] == dom]
        if not lr:
            continue
        for r in lr:
            print("   " + f"{dom} s{r['seed']}: " + "  ".join(
                f"it {c['iters']} obj {c['objective']:.0f} attr@2 "
                f"{c['metrics'][dom]['attr@2'].mean():.3f}" for c in r["checkpoints"].values()))
        rl, cl = best_final(lr)
        ci = cluster_ci(cl["metrics"][dom]["attr@2"] - rl["R_metrics"][dom]["attr@2"], subj[dom])
        ci_mk = cluster_ci(cl["metrics"][dom]["attr@2"] - mk[dom]["attr@2"], subj[dom])
        res["lodo"][dom] = {"seed": rl["seed"], "iters": cl["iters"],
                            "M3L-lodo": float(cl["metrics"][dom]["attr@2"].mean()),
                            "R-lodo": float(rl["R_metrics"][dom]["attr@2"].mean()),
                            "markov": float(mk[dom]["attr@2"].mean()),
                            "M3L-lodo - R-lodo": list(ci), "M3L-lodo - markov": list(ci_mk)}
        print(f"   {dom}: M3L-lodo {res['lodo'][dom]['M3L-lodo']:.3f} (seed {rl['seed']}), R-lodo "
              f"{res['lodo'][dom]['R-lodo']:.3f}, markov {res['lodo'][dom]['markov']:.3f}; "
              f"M3L-lodo - R-lodo {fmt(ci)}; - markov {fmt(ci_mk)}")
    (OUT / "em_report.json").write_text(json.dumps(res, indent=2, default=float))


def load_base():
    """Pooled R, the best-objective long-EM M3 fit (M3L), and the dev metrics of both."""
    runs = [em_job("M", s, None) for s in range(4)]
    r, c = best_final(runs)
    return r["R"], c["model"], c["metrics"], r["R_metrics"]


def frozen_m3():
    """Dev metrics of the short-EM M3 (seeds 0-2, 30 EM iterations, best objective)."""
    runs = [em_job("M", s, None) for s in range(3)]
    return max(runs, key=lambda r: r["checkpoints"][30]["objective"])["checkpoints"][30]["metrics"]


def widen(m, extra):
    """Copy of m with `extra` new features whose weights start at zero (same predictions)."""
    m = copy.deepcopy(m)
    m.w = np.concatenate([m.w, np.zeros(extra)])
    m.z = np.concatenate([m.z, np.zeros((m.K - 1, extra))], axis=1)
    return m


USER_CPS = (30, 60, 120, 200)


def user_job(variant):
    """Warm start at M3L. variant: 'c' (carry-over B), 'u' (user features), 'cu' (both)."""
    def run():
        fit, dev = load()
        _, base, _, _ = load_base()
        m = copy.deepcopy(base)
        if "u" in variant:
            fit = {d: with_user_features(b) for d, b in fit.items()}
            dev_x = {d: with_user_features(b) for d, b in dev.items()}
            m = widen(m, len(USER_FEATURES))
        else:
            dev_x = dev
        if "c" in variant:
            m.B = np.tile(m.p0, (m.K, 1))
        src = [chain_by_subject(fit[d]) for d in NAMES]
        dev_c = {d: chain_by_subject(dev_x[d]) for d in NAMES}

        def score(mm):
            return {d: step_metrics(unchain(mm.predict(dev_c[d]), dev_c[d], dev[d]), dev[d])
                    for d in NAMES}

        start = score(m)
        return {"variant": variant, "start_metrics": start,
                "checkpoints": fit_long(m, src, balanced_weights(src), score, USER_CPS)}

    return cached(f"user_M{K}L_{variant}", run)


def cmd_user(args):
    fit, dev = load()
    subj = {d: subjects_per_step(dev[d]) for d in NAMES}
    R, _, base_m, R_m = load_base()
    res = {}
    with ProcessPoolExecutor(3) as ex:
        jobs = {v: ex.submit(user_job, v) for v in ("c", "u", "cu")}
        fit_u = {d: with_user_features(b) for d, b in fit.items()}
        dev_u = {d: with_user_features(b) for d, b in dev.items()}
        wts = balanced_weights(list(fit.values()))
        Ru = ModeModel(w=np.zeros(len(R.w) + len(USER_FEATURES))).fit(list(fit_u.values()),
                                                                     weights=wts)
        Ru_m = {d: step_metrics(Ru.predict(dev_u[d]), dev[d]) for d in NAMES}
        mk = {d: step_metrics(Markov().fit(fit[d]).predict(dev[d]), dev[d]) for d in NAMES}
        mku = {k: {d: step_metrics(MarkovUser(k).fit(fit[d]).predict(dev[d]), dev[d])
                   for d in NAMES} for k in (1.0, 5.0, 20.0)}
        kbest = max(mku, key=lambda k: macro(mku[k], "attr@2"))
        out = {v: f.result() for v, f in jobs.items()}
    models = {"markov": mk, **{f"markov+user(k={k:g})": m for k, m in mku.items()}, "R": R_m,
              "R+user": Ru_m, "M3": frozen_m3(), "M3L": base_m}
    for v, name in (("c", "M3c"), ("u", "M3+user"), ("cu", "M3c+user")):
        cps = out[v]["checkpoints"]
        last = cps[max(cps)]
        models[name] = last["metrics"]
        assert all(np.allclose(out[v]["start_metrics"][d]["logp"], base_m[d]["logp"])
                   for d in NAMES), "the warm start must reproduce M3L"
        print(f"   {name}: " + "  ".join(f"it {c['iters']} obj {c['objective']:.0f} attr@2 "
                                         f"{macro(c['metrics'], 'attr@2'):.3f}"
                                         for c in cps.values())
              + ("  converged" if last["converged"] else "  (cap)"))
        if "c" in v:
            mm = last["model"]
            print(f"      p0 {np.round(mm.p0, 2).tolist()}  B {np.round(mm.B, 2).tolist()}  "
                  f"T diag {np.round(np.diag(mm.T), 2).tolist()}")
        if "u" in v:
            W = last["model"].W[:, -3:]
            print("      user weights per mode (trans, first, pop): " + str(np.round(W, 2).tolist()))
    print("   R+user weights (trans, first, pop): " + str(np.round(Ru.w[-3:], 2).tolist()))
    print("\n== dev attr@2 per dataset, macro attr@2, macro logp; gamble shows attr@1")
    for name, m in models.items():
        res[name] = {d: {k: float(m[d][k].mean()) for k in ("attr@1", "attr@2", "logp")}
                     for d in NAMES} | {"macro": {k: macro(m, k) for k in ("attr@2", "logp")}}
        print(f"   {name:20s} " + "  ".join(f"{d} {m[d]['attr@2'].mean():.3f}" for d in TOP2)
              + f"  macro {macro(m, 'attr@2'):.3f}  logp {macro(m, 'logp'):.3f}"
              + f"  gamble@1 {m['gamble']['attr@1'].mean():.3f}")
    ctl = f"markov+user(k={kbest:g})"
    print(f"\n== paired differences on dev (control chosen in its favour: {ctl})")
    res["pairs"] = {}
    for a, b in (("M3c", "M3L"), ("M3+user", "M3L"), ("M3c+user", "M3L"), ("M3c+user", "M3+user"),
                 ("M3+user", "M3"), ("M3c+user", "M3"), ("R+user", "R"), (ctl, "markov"), ("M3+user", ctl), ("M3c+user", ctl),
                 ("R+user", ctl), ("M3+user", "R+user")):
        res["pairs"][f"{a}-{b}"] = show_pair(f"{a} - {b}", models[a], models[b], subj)
    (OUT / "user_report.json").write_text(json.dumps(res, indent=2, default=float))


CURVE_N = (0, 2, 5, 10, 20, 50, None)  # None = every fit participant of the target board


def take(b, rows):
    return Batch(b.name, [b.trials[i] for i in rows], b.Phi[rows], b.y[rows], b.mask[rows],
                 b.kmask[rows])


def cmd_curve(args):
    """Dev attr@2 on a held-out domain as R adapts to 0, 2, ... or all of its fit users."""
    fit, dev = load()
    res = {}
    for dom in ("carbon", "hotel", "tax"):
        src = [fit[d] for d in NAMES if DOMAIN[d] != dom]
        wts = balanced_weights(src)
        # shared weights and the spread of the source sites around them
        H = ModeModel(u={b.name: np.zeros(len(ModeModel().w)) for b in src}).fit(src, weights=wts)
        var = np.mean([v ** 2 for v in H.u.values()], axis=0)
        prec = 1.0 / (2.0 * np.maximum(var, 1e-4))
        flat = ModeModel().fit(src, weights=wts)  # R-lodo: pooled over the sources, no offsets
        print(f"== held-out domain {dom}: source offset sd per feature "
              f"{np.round(np.sqrt(var), 2).tolist()}", flush=True)
        for d in (x for x in NAMES if DOMAIN[x] == dom):
            users = sorted({t.subject for t in fit[d].trials})
            subj_of = np.array([t.subject for t in fit[d].trials])
            rows_out = []
            for n in CURVE_N:
                reps = range(1 if n in (0, None) else 5)
                acc = {k: [] for k in ("markov", "R-in", "adapt", "adapt-flat")}
                for rep in reps:
                    pick = users if n is None else list(
                        np.random.default_rng(1000 + rep).permutation(users)[:n])
                    rows = np.flatnonzero(np.isin(subj_of, pick))
                    if len(rows) == 0:
                        preds = {"markov": None, "R-in": None, "adapt": H, "adapt-flat": flat}
                    else:
                        sub = take(fit[d], rows)
                        preds = {"markov": Markov().fit(sub), "R-in": ModeModel().fit([sub])}
                        for key, shared in (("adapt", H), ("adapt-flat", flat)):
                            a = ModeModel(w=shared.w.copy(), u={d: np.zeros(len(shared.w))},
                                          l2_u=prec, freeze_shared=True)
                            preds[key] = a.fit([sub])
                    for key, m in preds.items():
                        if m is None:  # no data: uniform
                            p = dev[d].kmask[:, None, :] * np.ones((1, dev[d].y.shape[1], 1))
                        else:
                            p = m.predict(dev[d])
                        acc[key].append(float(step_metrics(p, dev[d])["attr@2"].mean()))
                row = {"n": len(users) if n is None else n,
                       **{k: (float(np.mean(v)), float(np.std(v))) for k, v in acc.items()}}
                rows_out.append(row)
                print(f"   {d:13s} n={row['n']:3d}  " + "  ".join(
                    f"{k} {row[k][0]:.3f}±{row[k][1]:.3f}" for k in acc), flush=True)
            res[d] = rows_out
    (OUT / "curve_report.json").write_text(json.dumps(res, indent=2, default=float))


def hier_job(lam):
    """M3L with per-dataset offsets on w (L2 `lam`), warm-started at M3L with zero offsets."""
    def run():
        fit, dev = load()
        _, base, _, _ = load_base()
        m = copy.deepcopy(base)
        m.u, m.l2_u = {d: np.zeros(len(m.w)) for d in NAMES}, lam
        src = list(fit.values())

        def score(mm):
            return {d: step_metrics(mm.predict(dev[d]), dev[d]) for d in NAMES}

        return {"lam": lam, "checkpoints": fit_long(m, src, balanced_weights(src), score, USER_CPS)}

    return cached(f"hier_M{K}L_lam{lam:g}", run)


def indomain_job(d, seed):
    """M3 fit on one dataset only, from that dataset's own R."""
    def run():
        fit, dev = load()
        r = ModeModel().fit([fit[d]])

        def score(mm):
            return {d: step_metrics(mm.predict(dev[d]), dev[d])}

        return {"dataset": d, "seed": seed, "R_metrics": score(r),
                "checkpoints": fit_long(init_modes(K, r, seed), [fit[d]], None, score)}

    return cached(f"indomain_M{K}_{d}_s{seed}", run)


def cmd_indomain(args):
    """Only the per-dataset M3 fits used by `hier` (they do not need the long-EM fits)."""
    with ProcessPoolExecutor(args.workers) as ex:
        for f in as_completed([ex.submit(indomain_job, d, s) for d in NAMES for s in range(3)]):
            r = f.result()
            c = r["checkpoints"][max(r["checkpoints"])]
            print(f"  done {r['dataset']} s{r['seed']}: {c['iters']} it, {c['seconds']:.0f}s",
                  flush=True)


def cmd_hier(args):
    fit, dev = load()
    subj = {d: subjects_per_step(dev[d]) for d in NAMES}
    _, _, base_m, R_m = load_base()
    with ProcessPoolExecutor(args.workers) as ex:
        hj = {lam: ex.submit(hier_job, lam) for lam in (1.0, 100.0)}
        ij = {(d, s): ex.submit(indomain_job, d, s) for d in NAMES for s in range(3)}
        src = list(fit.values())
        wts = balanced_weights(src)
        Rh = {lam: ModeModel(u={d: np.zeros(len(ModeModel().w)) for d in NAMES},
                             l2_u=lam).fit(src, weights=wts) for lam in (1.0, 100.0)}
        hier = {lam: f.result() for lam, f in hj.items()}
        ind = {k: f.result() for k, f in ij.items()}
    models = {"markov": {d: step_metrics(Markov().fit(fit[d]).predict(dev[d]), dev[d])
                         for d in NAMES}, "R": R_m, "M3": frozen_m3(), "M3L": base_m, "R-in": {},
              "M3-in": {}}
    for d in NAMES:
        r, c = best_final([ind[(d, s)] for s in range(3)])
        models["R-in"][d], models["M3-in"][d] = r["R_metrics"][d], c["metrics"][d]
        print(f"   M3-in {d}: seed {r['seed']}, {c['iters']} it"
              f"{', converged' if c['converged'] else ' (cap)'}; objectives "
              + ", ".join(f"{ind[(d, s)]['checkpoints'][max(ind[(d, s)]['checkpoints'])]['objective']:.0f}"
                          for s in range(3)))
    for lam in (1.0, 100.0):
        models[f"Rh(l={lam:g})"] = {d: step_metrics(Rh[lam].predict(dev[d]), dev[d]) for d in NAMES}
        cps = hier[lam]["checkpoints"]
        last = cps[max(cps)]
        models[f"M3h(l={lam:g})"] = last["metrics"]
        print(f"   M3h(l={lam:g}): " + "  ".join(
            f"it {c['iters']} obj {c['objective']:.0f} attr@2 {macro(c['metrics'], 'attr@2'):.3f}"
            for c in cps.values()) + ("  converged" if last["converged"] else "  (cap)"))
        print("      offset norm per dataset: " + ", ".join(
            f"{d} {np.linalg.norm(v):.2f}" for d, v in last["model"].u.items()))
    res = {}
    print("\n== dev attr@2 per dataset, macro attr@2, macro logp; gamble shows attr@1")
    for name, m in models.items():
        res[name] = {d: {k: float(m[d][k].mean()) for k in ("attr@1", "attr@2", "logp")}
                     for d in NAMES} | {"macro": {k: macro(m, k) for k in ("attr@2", "logp")}}
        print(f"   {name:14s} " + "  ".join(f"{d} {m[d]['attr@2'].mean():.3f}" for d in TOP2)
              + f"  macro {macro(m, 'attr@2'):.3f}  logp {macro(m, 'logp'):.3f}"
              + f"  gamble@1 {m['gamble']['attr@1'].mean():.3f}")
    best = max((1.0, 100.0), key=lambda lam: macro(models[f"M3h(l={lam:g})"], "attr@2"))
    h = f"M3h(l={best:g})"
    print("\n== paired differences on dev")
    res["pairs"] = {}
    for a, b in ((h, "M3L"), (h, "M3"), (h, "M3-in"), (h, "R-in"), ("M3-in", "R-in"), ("M3-in", "M3L"),
                 (f"Rh(l={best:g})", "R-in"), (h, f"Rh(l={best:g})"), (h, "markov")):
        res["pairs"][f"{a}-{b}"] = show_pair(f"{a} - {b}", models[a], models[b], subj)
    (OUT / "hier_report.json").write_text(json.dumps(res, indent=2, default=float))


def combo_job():
    """M3h + carry-over + the user features, warm-started at M3h."""
    def run():
        fit, dev = load()
        cps = hier_job(100.0)["checkpoints"]
        m = widen(cps[max(cps)]["model"], len(USER_FEATURES))
        m.u = {d: np.concatenate([v, np.zeros(len(USER_FEATURES))]) for d, v in m.u.items()}
        m.B = np.tile(m.p0, (m.K, 1))
        src = [chain_by_subject(with_user_features(fit[d])) for d in NAMES]
        dev_c = {d: chain_by_subject(with_user_features(dev[d])) for d in NAMES}

        def score(mm):
            return {d: step_metrics(unchain(mm.predict(dev_c[d]), dev_c[d], dev[d]), dev[d])
                    for d in NAMES}

        return {"start_metrics": score(m),
                "checkpoints": fit_long(m, src, balanced_weights(src), score, USER_CPS)}

    return cached(f"combo_M{K}h_cu", run)


def cmd_combo(args):
    fit, dev = load()
    subj = {d: subjects_per_step(dev[d]) for d in NAMES}
    hc = hier_job(100.0)["checkpoints"]
    uc = user_job("cu")["checkpoints"]
    out = combo_job()
    cps = out["checkpoints"]
    last = cps[max(cps)]
    assert all(np.allclose(out["start_metrics"][d]["logp"], hc[max(hc)]["metrics"][d]["logp"])
               for d in NAMES), "the warm start must reproduce M3h"
    print("   M3h+c+user: " + "  ".join(
        f"it {c['iters']} obj {c['objective']:.0f} attr@2 {macro(c['metrics'], 'attr@2'):.3f}"
        for c in cps.values()) + ("  converged" if last["converged"] else "  (cap)"))
    fit_u = {d: with_user_features(b) for d, b in fit.items()}
    dev_u = {d: with_user_features(b) for d, b in dev.items()}
    dim = next(iter(fit_u.values())).Phi.shape[-1]
    Rhu = ModeModel(w=np.zeros(dim), u={d: np.zeros(dim) for d in NAMES}, l2_u=100.0).fit(
        list(fit_u.values()), weights=balanced_weights(list(fit_u.values())))
    models = {"markov": {d: step_metrics(Markov().fit(fit[d]).predict(dev[d]), dev[d])
                         for d in NAMES},
              "markov+user(k=1)": {d: step_metrics(MarkovUser(1.0).fit(fit[d]).predict(dev[d]),
                                                   dev[d]) for d in NAMES},
              "M3": frozen_m3(), "M3c+user": uc[max(uc)]["metrics"],
              "M3h": hc[max(hc)]["metrics"],
              "Rh+user": {d: step_metrics(Rhu.predict(dev_u[d]), dev[d]) for d in NAMES},
              "M3h+c+user": last["metrics"]}
    res = {}
    print("\n== dev attr@2 per dataset, macro attr@2, macro logp; gamble shows attr@1")
    for name, m in models.items():
        res[name] = {d: {k: float(m[d][k].mean()) for k in ("attr@1", "attr@2", "logp")}
                     for d in NAMES} | {"macro": {k: macro(m, k) for k in ("attr@2", "logp")}}
        print(f"   {name:18s} " + "  ".join(f"{d} {m[d]['attr@2'].mean():.3f}" for d in TOP2)
              + f"  macro {macro(m, 'attr@2'):.3f}  logp {macro(m, 'logp'):.3f}"
              + f"  gamble@1 {m['gamble']['attr@1'].mean():.3f}")
    print("\n== paired differences on dev")
    res["pairs"] = {}
    for b in ("M3h", "M3c+user", "Rh+user", "markov+user(k=1)", "M3", "markov"):
        res["pairs"][f"M3h+c+user-{b}"] = show_pair(f"M3h+c+user - {b}", models["M3h+c+user"],
                                                    models[b], subj)
    res["pairs"]["Rh+user-markov+user(k=1)"] = show_pair(
        "Rh+user - markov+user", models["Rh+user"], models["markov+user(k=1)"], subj)
    (OUT / "combo_report.json").write_text(json.dumps(res, indent=2, default=float))


USE_BINS = ((1, 1), (2, 3), (4, 6), (7, 12), (13, 24), (25, 10 ** 6))


def use_rank(b):
    """Per step: the 1-based index of its trial among the participant's own trials."""
    rank = np.zeros(len(b.trials), dtype=int)
    by_subj = {}
    for i, t in enumerate(b.trials):
        by_subj.setdefault(t.subject, []).append(i)
    for rows in by_subj.values():
        for r, i in enumerate(sorted(rows, key=lambda i: float(
                b.trials[i].trial_id.rsplit("/", 1)[1]))):
            rank[i] = r + 1
    return np.broadcast_to(rank[:, None], b.y.shape)[b.mask]


def cmd_usage(args):
    """Dev accuracy by the participant's trial index, from the cached fits (no refit)."""
    fit, dev = load()
    last = lambda cps: cps[max(cps)]["metrics"]
    models = {"markov": None, "markov+user": None, "M3": frozen_m3(),
              "M3h": last(hier_job(100.0)["checkpoints"]),
              "M3c+user": last(user_job("cu")["checkpoints"]),
              "M3h+c+user": last(combo_job()["checkpoints"])}
    res = {}
    for d, key in (("hotel", "attr@2"), ("tax", "attr@2"), ("gamble", "attr@1")):
        b = dev[d]
        models["markov"] = {d: step_metrics(Markov().fit(fit[d]).predict(b), b)}
        models["markov+user"] = {d: step_metrics(MarkovUser(1.0).fit(fit[d]).predict(b), b)}
        step_rank = use_rank(b)
        print(f"== {d} ({key}) by the participant's trial index")
        print("   " + f"{'model':12s}" + "".join(
            f"{(str(lo) if lo == hi else f'{lo}-{hi}' if hi < 10 ** 6 else f'{lo}+'):>8s}"
            for lo, hi in USE_BINS))
        res[d] = {"steps": [int(((step_rank >= lo) & (step_rank <= hi)).sum())
                            for lo, hi in USE_BINS]}
        for name, m in models.items():
            vals = [float(m[d][key][(step_rank >= lo) & (step_rank <= hi)].mean())
                    if ((step_rank >= lo) & (step_rank <= hi)).any() else float("nan")
                    for lo, hi in USE_BINS]
            res[d][name] = vals
            print("   " + f"{name:12s}" + "".join(f"{v:8.3f}" for v in vals))
        print("   " + f"{'steps':12s}" + "".join(f"{n:8d}" for n in res[d]["steps"]))
    (OUT / "usage_report.json").write_text(json.dumps(res, indent=2, default=float))


HIST_VARIANTS = {"split": None, "backoff(k=1)": 1.0, "backoff(k=5)": 5.0, "backoff(k=20)": 20.0}


def hist_batches(fit, dev, kappa):
    return ({d: with_history_features(fit[d], fit[d], kappa, loso=True) for d in NAMES},
            {d: with_history_features(dev[d], fit[d], kappa) for d in NAMES})


def refine_job(variant):
    """M3h + carry-over + the history features of `variant`, warm-started at M3h."""
    def run():
        fit, dev = load()
        fit_h, dev_h = hist_batches(fit, dev, HIST_VARIANTS[variant])
        cps = hier_job(100.0)["checkpoints"]
        extra = next(iter(fit_h.values())).Phi.shape[-1] - len(cps[max(cps)]["model"].w)
        m = widen(cps[max(cps)]["model"], extra)
        m.u = {d: np.concatenate([v, np.zeros(extra)]) for d, v in m.u.items()}
        m.B = np.tile(m.p0, (m.K, 1))
        src = [chain_by_subject(fit_h[d]) for d in NAMES]
        dev_c = {d: chain_by_subject(dev_h[d]) for d in NAMES}

        def score(mm):
            return {d: step_metrics(unchain(mm.predict(dev_c[d]), dev_c[d], dev[d]), dev[d])
                    for d in NAMES}

        return {"variant": variant, "start_metrics": score(m),
                "checkpoints": fit_long(m, src, balanced_weights(src), score, USER_CPS)}

    return cached(f"refine_M{K}h_c_{variant}", run)


def cmd_refine(args):
    fit, dev = load()
    subj = {d: subjects_per_step(dev[d]) for d in NAMES}
    wts = balanced_weights(list(fit.values()))

    def fit_rh(fb, db):
        dim = next(iter(fb.values())).Phi.shape[-1]
        m = ModeModel(w=np.zeros(dim), u={d: np.zeros(dim) for d in NAMES}, l2_u=100.0).fit(
            list(fb.values()), weights=wts)
        return m, {d: step_metrics(m.predict(db[d]), dev[d]) for d in NAMES}

    last = lambda cps: cps[max(cps)]["metrics"]
    models = {"markov": {d: step_metrics(Markov().fit(fit[d]).predict(dev[d]), dev[d])
                         for d in NAMES},
              "markov+user": {d: step_metrics(MarkovUser(1.0).fit(fit[d]).predict(dev[d]), dev[d])
                              for d in NAMES},
              "M3h": last(hier_job(100.0)["checkpoints"]),
              "M3h+c+user": last(combo_job()["checkpoints"])}
    _, models["Rh+user"] = fit_rh({d: with_user_features(b) for d, b in fit.items()},
                                  {d: with_user_features(b) for d, b in dev.items()})
    flat = {}
    for v, kappa in HIST_VARIANTS.items():
        m, models[f"Rh+{v}"] = fit_rh(*hist_batches(fit, dev, kappa))
        flat[v] = macro(models[f"Rh+{v}"], "attr@2")
        n_new = 3 if kappa is not None else 9
        print(f"   Rh+{v}: macro attr@2 {flat[v]:.4f}; history weights "
              f"{np.round(m.w[-n_new:], 2).tolist()}", flush=True)
    best = max(flat, key=flat.get)
    print(f"   selected variant: {best}", flush=True)
    out = refine_job(best)
    cps = out["checkpoints"]
    assert all(np.allclose(out["start_metrics"][d]["logp"], models["M3h"][d]["logp"])
               for d in NAMES), "the warm start must reproduce M3h"
    new = "M3h+c+hist"
    models[new] = last(cps)
    print(f"   {new} ({best}): " + "  ".join(
        f"it {c['iters']} obj {c['objective']:.0f} attr@2 {macro(c['metrics'], 'attr@2'):.3f}"
        for c in cps.values()) + ("  converged" if cps[max(cps)]["converged"] else "  (cap)"))
    mm = cps[max(cps)]["model"]
    n_new = 3 if HIST_VARIANTS[best] is not None else 9
    print(f"      history weights per mode {np.round(mm.W[:, -n_new:], 2).tolist()}")
    res = {"selected": best, "flat_macro": flat}
    print("\n== dev attr@2 per dataset, macro attr@2, macro logp; gamble shows attr@1")
    for name, m in models.items():
        res[name] = {d: {k: float(m[d][k].mean()) for k in ("attr@1", "attr@2", "logp")}
                     for d in NAMES} | {"macro": {k: macro(m, k) for k in ("attr@2", "logp")}}
        print(f"   {name:18s} " + "  ".join(f"{d} {m[d]['attr@2'].mean():.3f}" for d in TOP2)
              + f"  macro {macro(m, 'attr@2'):.3f}  logp {macro(m, 'logp'):.3f}"
              + f"  gamble@1 {m['gamble']['attr@1'].mean():.3f}")
    print("\n== paired differences on dev")
    res["pairs"] = {}
    for a, b in ((new, "M3h+c+user"), (new, "M3h"), (new, f"Rh+{best}"), (new, "markov+user"),
                 (new, "markov"), (f"Rh+{best}", "Rh+user"), (f"Rh+{best}", "markov+user")):
        res["pairs"][f"{a}-{b}"] = show_pair(f"{a} - {b}", models[a], models[b], subj)
    res["use"] = {}
    shown = ("markov", "markov+user", "M3h", "M3h+c+user", f"Rh+{best}", new)
    for d, key in (("hotel", "attr@2"), ("tax", "attr@2"), ("gamble", "attr@1")):
        rank = use_rank(dev[d])
        print(f"\n== {d} ({key}) by the participant's trial index")
        print("   " + f"{'model':18s}" + "".join(
            f"{(str(lo) if lo == hi else f'{lo}-{hi}' if hi < 10 ** 6 else f'{lo}+'):>8s}"
            for lo, hi in USE_BINS))
        res["use"][d] = {}
        for name in shown:
            vals = [float(models[name][d][key][(rank >= lo) & (rank <= hi)].mean())
                    if ((rank >= lo) & (rank <= hi)).any() else float("nan")
                    for lo, hi in USE_BINS]
            res["use"][d][name] = vals
            print("   " + f"{name:18s}" + "".join(f"{v:8.3f}" for v in vals))
    # the first tax trial and hotel trials 4-6, with participant-cluster CIs
    for d, (lo, hi), a, b in (("tax", (1, 1), new, "markov"), ("tax", (1, 1), new, "M3h+c+user"),
                              ("hotel", (4, 6), new, "M3h"), ("hotel", (4, 6), new, "M3h+c+user")):
        sel = (use_rank(dev[d]) >= lo) & (use_rank(dev[d]) <= hi)
        ci = cluster_ci((models[a][d]["attr@2"] - models[b][d]["attr@2"])[sel], subj[d][sel])
        res["pairs"][f"{d}[{lo}-{hi}] {a}-{b}"] = list(ci)
        print(f"   {d} trials {lo}-{hi}: {a} - {b} {fmt(ci)}")
    (OUT / "refine_report.json").write_text(json.dumps(res, indent=2, default=float))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("em")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(fn=cmd_em)
    sub.add_parser("em-report").set_defaults(fn=cmd_em_report)
    sub.add_parser("user").set_defaults(fn=cmd_user)
    sub.add_parser("curve").set_defaults(fn=cmd_curve)
    sub.add_parser("combo").set_defaults(fn=cmd_combo)
    sub.add_parser("usage").set_defaults(fn=cmd_usage)
    sub.add_parser("refine").set_defaults(fn=cmd_refine)
    p = sub.add_parser("indomain")
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(fn=cmd_indomain)
    p = sub.add_parser("hier")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(fn=cmd_hier)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
