"""Fit and score the attribute-need models on public information-search data.

Fits the baselines, the pooled feature model R, the mode models M_K and the memoryless
controls X_K, plus leave-one-domain-out and in-domain references.

    uv run python -I scripts/model/train.py [--ks 2 3] [--seeds 0 1 2] [--split dev]

Fits on the fit split, scores on dev. --split test is refused unless --confirm-test is given,
and refused when the test result file already exists.
"""

import argparse
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from mindreader.infosearch.data import load_all, split_of
from mindreader.infosearch.models import (
    FEATURES,
    Batch,
    Frequency,
    Markov,
    ModeModel,
    Popularity,
    Recency,
    Uniform,
    balanced_weights,
    cluster_ci,
    init_modes,
    macro_ci,
    step_metrics,
    subjects_per_step,
)

OUT = Path(__file__).resolve().parents[2] / "outputs"
DOMAIN = {"hotel": "hotel", "carbon_milk": "carbon", "carbon_bread": "carbon", "tax": "tax",
          "gamble": "gamble"}
NO_TOP2 = {"gamble"}  # 2 attributes: attr@2 is trivially 1, excluded from the attr@2 macro
METRICS = ("attr@1", "attr@2", "logp")


def fit_best(K, mless, ranker, batches, seeds, log, tag):
    best = None
    for sd in seeds:
        t = time.perf_counter()
        m = init_modes(K, ranker, sd, memoryless=mless).fit(batches,
                                                           weights=balanced_weights(batches))
        log[f"{tag}/s{sd}"] = {k: v for k, v in m.fit_info.items() if k != "history"} | {
            "seconds": time.perf_counter() - t}
        print(f"    {tag}/s{sd}: {m.fit_info['iters']} it, obj {m.fit_info['objective']:.1f}, "
              f"{time.perf_counter() - t:.0f}s", flush=True)
        if best is None or m.fit_info["objective"] > best.fit_info["objective"]:
            best = m
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--no-lodo", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.split == "test" and (not args.confirm_test
                                 or (OUT / f"infosearch_test{args.tag}.json").exists()):
        raise SystemExit("the test split is scored once: pass --confirm-test "
                         "(refused if its output exists)")
    t_all = time.perf_counter()
    trials = load_all()
    names = sorted(DOMAIN)
    fit = {d: Batch.build(d, [t for t in trials if t.dataset == d and split_of(t.subject) == "fit"])
           for d in names}
    ev = {d: Batch.build(d, [t for t in trials if t.dataset == d
                             and split_of(t.subject) == args.split]) for d in names}
    print("[infosearch] " + ", ".join(f"{d} fit {fit[d].n_steps} / {args.split} {ev[d].n_steps}"
                                      for d in names), flush=True)

    log, models = {}, defaultdict(dict)  # models[name][dataset]
    for d in names:
        models["uniform"][d] = Uniform()
        models["popularity"][d] = Popularity().fit(fit[d])
        models["markov"][d] = Markov().fit(fit[d])
        models["frequency"][d] = Frequency()
        models["recency"][d] = Recency()

    print("  pooled fits", flush=True)
    t = time.perf_counter()
    R = ModeModel().fit(list(fit.values()), weights=balanced_weights(list(fit.values())))
    log["R"] = {"objective": R.fit_info["objective"], "seconds": time.perf_counter() - t}
    for d in names:
        models["R"][d] = R
    pooled = {"R": R}
    for K in args.ks:
        for mless, tag in ((False, "M"), (True, "X")):
            m = fit_best(K, mless, R, list(fit.values()), args.seeds, log, f"{tag}{K}")
            pooled[f"{tag}{K}"] = m
            for d in names:
                models[f"{tag}{K}"][d] = m

    if not args.no_lodo:
        print("  leave-one-domain-out fits", flush=True)
        for dom in sorted(set(DOMAIN.values())):
            src = [fit[d] for d in names if DOMAIN[d] != dom]
            r = ModeModel().fit(src, weights=balanced_weights(src))
            tgt = [d for d in names if DOMAIN[d] == dom]
            for d in tgt:
                models["R-lodo"][d] = r
            for K in args.ks:
                m = fit_best(K, False, r, src, args.seeds[:1], log, f"M{K}-lodo-{dom}")
                for d in tgt:
                    models[f"M{K}-lodo"][d] = m
        print("  in-domain R (reference)", flush=True)
        for d in names:
            models["R-in"][d] = ModeModel().fit([fit[d]])

    rows = defaultdict(dict)  # rows[model][dataset] = per-step metrics
    for mname, per in models.items():
        for d, m in per.items():
            rows[mname][d] = step_metrics(m.predict(ev[d]), ev[d])
    subj = {d: subjects_per_step(ev[d]) for d in names}

    res = {}
    print(f"\n== {args.split}: attr@1 / attr@2 / logp per dataset, then macro")
    print(f"   {'model':12s} " + "  ".join(f"{d:>22s}" for d in names) + f"  {'macro':>22s}")
    for mname in models:
        cells, mac = [], defaultdict(list)
        for d in names:
            r = {k: float(rows[mname][d][k].mean()) for k in METRICS}
            res[f"{mname}/{d}"] = r
            cells.append(f"{r['attr@1']:.3f}/{r['attr@2']:.3f}/{r['logp']:.2f}")
            for k in METRICS:
                if not (k == "attr@2" and d in NO_TOP2):
                    mac[k].append(r[k])
        res[f"{mname}/macro"] = {k: float(np.mean(v)) for k, v in mac.items()}
        m_ = res[f"{mname}/macro"]
        print(f"   {mname:12s} " + "  ".join(f"{c:>22s}" for c in cells)
              + f"  {m_['attr@1']:.3f}/{m_['attr@2']:.3f}/{m_['logp']:.2f}".rjust(24))

    cis = {}
    pairs = [(f"M{K}", "markov") for K in args.ks] + [(f"M{K}", "R") for K in args.ks] + \
            [(f"M{K}", f"X{K}") for K in args.ks] + [("R", "markov"), ("R", "recency")]
    if not args.no_lodo:
        pairs += [(f"M{K}-lodo", f"M{K}") for K in args.ks] + \
                 [(f"M{K}-lodo", "markov") for K in args.ks] + [("R-lodo", "R-in"),
                                                                ("R-lodo", "markov")]
    print("\n== paired differences (participant-cluster bootstrap), attr@2 and logp")
    for a, b in pairs:
        line = []
        for d in names:
            for k in ("attr@2", "logp"):
                ci = cluster_ci(rows[a][d][k] - rows[b][d][k], subj[d])
                cis[f"{a}-{b}/{d}/{k}"] = ci
            ci = cis[f"{a}-{b}/{d}/attr@2"]
            line.append(f"{d} {ci[0]:+.3f} [{ci[1]:+.3f},{ci[2]:+.3f}]")
        print(f"   {a:>9s} - {b:9s} " + "  ".join(line))

    print("\n== dataset-macro differences (attr@2 excludes gamble; logp includes it)")
    macro_pairs = [p for p in pairs if p[0] in rows and p[1] in rows]
    for a, b in macro_pairs:
        out = []
        for k in ("attr@2", "logp"):
            ds = [d for d in names if not (k == "attr@2" and d in NO_TOP2)]
            ci = macro_ci({d: rows[a][d][k] - rows[b][d][k] for d in ds},
                          {d: subj[d] for d in ds}, DOMAIN)
            cis[f"{a}-{b}/macro/{k}"] = ci
            out.append(f"{k} {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]")
        print(f"   {a:>9s} - {b:9s} " + "  ".join(out))
    if len(args.ks) == 1:
        K = args.ks[0]
        gates, open_gate = [], True
        for claim, other in (("system", "markov"), ("latent structure", "R"),
                             ("memory", f"X{K}")):
            ci = cis[f"M{K}-{other}/macro/attr@2"]
            passed = ci[1] > 0
            status = ("supported" if open_gate and passed else "not supported" if open_gate
                      else "secondary (earlier question failed)")
            gates.append({"claim": claim, "vs": other, "attr@2": ci, "status": status})
            open_gate = open_gate and passed
        print(f"\n== fixed-sequence questions (M{K}, macro attr@2)")
        for g in gates:
            c = g["attr@2"]
            print(f"   {g['claim']:17s} M{K} - {g['vs']:7s} {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]  "
                  f"{g['status']}")
        cis["gates"] = gates

    print("\n== pooled weights")
    for name, m in pooled.items():
        W = m.W
        for k in range(W.shape[0]):
            top = sorted(zip(FEATURES, W[k]), key=lambda x: -abs(x[1]))[:6]
            occ = f" p0 {np.round(m.p0, 2).tolist()} T diag {np.round(np.diag(m.T), 2).tolist()}" \
                if m.K > 1 and k == 0 else ""
            print(f"   {name}[{k}]: " + ", ".join(f"{n} {v:+.2f}" for n, v in top) + occ)

    OUT.mkdir(exist_ok=True)
    stem = f"infosearch_{args.split}{args.tag}"
    with open(OUT / f"{stem}_models.pkl", "wb") as fh:
        pickle.dump({"pooled": pooled, "log": log}, fh)
    (OUT / f"{stem}.json").write_text(json.dumps({"results": res, "cis": cis, "fits": log},
                                                 indent=2, default=float))
    print(f"\nwrote {OUT / stem}.json ({time.perf_counter() - t_all:.0f}s)")


if __name__ == "__main__":
    main()
