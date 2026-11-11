"""Holdout site for the information-search models.

Krueger, Callaway, Gul, Griffiths & Lieder (2024), "Identifying resource-rational heuristics
for risky choice": a Mouselab board of 6 gambles x 4 outcomes; a click reveals one payoff at a
cost that differs between participants. Files from
github.com/fredcallaway/rational-heuristics-risky-choice (data/human/1.0 and 2.3), kept under
data/raw/infosearch/riskyheur_krueger (gitignored, not redistributed).

Encoding. The attribute is the outcome (the row an interface would promote across all
gambles); the alternative is the gamble. A click index i is cell (outcome i // 6, gamble
i % 6), as in the authors' process_data.py (`np.arange(24).reshape((4, 6))`). Only the test
block is used (20 trials per participant); trials without a click have no step to predict
and are dropped, as for hotel.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from mindreader.infosearch.data import Trial
from mindreader.infosearch.models import (
    Batch,
    Markov,
    MarkovUser,
    ModeModel,
    chain_by_subject,
    init_modes,
    step_metrics,
    unchain,
    with_history_features,
)

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "infosearch" / "riskyheur_krueger"
NAME = "risky6x4"
N_ALTS, N_ATTRS = 6, 4
SPLIT_SEED = 20261110
L2_U = 100.0  # L2 penalty on the site offset, chosen on the dev split


def load_krueger(exp: str = "1.0", by: str = "row") -> list[Trial]:
    """Test-block trials with at least one click.

    by="row" (primary): attribute identity = display row of the outcome.
    by="prob" (secondary): attribute k = the outcome with the k-th highest displayed
    probability (ties by display row); the display row is kept in `pos`, as for the rotated
    carbon boards."""
    import pandas as pd

    df = pd.read_csv(RAW / exp / "trials.csv", low_memory=False)
    df = df[df["block"] == "test"]
    if df.groupby("pid")["trial_index"].apply(lambda s: s.duplicated().any()).any():
        raise ValueError("trial_index is not unique within a participant's test block")
    out = []
    for r in df.itertuples(index=False):
        cells = np.array(json.loads(r.clicks), dtype=int)
        if len(cells) == 0:
            continue
        attr, alt = cells // N_ALTS, cells % N_ALTS
        probs = np.array(json.loads(r.probabilities), dtype=float)
        pos = None
        if by == "prob":
            order = np.argsort(-probs, kind="stable")  # order[k] = display row of attribute k
            rank = np.empty(N_ATTRS, dtype=int)
            rank[order] = np.arange(N_ATTRS)
            attr, pos = rank[attr], order
        elif by != "row":
            raise ValueError(by)
        meta = {"exp": exp, "cost": float(r.cost), "alpha": float(r.alpha),
                "sigma": float(r.sigma), "display_ev": bool(getattr(r, "display_ev", False))}
        out.append(Trial(NAME, f"risky{exp}/{int(r.pid)}",
                         f"{NAME}/{exp}/{int(r.pid)}/{int(r.trial_index) + 1}", N_ALTS,
                         [f"outcome{k}" for k in range(N_ATTRS)], np.stack([alt, attr], axis=1),
                         meta, pos))
    return out


def role_of(subject: str, seed: int = SPLIT_SEED) -> str:
    """'site' (earlier users of the site) or 'eval', 50/50 by hash."""
    h = int(hashlib.sha256(f"{seed}|{subject}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "site" if h < 0.5 else "eval"


def structure(trials: list[Trial]) -> dict:
    """Participant, trial and acquisition counts; no statistic of the acquisition order."""
    subj = {t.subject for t in trials}
    n = np.array([len(t.clicks) for t in trials])
    by_cost: dict[float, set] = {}
    for t in trials:
        by_cost.setdefault(t.meta["cost"], set()).add(t.subject)
    return {"participants_with_a_click": len(subj), "trials_with_a_click": len(trials),
            "acquisitions": int(n.sum()), "acquisitions_per_trial_median": float(np.median(n)),
            "acquisitions_per_trial_max": int(n.max()),
            "participants_by_cost": {k: len(v) for k, v in sorted(by_cost.items())},
            "site_participants": sum(role_of(s) == "site" for s in subj),
            "eval_participants": sum(role_of(s) == "eval" for s in subj)}


def _site_offset(shared: ModeModel, batch: Batch, n_iter: int = 200) -> ModeModel:
    """The site's offset on the shared weights, MAP with every shared parameter fixed."""
    m = copy.deepcopy(shared)
    m.u, m.l2_u, m.freeze_shared = {NAME: np.zeros(len(m.w))}, L2_U, True
    return m.fit([batch], n_iter=n_iter, tol=1e-6)


def score_site(site: list[Trial], ev: list[Trial], shared: dict, in_domain_modes: bool = True,
               seeds=(0, 1, 2)) -> dict:
    """Per-step metrics on `ev` for every model compared on the holdout site.

    `site` plays the earlier users of the site: baselines, site statistics and the site's
    offset are fit on it only. `shared` holds the pretrained models 'R', 'M3', 'Rh+split' and
    'M3h+c+hist'; they are copied, never modified."""
    site_b, ev_b = Batch.build(NAME, site), Batch.build(NAME, ev)
    site_h = with_history_features(site_b, site_b, None, loso=True)
    ev_h = with_history_features(ev_b, site_b, None)
    site_c, ev_c = chain_by_subject(site_h), chain_by_subject(ev_h)
    dim = site_h.Phi.shape[-1]
    preds, info = {}, {}

    preds["markov"] = Markov().fit(site_b).predict(ev_b)
    preds["markov+user"] = MarkovUser(1.0).fit(site_b).predict(ev_b)
    preds["R-in"] = ModeModel().fit([site_b]).predict(ev_b)
    rin = ModeModel(w=np.zeros(dim)).fit([site_h])
    preds["R-in+split"] = rin.predict(ev_h)

    rh = _site_offset(shared["Rh+split"], site_h)
    preds["Rh+split"] = rh.predict(ev_h)
    mh = _site_offset(shared["M3h+c+hist"], site_c)
    preds["M3h+c+hist"] = unchain(mh.predict(ev_c), ev_c, ev_b)
    info["M3h+c+hist"] = {k: mh.fit_info[k] for k in ("iters", "objective", "converged")} | {
        "offset_norm": float(np.linalg.norm(mh.u[NAME]))}
    info["Rh+split"] = {"offset_norm": float(np.linalg.norm(rh.u[NAME]))}

    preds["R (no site data)"] = shared["R"].predict(ev_b)
    preds["M3 (no site data)"] = shared["M3"].predict(ev_b)

    if in_domain_modes:  # the system fit on this site alone, no shared parameters
        best = None
        for sd in seeds:
            m = init_modes(3, rin, sd)
            m.B = np.full((3, 3), 1.0 / 3.0)
            m.fit([site_c], n_iter=400, tol=1e-6)
            if best is None or m.fit_info["objective"] > best.fit_info["objective"]:
                best = m
        preds["M3-in+c+split"] = unchain(best.predict(ev_c), ev_c, ev_b)
        info["M3-in+c+split"] = {k: best.fit_info[k] for k in ("iters", "objective", "converged")}

    subj = np.array([t.subject for t in ev_b.trials])
    # 1-based index of the trial in the participant's test block (trials without a click count)
    rank = np.array([int(t.trial_id.rsplit("/", 1)[1]) for t in ev_b.trials])
    return {"metrics": {k: step_metrics(p, ev_b) for k, p in preds.items()}, "info": info,
            "subject": np.broadcast_to(subj[:, None], ev_b.y.shape)[ev_b.mask],
            "trial_rank": np.broadcast_to(rank[:, None], ev_b.y.shape)[ev_b.mask],
            "cost": np.broadcast_to(np.array([t.meta["cost"] for t in ev_b.trials])[:, None],
                                    ev_b.y.shape)[ev_b.mask],
            "n_steps": ev_b.n_steps, "n_site_steps": site_b.n_steps}
