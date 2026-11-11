"""Public process-tracing datasets as (alternative, attribute) acquisition sequences.

Each trial is one decision in an alternatives x attributes information board (Mouselab-style):
the participant opens cells one at a time. The need to predict is the attribute looked up
next; promoting an attribute = revealing that row for every alternative.

hotel   He et al., "Information search in hotel choice", OSF 7a2hu (exp1_data.RData):
        2 hotels x 5 attributes (price, location, services, facilities, cleanliness),
        100 participants x ~49 trials. Cells 1..10 = (b0, b1, c0, c1, ..., f1): attribute
        (k-1)//2, option (k-1)%2. Sequences as preprocessed by the authors.
carbon  Lemken et al., "Carbon labels and nudges in information search strategies for food
        products", OSF 7f69z (idm2023.dta): 4 products x 25 attribute rows, one milk and
        one bread board per participant. Cell_r_c: display row r (2..26), product column c.
        A click opens the whole attribute row (the authors' idm_long.do: the product field is
        "irrelevant if IDM understood"), so a board is a sequence over 25 attributes with one
        effective alternative. For milk boards with milk_random == 1 the display order of rows
        2-9 was rotated; attribute identity is recoded as in idm_long.do (raw row 9 -> CO2 =
        attribute 2, raw rows 2-8 -> attributes 3-9) and the display row is kept in `pos`.
tax     Kogler et al., "Information processing in tax decisions: a MouselabWEB study",
        OSF h3ja6 (full process data): one option (pay / evade), 4 attribute boxes
        (income, tax, probability, fine) or 6 with the two expected-value boxes; 109
        participants x 24 rounds. Hover acquisitions shorter than 200 ms are dropped
        (the usual MouselabWEB rule); decision clicks end the sequence.
gamble  He et al., "Information search dynamics in risky choice versus intertemporal choice",
        OSF g39tf (exp1-3_data.RData): 2 options x 2 attributes (outcome; probability in risk
        trials, delay in time trials), 144 participants. Cells 1-4: option (k-1)//2, attribute
        (k-1)%2, as in the authors' search_model_exps1&2.R. With 2 attributes, attr@2 is
        trivially 1, so this dataset is an auxiliary training source.

None of these files are redistributed; they stay under data/raw/infosearch (gitignored).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "infosearch"
CACHE = ROOT / "data" / "processed" / "infosearch_trials.pkl"
TAX_MIN_MS = 200
HOTEL_ATTRS = ["price", "location", "services", "facilities", "cleanliness"]
TAX_ATTRS = ["income", "tax", "prob", "fine", "ev sure", "ev risky"]


@dataclass
class Trial:
    dataset: str
    subject: str  # dataset-qualified participant id
    trial_id: str
    n_alts: int
    attrs: list[str]  # attribute names (row labels) available on this board
    clicks: np.ndarray  # int [T, 2]: (alternative, attribute index into attrs)
    meta: dict = field(default_factory=dict)
    pos: np.ndarray | None = None  # int [n_attrs]: display row of each attribute (None = index)

    def positions(self) -> np.ndarray:
        return np.arange(self.n_attrs) if self.pos is None else self.pos

    @property
    def n_attrs(self) -> int:
        return len(self.attrs)


def load_hotel() -> list[Trial]:
    import pyreadr

    df = pyreadr.read_r(str(RAW / "hotel_7a2hu" / "exp1_data.RData"))["search_data"]
    cols = sorted((c for c in df.columns if c.startswith("search_traj_")),
                  key=lambda c: int(c.rsplit("_", 1)[1]))
    out = []
    for _, r in df.iterrows():
        v = r[cols].to_numpy(dtype=float)
        v = np.rint(v[~np.isnan(v)]).astype(int)
        seq = [int(x) for x in v if 1 <= x <= 10][: int(r["num_searches"])]  # 0 = padding
        if not seq:
            continue
        k = np.array(seq) - 1
        clicks = np.stack([k % 2, k // 2], axis=1)
        out.append(Trial("hotel", f"hotel/{int(r['subject'])}", f"hotel/{int(r['subject'])}/"
                         f"{int(r['task'])}/{int(r['task_order'])}", 2, list(HOTEL_ATTRS), clicks,
                         {"task": int(r["task"])}))
    return out


def load_carbon() -> list[Trial]:
    import pandas as pd

    df = pd.read_stata(RAW / "carbon_7f69z" / "idm2023.dta",
                       columns=["id", "click_no", "Clicks_milk", "Clicks_bread", "milk_random"],
                       convert_categoricals=False)
    rot = {r: r + 1 for r in range(2, 9)} | {9: 2}  # raw display row -> attribute id
    out = []
    for cat in ("milk", "bread"):
        c = df[["id", "click_no", "milk_random", f"Clicks_{cat}"]].rename(
            columns={f"Clicks_{cat}": "cell"})
        c = c[c["cell"].astype(str).str.startswith("Cell_")]
        rc = c["cell"].str.extract(r"Cell_(\d+)_(\d+)").astype(int)
        c = c.assign(row=rc[0]).sort_values(["id", "click_no"])
        for pid, g in c.groupby("id"):
            rotated = cat == "milk" and int(g["milk_random"].iloc[0]) == 1
            attr = np.array([rot.get(r, r) if rotated else r for r in g["row"]]) - 2
            pos = np.arange(25)
            if rotated:  # pos[attribute] = display row
                pos = np.array([next(r for r in range(2, 27) if rot.get(r, r) == a + 2) - 2
                                for a in range(25)])
            clicks = np.stack([np.zeros(len(attr), dtype=int), attr], axis=1)
            out.append(Trial(f"carbon_{cat}", f"carbon/{int(pid)}", f"carbon_{cat}/{int(pid)}", 1,
                             [f"attr{a + 2}" for a in range(25)], clicks,
                             {"rotated": rotated}, pos))
    return out


def load_tax() -> list[Trial]:
    import pandas as pd

    df = pd.read_csv(RAW / "tax_h3ja6" / "full_process.csv", encoding="utf-8-sig")
    out = []
    for (sid, rnd), g in df.groupby(["nsubjectid", "Round_test"]):
        g = g.sort_values("counter")
        ev = int(g["EV"].iloc[0])
        attrs = TAX_ATTRS if ev else TAX_ATTRS[:4]
        acq = g[(g["event"] == "mouseout") & g["boxname"].isin(attrs)
                & (g["boxtime"] >= TAX_MIN_MS)]
        if acq.empty:
            continue
        clicks = np.stack([np.zeros(len(acq), dtype=int),
                           acq["boxname"].map(attrs.index).to_numpy()], axis=1)
        out.append(Trial("tax", f"tax/{int(sid)}", f"tax/{int(sid)}/{int(rnd)}", 1, list(attrs),
                         clicks, {"ev": ev}))
    return out


def load_gamble() -> list[Trial]:
    import pyreadr

    out = []
    for e in (1, 2, 3):
        df = pyreadr.read_r(str(RAW / "riskyinter_g39tf" / f"exp{e}_data.RData"))["search_data"]
        cols = sorted((c for c in df.columns if c.startswith("search_traj_")),
                      key=lambda c: int(c.rsplit("_", 1)[1]))
        for _, r in df.iterrows():
            v = r[cols].to_numpy(dtype=float)
            v = np.rint(v[~np.isnan(v)]).astype(int)
            seq = [int(x) for x in v if 1 <= x <= 4][: int(r["num_searches"])]
            if not seq:
                continue
            k = np.array(seq) - 1
            cond = str(r["cond"])
            attrs = ["outcome", "probability" if cond == "risk" else "delay"]
            sid = f"gamble{e}/{int(r['subject'])}"
            out.append(Trial("gamble", sid, f"{sid}/{int(r['task'])}", 2, attrs,
                             np.stack([k // 2, k % 2], axis=1), {"cond": cond, "exp": e}))
    return out


LOADERS = {"hotel": load_hotel, "carbon": load_carbon, "tax": load_tax, "gamble": load_gamble}


def load_all(refresh: bool = False) -> list[Trial]:
    if CACHE.exists() and not refresh:
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    trials = [t for f in LOADERS.values() for t in f()]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(trials, fh)
    return trials


def split_of(subject: str, seed: int = 0) -> str:
    """Deterministic participant-level split: fit 60% / dev 20% / test 20%.

    Hash-based so it does not depend on load order; every trial of a participant (both carbon
    boards included) lands in the same split.
    """
    import hashlib

    h = int(hashlib.sha256(f"{seed}|{subject}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "fit" if h < 0.6 else "dev" if h < 0.8 else "test"
