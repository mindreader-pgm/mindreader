"""Model files: a saved model predicts exactly as the one it was saved from."""

from pathlib import Path

import numpy as np

from mindreader.board.session import DEFAULT_MODEL, Session, load_model
from mindreader.infosearch import store
from mindreader.infosearch.data import Trial
from mindreader.infosearch.models import (
    FEATURES,
    HIST_SPLIT,
    Batch,
    ModeModel,
    chain_by_subject,
    init_modes,
    with_history_features,
)

MODELS = Path(__file__).resolve().parents[1] / "models"


def board(seed, n=6, subject="s1", trial=1):
    rng = np.random.default_rng(seed)
    clicks = np.stack([rng.integers(0, 2, n), rng.integers(0, 4, n)], axis=1)
    return Trial("demo", subject, f"demo/{subject}/{trial}", 2, ["a", "b", "c", "d"], clicks)


def test_round_trip_keeps_predictions(tmp_path):
    rng = np.random.default_rng(0)
    m = init_modes(3, ModeModel(w=rng.normal(size=len(FEATURES))), 0)
    m.z = rng.normal(size=m.z.shape)
    m.B = rng.dirichlet(np.ones(3), size=3)
    m.u, m.l2_u = {"demo": rng.normal(size=len(FEATURES))}, 100.0
    store.save(tmp_path / "m.json", m, FEATURES, about="test")
    back = store.load(tmp_path / "m.json")
    b = chain_by_subject(Batch.build("demo", [board(1, trial=1), board(2, trial=2)]), ordered=True)
    assert np.array_equal(m.predict(b), back.predict(b))
    assert back.K == 3 and back.l2_u == 100.0 and set(back.u) == {"demo"}


def test_feature_names_must_match_the_weights(tmp_path):
    m = ModeModel()
    try:
        store.save(tmp_path / "m.json", m, FEATURES[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("a wrong number of feature names must be refused")


def test_shipped_models_load_and_predict():
    m3 = store.load(MODELS / "m3.json")
    assert (m3.K, len(m3.w), m3.B, m3.u) == (3, len(FEATURES), None, {})
    p = m3.predict(Batch.build("anything", [board(3)]))
    assert np.allclose(p[0].sum(-1), 1.0) and np.isfinite(p).all()

    ad = store.load(MODELS / "adaptive.json")
    assert len(ad.w) == len(FEATURES) + len(HIST_SPLIT) and ad.B.shape == (3, 3)
    assert set(ad.u) == {"carbon_bread", "carbon_milk", "gamble", "hotel", "tax"}
    site = Batch.build("new site", [board(s, subject=f"u{s}") for s in range(4, 8)])
    b = Batch.build("new site", [board(8, trial=1), board(9, trial=2)])
    chained = chain_by_subject(with_history_features(b, site, None), ordered=True)
    q = ad.predict(chained)  # a site without an offset uses the shared weights
    assert np.isfinite(q).all() and np.allclose(q[chained.mask].sum(-1), 1.0)


def test_the_server_loads_the_shipped_model_by_default():
    assert DEFAULT_MODEL == MODELS / "m3.json"
    s = Session(load_model())
    s.observe("/people/1", "email")
    pred = s.predict()
    assert pred and np.isclose(sum(p for _, p in pred), 1.0)
