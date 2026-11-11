import numpy as np

from mindreader.infosearch.data import Trial
from mindreader.infosearch.holdout import N_ALTS, N_ATTRS, NAME, role_of, score_site
from mindreader.infosearch.models import D, ModeModel, init_modes


def _trials(rng, users, per_user=4, tag="u"):
    out = []
    for s in range(users):
        for j in range(per_user):
            n = int(rng.integers(1, 7))
            clicks = np.stack([rng.integers(0, N_ALTS, n), rng.integers(0, N_ATTRS, n)], axis=1)
            out.append(Trial(NAME, f"{tag}{s}", f"{NAME}/x/{tag}{s}/{j + 1}", N_ALTS,
                             [f"outcome{k}" for k in range(N_ATTRS)], clicks, {"cost": 1.0}))
    return out


def _shared(rng):
    dim = D + 9
    m3 = init_modes(3, ModeModel(w=rng.normal(0, 0.2, D)), seed=0)
    mh = init_modes(3, ModeModel(w=rng.normal(0, 0.2, dim)), seed=1)
    mh.B = np.array([[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.3, 0.3, 0.4]])
    mh.u = {"hotel": rng.normal(size=dim)}  # an offset of another site must not leak in
    return {"R": ModeModel(w=rng.normal(0, 0.2, D)), "M3": m3,
            "Rh+split": ModeModel(w=rng.normal(0, 0.2, dim)), "M3h+c+hist": mh}


def test_score_site_runs_and_keeps_shared_parameters():
    rng = np.random.default_rng(0)
    site, ev = _trials(rng, 6, tag="s"), _trials(rng, 4, tag="e")
    shared = _shared(rng)
    before = {k: (m.w.copy(), m.z.copy(), m.T.copy(), m.p0.copy(),
                  None if m.B is None else m.B.copy()) for k, m in shared.items()}
    res = score_site(site, ev, shared, seeds=(0,))
    n = sum(len(t.clicks) for t in ev)
    assert res["n_steps"] == n and len(res["subject"]) == n == len(res["trial_rank"])
    assert set(res["trial_rank"]) <= {1, 2, 3, 4}
    for name, m in res["metrics"].items():
        assert m["attr@2"].shape == (n,) and np.isfinite(m["logp"]).all(), name
    for k, m in shared.items():  # the shared models are untouched
        w, z, T, p0, B = before[k]
        assert np.array_equal(m.w, w) and np.array_equal(m.z, z) and np.array_equal(m.T, T)
        assert np.array_equal(m.p0, p0) and (B is None or np.array_equal(m.B, B))
    assert shared["M3h+c+hist"].u.keys() == {"hotel"} and not shared["Rh+split"].u
    assert res["info"]["M3h+c+hist"]["offset_norm"] > 0


def test_frozen_fit_leaves_the_mode_chain_alone():
    from mindreader.infosearch.models import Batch, chain_by_subject

    rng = np.random.default_rng(1)
    cb = chain_by_subject(Batch.build(NAME, _trials(rng, 5)))
    m = init_modes(3, ModeModel(w=rng.normal(0, 0.2, D)), seed=2)
    m.B = np.full((3, 3), 1 / 3)
    m.T = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    m.p0 = np.array([0.5, 0.3, 0.2])
    keep = (m.w.copy(), m.z.copy(), m.T.copy(), m.p0.copy(), m.B.copy())
    m.u, m.freeze_shared = {NAME: np.zeros(D)}, True
    m.fit([cb], n_iter=4)
    for a, b in zip((m.w, m.z, m.T, m.p0, m.B), keep):
        assert np.array_equal(a, b)
    h = m.fit_info["history"]
    assert np.abs(m.u[NAME]).max() > 0 and all(h[i + 1] >= h[i] - 1e-8 for i in range(len(h) - 1))


def test_roles_are_stable_and_roughly_even():
    roles = [role_of(f"risky1.0/{i}") for i in range(2000)]
    assert roles == [role_of(f"risky1.0/{i}") for i in range(2000)]
    assert 0.45 < np.mean([r == "site" for r in roles]) < 0.55
