import itertools

import numpy as np
from scipy.optimize import check_grad

from mindreader.infosearch.data import Trial
from mindreader.infosearch.models import (
    FEATURES,
    Batch,
    D,
    ModeModel,
    init_modes,
    step_metrics,
    trial_features,
)


def _trial(seq, n_alts=1, K=4, name="toy", subj="s"):
    clicks = np.array([(a, x) for a, x in seq]) if n_alts > 1 else np.array([(0, x) for x in seq])
    return Trial(name, subj, f"{subj}/{len(seq)}", n_alts, [f"a{i}" for i in range(K)], clicks)


def _batch(rng, n=12, K=4):
    trials = [_trial(list(rng.integers(0, K, size=rng.integers(2, 7))), K=K, subj=f"s{i}")
              for i in range(n)]
    return Batch.build("toy", trials)


def test_features_are_causal_and_scan_order():
    tr = _trial([0, 1, 1, 3])
    F = trial_features(tr)
    col = {n: i for i, n in enumerate(FEATURES)}
    assert not F[0, :, col["complete"]].any()  # nothing seen before the first acquisition
    assert F[1, 0, col["last"]] == 1 and F[1, 1, col["next_row"]] == 1
    assert F[1, 1, col["first_unseen_below"]] == 1
    # before the 4th acquisition: attribute 1 seen twice (last), attribute 0 seen 3 steps ago
    assert F[3, 1, col["reopened"]] == 1 and F[3, 1, col["last"]] == 1
    assert F[3, 0, col["rec34"]] == 1 and F[3, 0, col["rec2"]] == 0


def test_gradient():
    rng = np.random.default_rng(0)
    b = _batch(rng)
    m = init_modes(2, ModeModel(), seed=1)
    g = [rng.dirichlet(np.ones(2), size=b.n_steps)]
    x0 = rng.normal(0, 0.3, size=D + D)
    f = lambda x: m._neg_q(x, [b], g)[0]
    gr = lambda x: m._neg_q(x, [b], g)[1]
    assert check_grad(f, gr, x0) < 1e-4 * max(1.0, np.abs(gr(x0)).max())


def test_one_mode_equals_shared_weights():
    rng = np.random.default_rng(1)
    b = _batch(rng)
    r = ModeModel(w=rng.normal(size=D))
    m = ModeModel(K=2, w=r.w.copy(), T=np.array([[0.7, 0.3], [0.2, 0.8]]))
    assert np.allclose(r.predict(b)[b.mask], m.predict(b)[b.mask])


def test_forward_matches_brute_force():
    rng = np.random.default_rng(2)
    b = Batch.build("toy", [_trial([0, 2, 1], K=3)])
    m = ModeModel(K=2, w=rng.normal(size=D), z=rng.normal(size=(1, D)),
                  T=np.array([[0.6, 0.4], [0.3, 0.7]]), p0=np.array([0.2, 0.8]))
    e = np.exp(m._emit(b))[0]
    tot = 0.0
    for path in itertools.product(range(2), repeat=3):
        pr = m.p0[path[0]] * np.prod([m.T[path[i], path[i + 1]] for i in range(2)])
        tot += pr * np.prod([e[t, path[t]] for t in range(3)])
    assert np.isclose(m._forward(b, m._emit(b))[2][0], np.log(tot))


def test_tie_aware_topk():
    b = Batch.build("toy", [_trial([0, 1], K=4)])
    p = np.full((1, 2, 4), 0.25)
    out = step_metrics(p, b)
    assert np.allclose(out["attr@1"], 0.25) and np.allclose(out["attr@2"], 0.5)


def test_em_does_not_decrease_objective_much():
    rng = np.random.default_rng(3)
    b = _batch(rng, n=30)
    r = ModeModel().fit([b])
    m = init_modes(2, r, seed=0).fit([b], n_iter=5)
    h = m.fit_info["history"]
    assert all(h[i + 1] >= h[i] - 1e-3 * abs(h[i]) for i in range(len(h) - 1))


def test_site_features_leave_own_trial_out():
    from mindreader.infosearch.models import with_site_features

    b = Batch.build("toy", [_trial([0, 1, 1, 2], K=3, subj="a")])
    x = with_site_features(b, b, loo=True)
    # with only this trial, leave-one-out counts are empty: every statistic is uniform
    assert np.allclose(x.Phi[0, 0, :, -2], np.log(1 / 3))
    assert np.allclose(x.Phi[0, 1:4, :, -3], np.log(1 / 3))
    assert np.allclose(x.Phi[0, :4, :, -1], np.log(1 / 3))
    y = with_site_features(b, b, loo=False)
    assert y.Phi[0, 1, 1, -3] > y.Phi[0, 1, 2, -3]  # in-sample: 0 -> 1 was observed


def test_cell_aware_features_on_two_alternatives():
    tr = _trial([(0, 2), (1, 2), (0, 1)], n_alts=2, K=3)
    F = trial_features(tr)
    col = {n: i for i, n in enumerate(FEATURES)}
    assert F[1, 2, col["complete"]] == 0 and F[1, 2, col["partial_multi"]] == 1
    assert F[2, 2, col["complete"]] == 1 and F[2, 2, col["partial_multi"]] == 0
    assert np.isclose(F[2, 2, col["logcnt"]], np.log1p(1.0))


def test_macro_ci_shares_participants_within_domain():
    from mindreader.infosearch.models import macro_ci

    d = {"a1": np.array([1.0, 1.0]), "a2": np.array([0.0, 0.0]), "b": np.array([0.5])}
    c = {"a1": np.array(["p", "q"]), "a2": np.array(["p", "q"]), "b": np.array(["r"])}
    est, lo, hi = macro_ci(d, c, {"a1": "A", "a2": "A", "b": "B"}, n_boot=200)
    assert np.isclose(est, 0.5) and lo == hi == 0.5  # constant within datasets


def test_macro_ci_dataset_named_like_its_domain():
    from mindreader.infosearch.models import macro_ci

    d = {"hotel": np.array([1.0, 0.0]), "carbon_milk": np.array([0.5])}
    c = {"hotel": np.array(["p", "q"]), "carbon_milk": np.array(["r"])}
    est, lo, hi = macro_ci(d, c, {"hotel": "hotel", "carbon_milk": "carbon"}, n_boot=200)
    assert np.isclose(est, 0.5) and lo <= est <= hi


def _user_batch(rng, users=4, per_user=3, K=4, name="toy"):
    trials = []
    for s in range(users):
        for j in range(per_user):
            seq = list(rng.integers(0, K, size=rng.integers(2, 6)))
            tr = _trial(seq, K=K, name=name, subj=f"s{s}")
            tr.trial_id = f"{name}/s{s}/{per_user - j}"  # stored in reverse presentation order
            trials.append(tr)
    return Batch.build(name, trials)


def test_chain_without_carry_equals_per_trial():
    from mindreader.infosearch.models import chain_by_subject, unchain

    rng = np.random.default_rng(4)
    b = _user_batch(rng)
    cb = chain_by_subject(b, ordered=True)
    assert cb.y.shape[0] == 4 and cb.bound.sum() == 4 * 2 and cb.n_steps == b.n_steps
    m = ModeModel(K=2, w=rng.normal(size=D), z=rng.normal(size=(1, D)),
                  T=np.array([[0.6, 0.4], [0.3, 0.7]]), p0=np.array([0.2, 0.8]))
    p = m.predict(b)
    assert np.allclose(unchain(m.predict(cb), cb, b)[b.mask], p[b.mask])
    m.B = np.tile(m.p0, (2, 1))  # a carry-over that resets is the same model
    assert np.allclose(unchain(m.predict(cb), cb, b)[b.mask], p[b.mask])
    assert np.isclose(m.objective([cb]), m.objective([b]))  # same likelihood


def test_carry_forward_matches_brute_force():
    from mindreader.infosearch.models import chain_by_subject

    rng = np.random.default_rng(5)
    t1, t2 = _trial([0, 2], K=3, subj="a"), _trial([1, 1], K=3, subj="a")
    t1.trial_id, t2.trial_id = "toy/a/1", "toy/a/2"
    cb = chain_by_subject(Batch.build("toy", [t2, t1]), ordered=True)
    assert cb.y[0].tolist() == [0, 2, 1, 1] and cb.bound[0].tolist() == [False, False, True, False]
    m = ModeModel(K=2, w=rng.normal(size=D), z=rng.normal(size=(1, D)),
                  T=np.array([[0.6, 0.4], [0.3, 0.7]]), p0=np.array([0.2, 0.8]),
                  B=np.array([[0.9, 0.1], [0.5, 0.5]]))
    e = np.exp(m._emit(cb))[0]
    trans = [m.T, m.B, m.T]
    tot, pair = 0.0, np.zeros((2, 2))
    for path in itertools.product(range(2), repeat=4):
        pr = m.p0[path[0]] * np.prod([trans[i][path[i], path[i + 1]] for i in range(3)])
        pr *= np.prod([e[t, path[t]] for t in range(4)])
        tot += pr
        pair[path[1], path[2]] += pr
    _, xi, ll, xi_b = m._posteriors(cb, m._emit(cb))
    assert np.isclose(ll[0], np.log(tot))
    assert np.allclose(xi_b, pair / tot) and np.isclose(xi.sum(), 2.0)


def test_em_with_carry_does_not_decrease_objective():
    from mindreader.infosearch.models import chain_by_subject

    rng = np.random.default_rng(6)
    cb = chain_by_subject(_user_batch(rng, users=10, per_user=4), ordered=True)
    r = ModeModel().fit([cb])
    m = init_modes(2, r, seed=0)
    m.B = np.full((2, 2), 0.5)
    m.fit([cb], n_iter=5)
    h = m.fit_info["history"]
    assert all(h[i + 1] >= h[i] - 1e-6 * abs(h[i]) for i in range(len(h) - 1))
    assert np.allclose(m.B.sum(1), 1.0)


def test_gradient_with_dataset_offsets():
    rng = np.random.default_rng(7)
    b1, b2 = _batch(rng), _batch(rng)
    b2.name = "other"
    m = init_modes(2, ModeModel(), seed=1)
    m.u, m.l2_u = {"other": np.zeros(D)}, rng.uniform(0.5, 2.0, size=D)
    g = [rng.dirichlet(np.ones(2), size=b.n_steps) for b in (b1, b2)]
    for frozen, size in ((False, 3 * D), (True, D)):
        m.freeze_shared = frozen
        m.w, m.z = rng.normal(0, 0.3, size=D), rng.normal(0, 0.3, size=(1, D))
        x0 = rng.normal(0, 0.3, size=size)
        f = lambda x: m._neg_q(x, [b1, b2], g)[0]
        gr = lambda x: m._neg_q(x, [b1, b2], g)[1]
        assert check_grad(f, gr, x0) < 1e-4 * max(1.0, np.abs(gr(x0)).max())
    # the offset moves only its own dataset
    m.u = {"other": rng.normal(size=D)}
    base = ModeModel(K=2, w=m.w, z=m.z)
    assert np.allclose(m.predict(b1)[b1.mask], base.predict(b1)[b1.mask])
    assert not np.allclose(m.predict(b2)[b2.mask], base.predict(b2)[b2.mask])


def test_frozen_fit_changes_offsets_only():
    rng = np.random.default_rng(8)
    b1, b2 = _batch(rng, n=30), _batch(rng, n=30)
    b2.name = "other"
    r = ModeModel().fit([b1])
    w0 = r.w.copy()
    r.u, r.freeze_shared = {"other": np.zeros(D)}, True
    r.fit([b2])
    assert np.array_equal(r.w, w0) and np.abs(r.u["other"]).max() > 0


def test_user_features_are_causal():
    from mindreader.infosearch.models import MarkovUser, with_user_features

    rng = np.random.default_rng(9)
    b = _user_batch(rng, users=3, per_user=3)
    x = with_user_features(b, ordered=True)
    order = [float(t.trial_id.rsplit("/", 1)[1]) for t in b.trials]
    first = [i for i, o in enumerate(order) if o == 1.0]
    assert not x.Phi[first, :, :, -3:].any()  # no earlier trial: no user statistics
    # changing a participant's last trial leaves the features of the earlier trials unchanged
    last = next(i for i, o in enumerate(order) if o == 3.0)
    b2 = Batch.build("toy", [t if i != last else _trial([3, 3, 3], K=4, subj=t.subject)
                             for i, t in enumerate(b.trials)])
    b2.trials[last].trial_id = b.trials[last].trial_id
    x2 = with_user_features(b2, ordered=True)
    keep = [i for i in range(len(b.trials)) if i != last]
    assert np.array_equal(x.Phi[keep][..., -3:], x2.Phi[keep][..., -3:])
    # the control without history ranks like the plain Markov chain
    mu = MarkovUser(5.0).fit(b)
    assert np.allclose(mu.predict(b, ordered=True)[first][b.mask[first]],
                       mu.base.predict(b)[first][b.mask[first]])


def test_history_features_back_off_to_the_site():
    from mindreader.infosearch.models import with_history_features, with_site_features

    rng = np.random.default_rng(10)
    ref = _user_batch(rng, users=5, per_user=3)
    b = _user_batch(rng, users=2, per_user=3)
    order = np.array([float(t.trial_id.rsplit("/", 1)[1]) for t in b.trials])
    site = with_site_features(b, ref).Phi[..., -3:]
    for kappa in (1.0, 20.0):
        x = with_history_features(b, ref, kappa, ordered=True).Phi[..., -3:]
        assert np.allclose(x[order == 1], site[order == 1], atol=1e-6)  # no history: the site
        assert not np.allclose(x[order == 3], site[order == 3])
    # a large kappa stays at the site; kappa -> 0 follows the participant's own counts
    big = with_history_features(b, ref, 1e9, ordered=True).Phi[..., -3:]
    assert np.allclose(big, site, atol=1e-5)
    sp = with_history_features(b, ref, None, ordered=True).Phi[..., -9:]
    assert np.allclose(sp[..., :3], site, atol=1e-6)
    assert not sp[order == 1][..., 3:].any()
    assert np.allclose(sp[order == 3][..., 6:], sp[order == 3][..., 3:6] / 3.0)
    # leave-one-participant-out: with a single participant the site counts are empty
    one = _user_batch(rng, users=1, per_user=3)
    lo = with_history_features(one, one, None, loso=True, ordered=True).Phi[..., -9:-6]
    first = next(i for i, t in enumerate(one.trials) if t.trial_id.endswith("/1"))
    n = int(one.mask[first].sum())
    assert np.allclose(lo[first, :n, :, 2], np.log(1 / 4))
    full = with_history_features(one, one, None, ordered=True).Phi[..., -9:-6]
    assert not np.allclose(full[first, :n, :, 2], np.log(1 / 4))
