"""Attribute-level next-acquisition models for information boards.

Every model returns, for each acquisition, a distribution over the board's attributes given
the earlier acquisitions of the same trial. Site-general models (R, M_K, X_K, heuristics) have
no parameter indexed by attribute identity, so they apply to boards with any number of
attributes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from mindreader.infosearch.data import Trial

# Features are cell-aware, so each means the same on boards with one or more alternatives.
# complete = every cell of the attribute is open; reopened = some cell opened twice;
# logcnt = log(1 + acquisitions / n_alts); first_unseen_* = first untouched attribute.
FEATURES = ["last", "complete", "reopened", "logcnt", "rec2", "rec34", "rec5", "next_row", "prev_row",
            "near2", "below", "first_unseen_below", "first_unseen_top", "relpos", "top",
            "t0_relpos", "t0_top", "partial_multi", "last_partial_multi"]
D = len(FEATURES)
LBFGS = {"maxiter": 60}


def trial_features(tr: Trial) -> np.ndarray:
    """float32 [T, K, D]: features of each attribute before acquisition t (history only)."""
    K, T, P = tr.n_attrs, len(tr.clicks), tr.positions()
    rel = P / max(K - 1, 1)
    out = np.zeros((T, K, D), dtype=np.float32)
    count = np.zeros(K)
    last_t = np.full(K, -1)
    cells = np.zeros((K, tr.n_alts))
    last = -1
    order = np.argsort(P)
    for t in range(T):
        F = out[t]
        F[:, 13], F[:, 14] = rel, P == 0
        if t == 0:
            F[:, 15], F[:, 16] = rel, P == 0
        seen = count > 0
        opened = cells > 0
        F[:, 1], F[:, 2] = opened.all(axis=1), (cells >= 2).any(axis=1)
        F[:, 3] = np.log1p(count / tr.n_alts)
        age = np.where(seen, t - last_t, 0)
        F[:, 4], F[:, 5], F[:, 6] = age == 2, (age >= 3) & (age <= 4), age >= 5
        unseen_rows = [a for a in order if not seen[a]]
        if unseen_rows:
            F[unseen_rows[0], 12] = 1
        if last >= 0:
            F[last, 0] = 1
            d = P - P[last]
            F[:, 7], F[:, 8], F[:, 9], F[:, 10] = d == 1, d == -1, np.abs(d) == 2, d > 0
            below = [a for a in unseen_rows if P[a] > P[last]]
            if below:
                F[below[0], 11] = 1
        if tr.n_alts > 1:
            part = opened.any(axis=1) & ~opened.all(axis=1)
            F[:, 17] = part
            if last >= 0:
                F[last, 18] = part[last]
        alt, a = tr.clicks[t]
        count[a] += 1
        last_t[a] = t
        cells[a, alt] += 1
        last = a
    return out


@dataclass
class Batch:
    """Padded trials of one dataset: Phi [S, T, K, D], y [S, T], mask [S, T], kmask [S, K]."""
    name: str
    trials: list
    Phi: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    kmask: np.ndarray
    # set by chain_by_subject: one row per participant, trials concatenated in order
    bound: np.ndarray | None = None  # [S, T]: the step opens a new trial inside the row
    src: tuple | None = None  # (rows, ts): position of each step in the per-trial batch

    @classmethod
    def build(cls, name, trials: list[Trial]) -> Batch:
        S, Tm, Km = len(trials), max(len(t.clicks) for t in trials), max(t.n_attrs for t in trials)
        Phi = np.zeros((S, Tm, Km, D), dtype=np.float32)
        y = np.zeros((S, Tm), dtype=int)
        mask = np.zeros((S, Tm), dtype=bool)
        kmask = np.zeros((S, Km), dtype=bool)
        for i, tr in enumerate(trials):
            T, K = len(tr.clicks), tr.n_attrs
            Phi[i, :T, :K] = trial_features(tr)
            y[i, :T], mask[i, :T], kmask[i, :K] = tr.clicks[:, 1], True, True
        return cls(name, trials, Phi, y, mask, kmask)

    def __post_init__(self):
        # flat views over real steps, for emissions and the M-step
        self.Pf = self.Phi[self.mask]  # [N, A, D]
        self.yf = self.y[self.mask]
        self.kf = np.broadcast_to(self.kmask[:, None, :], self.y.shape + self.kmask.shape[1:])[
            self.mask]

    @property
    def n_steps(self) -> int:
        return int(self.mask.sum())


def _log_softmax(lg, kmask):
    lg = np.where(kmask, lg, -np.inf)
    m = lg.max(axis=-1, keepdims=True)
    return lg - m - np.log(np.exp(lg - m).sum(axis=-1, keepdims=True))


class Uniform:
    name = "uniform"

    def predict(self, b: Batch) -> np.ndarray:
        p = b.kmask[:, None, :].astype(float) * np.ones((1, b.y.shape[1], 1))
        return p / p.sum(-1, keepdims=True)


class Popularity:
    """Per-dataset attribute frequency on fit (Dirichlet 1). Not transferable."""

    name = "popularity"

    def fit(self, b: Batch):
        K = b.kmask.shape[1]
        self.p = np.bincount(b.y[b.mask], minlength=K) + 1.0
        return self

    def predict(self, b: Batch) -> np.ndarray:
        p = np.broadcast_to(self.p, b.kmask.shape)[:, None, :] * b.kmask[:, None, :]
        p = p * np.ones((1, b.y.shape[1], 1))
        return p / p.sum(-1, keepdims=True)


class Markov:
    """Per-dataset first-order attribute transitions plus a first-acquisition unigram."""

    name = "markov"

    def fit(self, b: Batch):
        K = b.kmask.shape[1]
        self.first = np.bincount(b.y[:, 0][b.mask[:, 0]], minlength=K) + 1.0
        C = np.ones((K, K))
        prev, nxt = b.y[:, :-1][b.mask[:, 1:]], b.y[:, 1:][b.mask[:, 1:]]
        np.add.at(C, (prev, nxt), 1)
        self.C = C
        return self

    def predict(self, b: Batch) -> np.ndarray:
        S, T = b.y.shape
        p = np.zeros((S, T, b.kmask.shape[1]))
        p[:, 0] = self.first
        p[:, 1:] = self.C[b.y[:, :-1]]
        p = p * b.kmask[:, None, :]
        return p / p.sum(-1, keepdims=True)


class Frequency:
    """Within-trial counts so far (+0.01 so unseen attributes keep tied mass); counts are in
    units of the board's alternatives, which leaves the ranking unchanged."""

    name = "frequency"

    def predict(self, b: Batch) -> np.ndarray:
        cnt = np.expm1(b.Phi[..., FEATURES.index("logcnt")].astype(float))
        p = (cnt + 0.01) * b.kmask[:, None, :]
        return p / p.sum(-1, keepdims=True)


class Recency:
    """Most recently acquired first: exp(-age) for seen attributes, tiny for unseen."""

    name = "recency"

    def predict(self, b: Batch) -> np.ndarray:
        F = b.Phi.astype(float)
        age = np.select([F[..., 0] > 0, F[..., 4] > 0, F[..., 5] > 0, F[..., 6] > 0],
                        [1.0, 2.0, 3.5, 6.0], np.inf)
        p = (np.exp(-age) + 1e-4) * b.kmask[:, None, :]
        return p / p.sum(-1, keepdims=True)


def sum_zero_basis(K: int) -> np.ndarray:
    """U [K, K-1]: orthonormal columns orthogonal to the ones vector."""
    if K == 1:
        return np.zeros((1, 0))
    Q, _ = np.linalg.qr(np.vstack([np.ones(K), np.eye(K)[:-1]]).T)
    return Q[:, 1:]


@dataclass
class ModeModel:
    """M_K: P(a_t | mode k, h) = softmax(Phi_t (w + delta_k)); modes follow a K x K Markov chain.

    K = 1 is the feature logit R. memoryless=True ties the transition rows (X_K).

    Optional extensions (unset, they leave the model unchanged):
    - B: a second K x K transition used between consecutive trials of a participant, on batches
      built by chain_by_subject. Without B the mode resets to p0 at every trial.
    - u: per-dataset offsets on w, keyed by Batch.name, with L2 penalty l2_u (a scalar or one
      value per feature). A dataset without an offset uses the shared w. freeze_shared=True
      fits the offsets only: w, z, p0, T and B are left unchanged.
    """

    K: int = 1
    memoryless: bool = False
    l2_w: float = 1.0
    l2_z: float = 1.0
    name: str = "R"
    w: np.ndarray = field(default_factory=lambda: np.zeros(D))  # length = feature dim
    z: np.ndarray | None = None  # [K-1, D]
    T: np.ndarray | None = None
    p0: np.ndarray | None = None
    fit_info: dict = field(default_factory=dict)
    B: np.ndarray | None = None
    u: dict = field(default_factory=dict)
    l2_u: float | np.ndarray = 1.0
    freeze_shared: bool = False

    def __setstate__(self, state):  # older pickles have no offsets
        self.__dict__.update(state)
        self.__dict__.setdefault("u", {})

    def __post_init__(self):
        self.U = sum_zero_basis(self.K)
        if self.z is None:
            self.z = np.zeros((self.K - 1, len(self.w)))
        if self.T is None:
            self.T = np.full((self.K, self.K), 1.0 / self.K)
        if self.p0 is None:
            self.p0 = np.full(self.K, 1.0 / self.K)

    @property
    def W(self) -> np.ndarray:  # [K, D]
        return self.w[None, :] + self.U @ self.z

    def _logp(self, b: Batch, W=None, u=None) -> np.ndarray:
        """log P(a | mode, h) on real steps: [N, K_modes, K_attrs]."""
        W = self.W if W is None else W
        off = (self.u if u is None else u).get(b.name)
        if off is not None:
            W = W + off[None, :]
        lg = np.einsum("nad,kd->nka", b.Pf, W, optimize=True)
        return _log_softmax(lg, b.kf[:, None, :])

    def _emit(self, b: Batch) -> np.ndarray:
        """log P(y_t | mode): [S, T, K]; padded steps give 0."""
        lp = self._logp(b)
        e = np.zeros(b.y.shape + (self.K,))
        e[b.mask] = np.take_along_axis(lp, b.yf[:, None, None].repeat(self.K, 1), axis=2)[..., 0]
        return e

    def _between(self) -> np.ndarray:
        """Transition at a trial boundary of a chained batch: B, or a reset to p0."""
        return self.B if self.B is not None else np.tile(self.p0, (self.K, 1))

    def _forward(self, b: Batch, loge: np.ndarray):
        """Scaled forward pass. Returns predictive priors [S, T, K], filtered alphas, loglik [S]."""
        S, Tm, K = loge.shape
        prior = np.zeros((S, Tm, K))
        alpha = np.zeros((S, Tm, K))
        ll = np.zeros(S)
        a = np.broadcast_to(self.p0, (S, K)).copy()
        Bt = self._between() if b.bound is not None else None
        for t in range(Tm):
            pr = a if t == 0 else a @ self.T
            if Bt is not None and t > 0 and b.bound[:, t].any():
                pr = np.where(b.bound[:, t, None], a @ Bt, pr)
            m = b.mask[:, t]
            pr = np.where(m[:, None], pr, a)
            prior[:, t] = pr
            mx = loge[:, t].max(axis=1, keepdims=True)
            u = pr * np.exp(loge[:, t] - mx)
            z = u.sum(axis=1, keepdims=True)
            ll += np.where(m, np.log(z[:, 0]) + mx[:, 0], 0.0)
            a = np.where(m[:, None], u / z, pr if t == 0 else a)
            alpha[:, t] = a
        return prior, alpha, ll

    def predict(self, b: Batch) -> np.ndarray:
        """Online predictive over attributes [S, T, K_attrs]."""
        prior, _, _ = self._forward(b, self._emit(b))
        p = np.zeros(b.y.shape + (b.kmask.shape[1],))
        p[b.mask] = np.einsum("nk,nka->na", prior[b.mask], np.exp(self._logp(b)))
        p[~b.mask] = 1.0
        return p * b.kmask[:, None, :]

    def _posteriors(self, b: Batch, loge):
        _, alpha, ll = self._forward(b, loge)
        S, Tm, K = loge.shape
        beta = np.ones((S, Tm, K))
        xi = np.zeros((K, K))
        xi_b = np.zeros((K, K))  # expected transitions across trial boundaries (chained batches)
        Bt = self._between() if b.bound is not None else None
        for t in range(Tm - 2, -1, -1):
            act = b.mask[:, t + 1]
            mx = loge[:, t + 1].max(axis=1, keepdims=True)
            eb = np.exp(loge[:, t + 1] - mx) * beta[:, t + 1]  # [S, K]
            if Bt is None or not b.bound[:, t + 1].any():
                bd = None
                nb = eb @ self.T.T
                # xi_t(i, j) ∝ alpha_t(i) T(i, j) e_{t+1}(j) beta_{t+1}(j)
                x = alpha[:, t, :, None] * self.T[None] * eb[:, None, :]
            else:
                bd = b.bound[:, t + 1]
                Tt = np.where(bd[:, None, None], Bt[None], self.T[None])  # [S, K, K]
                nb = np.einsum("sij,sj->si", Tt, eb)
                x = alpha[:, t, :, None] * Tt * eb[:, None, :]
            nb = nb / nb.sum(axis=1, keepdims=True)
            beta[:, t] = np.where(act[:, None], nb, 1.0)
            x = x / x.sum(axis=(1, 2), keepdims=True)
            if bd is None:
                xi += (x * act[:, None, None]).sum(0)
            else:
                xi += (x * (act & ~bd)[:, None, None]).sum(0)
                xi_b += (x * (act & bd)[:, None, None]).sum(0)
        gamma = alpha * beta
        gamma = gamma / gamma.sum(-1, keepdims=True)
        gamma = np.where(b.mask[..., None], gamma, 0.0)
        return gamma, xi, ll, xi_b

    def _pack(self) -> np.ndarray:
        shared = [] if self.freeze_shared else [self.w, self.z.ravel()]
        return np.concatenate(shared + [self.u[n] for n in self.u])

    def _unpack(self, x):
        """x -> (w, z, offsets). Layout: w, z, then one block per offset (offsets only when
        the shared part is frozen)."""
        d = len(self.w)
        if self.freeze_shared:
            w, z, rest = self.w, self.z, x
        else:
            n = d * self.K
            w, z, rest = x[:d], x[d:n].reshape(self.K - 1, d), x[n:]
        return w, z, {nm: rest[i * d:(i + 1) * d] for i, nm in enumerate(self.u)}

    def _pen_u(self, u) -> float:
        return sum(float((self.l2_u * v * v).sum()) for v in u.values())

    def _neg_q(self, x, batches, gammas):
        w, z, u = self._unpack(x)
        W = w[None, :] + self.U @ z
        q, gW = 0.0, np.zeros_like(W)
        gu = {n: np.zeros(len(w)) for n in u}
        for b, g in zip(batches, gammas):
            lp = self._logp(b, W, u)  # [N, K, A]
            p = np.exp(lp)
            onehot = np.zeros((len(b.yf), p.shape[2]))
            onehot[np.arange(len(b.yf)), b.yf] = 1.0
            ly = np.take_along_axis(lp, b.yf[:, None, None].repeat(self.K, 1), axis=2)[..., 0]
            q += float((g * ly).sum())
            # d/dW_k = sum_t g_tk Phi_t^T (onehot - p_k)
            r = g[..., None] * (onehot[:, None, :] - p)  # [N, K, A]
            gb = np.einsum("nka,nad->kd", r, b.Pf, optimize=True)
            gW += gb
            if b.name in gu:
                gu[b.name] += gb.sum(0)
        q -= self.l2_w * float(w @ w) + self.l2_z * float((z ** 2).sum())
        if u:
            q -= self._pen_u(u)
        g_off = [gu[n] - 2 * self.l2_u * u[n] for n in u]
        if self.freeze_shared:
            return -q, -np.concatenate(g_off)
        gw = gW.sum(0) - 2 * self.l2_w * w
        gz = self.U.T @ gW - 2 * self.l2_z * z
        return -q, -np.concatenate([gw, gz.ravel()] + g_off)

    def objective(self, batches, weights=None) -> float:
        weights = [1.0] * len(batches) if weights is None else weights
        ll = sum(wb * float(self._forward(b, self._emit(b))[2].sum())
                 for b, wb in zip(batches, weights))
        pen = self.l2_w * float(self.w @ self.w) + self.l2_z * float((self.z ** 2).sum())
        if self.u:
            pen += self._pen_u(self.u)
        prior = float(np.log(self.T).sum() + np.log(self.p0).sum()) if self.K > 1 else 0.0
        if self.B is not None:
            prior += float(np.log(self.B).sum())
        return ll - pen + prior

    def fit(self, batches, n_iter: int = 30, tol: float = 1e-4,
            weights: list[float] | None = None) -> ModeModel:
        """MAP-EM. `weights` scale each batch's log-likelihood (and expected counts); see
        balanced_weights for equal total weight per dataset."""
        if not isinstance(batches, (list, tuple)):
            batches = [batches]
        weights = [1.0] * len(batches) if weights is None else list(weights)
        hist = [self.objective(batches, weights)]
        for it in range(n_iter if self.K > 1 else 1):
            if self.K > 1:
                post = [self._posteriors(b, self._emit(b)) for b in batches]
                gammas = [wb * p[0][b.mask] for p, b, wb in zip(post, batches, weights)]
                xi = sum(wb * p[1] for p, wb in zip(post, weights))
                g0 = sum(wb * p[0][:, 0].sum(0) for p, wb in zip(post, weights))
                if not self.freeze_shared:  # offsets-only fit: p0, T and B stay as they are
                    self.p0 = (g0 + 1.0) / (g0.sum() + self.K)
                    if self.memoryless:
                        q = (xi.sum(0) + self.K) / (xi.sum() + self.K ** 2)
                        self.T = np.tile(q, (self.K, 1))
                    else:
                        self.T = (xi + 1.0) / (xi + 1.0).sum(1, keepdims=True)
                    if self.B is not None:
                        xi_b = sum(wb * p[3] for p, wb in zip(post, weights))
                        self.B = (xi_b + 1.0) / (xi_b + 1.0).sum(1, keepdims=True)
            else:
                gammas = [np.full((b.n_steps, 1), wb) for b, wb in zip(batches, weights)]
            x0 = self._pack()
            res = minimize(self._neg_q, x0, args=(batches, gammas), jac=True, method="L-BFGS-B",
                           options=LBFGS if self.K > 1 else {"maxiter": 1000})
            w, z, u = self._unpack(res.x)
            self.w, self.z, self.u = w, z, {n: v.copy() for n, v in u.items()}
            hist.append(self.objective(batches, weights))
            if self.K > 1 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-2]):
                break
        self.fit_info = {"iters": len(hist) - 1, "objective": hist[-1], "history": hist,
                         "converged": self.K == 1 or len(hist) - 1 < n_iter}
        return self


def balanced_weights(batches) -> list[float]:
    """Equal total weight per batch, normalized so the mean step weight is 1."""
    n = np.array([b.n_steps for b in batches], dtype=float)
    return list(n.sum() / (len(n) * n))


def init_modes(K: int, ranker: ModeModel, seed: int, memoryless: bool = False,
               name: str | None = None) -> ModeModel:
    m = ModeModel(K=K, memoryless=memoryless, l2_w=ranker.l2_w,
                  name=name or f"{'X' if memoryless else 'M'}{K}", w=ranker.w.copy(),
                  u={n: v.copy() for n, v in ranker.u.items()}, l2_u=ranker.l2_u)
    m.z = np.random.default_rng(seed).normal(0.0, 0.3, size=(K - 1, len(ranker.w)))
    return m


SITE_FEATURES = ["site_log_trans", "site_log_first", "site_log_pop"]


def with_site_features(b: Batch, ref: Batch, loo: bool = False) -> Batch:
    """Append log transition / first-acquisition / popularity statistics of the same board
    type, estimated on `ref` (Dirichlet 1). With loo=True (b is ref), each trial's own
    acquisitions are removed from the counts before its features are computed (cross-fitting),
    so fitted weights do not learn to over-trust in-sample statistics."""
    K = ref.kmask.shape[1]
    m = ref.mask
    C = np.zeros((K, K))
    np.add.at(C, (ref.y[:, :-1][m[:, 1:]], ref.y[:, 1:][m[:, 1:]]), 1)
    first = np.bincount(ref.y[:, 0][m[:, 0]], minlength=K).astype(float)
    pop = np.bincount(ref.y[m], minlength=K).astype(float)
    S, Tm = b.y.shape
    extra = np.zeros((S, Tm, K, 3), dtype=np.float32)
    for i in range(S):
        n = int(b.mask[i].sum())
        yi = b.y[i, :n]
        Ci, fi, pi = C, first, pop
        if loo:
            Ci = C.copy()
            np.add.at(Ci, (yi[:-1], yi[1:]), -1)
            fi = first.copy()
            fi[yi[0]] -= 1
            pi = pop - np.bincount(yi, minlength=K)
        km = b.kmask[i]
        lp_pop = np.log((pi + 1) / (pi[km] + 1).sum())
        lp_first = np.log((fi + 1) / (fi[km] + 1).sum())
        T = (Ci + 1) * km[None, :]
        lp_T = np.log(np.maximum(T / T.sum(1, keepdims=True), 1e-12))
        extra[i, :n, :, 2] = lp_pop
        extra[i, 0, :, 1] = lp_first
        extra[i, 1:n, :, 0] = lp_T[yi[:-1]]
    extra *= b.kmask[:, None, :, None]
    return Batch(b.name, b.trials, np.concatenate([b.Phi, extra], axis=-1), b.y, b.mask, b.kmask)


# trial_id ends with the presentation index (see data.py and holdout.py)
ORDERED = {"hotel", "tax", "gamble", "risky6x4"}
USER_FEATURES = ["user_log_trans", "user_log_first", "user_log_pop"]


def subject_sequences(b: Batch, ordered: bool | None = None) -> list[list[int]]:
    """Rows of b grouped by participant, in presentation order. Datasets without a recorded
    order (carbon) give one group per trial, so nothing is carried between their trials."""
    if not (b.name in ORDERED if ordered is None else ordered):
        return [[i] for i in range(len(b.trials))]
    groups: dict[str, list[int]] = {}
    for i, tr in enumerate(b.trials):
        groups.setdefault(tr.subject, []).append(i)
    return [sorted(g, key=lambda i: float(b.trials[i].trial_id.rsplit("/", 1)[1]))
            for g in groups.values()]


def chain_by_subject(b: Batch, ordered: bool | None = None) -> Batch:
    """One row per participant: the participant's trials concatenated in order. `bound` marks
    the first step of every trial after the first; features are unchanged (they restart with
    each trial). Predictions go back to the per-trial layout with unchain."""
    seqs = subject_sequences(b, ordered)
    n = b.mask.sum(1)
    L, K = max(int(n[g].sum()) for g in seqs), b.kmask.shape[1]
    Phi = np.zeros((len(seqs), L, K, b.Phi.shape[-1]), dtype=np.float32)
    y = np.zeros((len(seqs), L), dtype=int)
    rows, ts = np.zeros_like(y), np.zeros_like(y)
    mask, bound = np.zeros(y.shape, dtype=bool), np.zeros(y.shape, dtype=bool)
    kmask = np.zeros((len(seqs), K), dtype=bool)
    for s, g in enumerate(seqs):
        if not (b.kmask[g] == b.kmask[g[0]]).all():
            raise ValueError(f"{b.name}: a participant's trials differ in board size")
        ri = np.concatenate([np.full(n[i], i) for i in g])
        ti = np.concatenate([np.arange(n[i]) for i in g])
        m = len(ri)
        Phi[s, :m], y[s, :m], mask[s, :m] = b.Phi[ri, ti], b.y[ri, ti], True
        rows[s, :m], ts[s, :m] = ri, ti
        bound[s, np.cumsum(n[g])[:-1]] = True
        kmask[s] = b.kmask[g[0]]
    return Batch(b.name, [b.trials[g[0]] for g in seqs], Phi, y, mask, kmask, bound=bound,
                 src=(rows, ts))


def unchain(p: np.ndarray, cb: Batch, like: Batch) -> np.ndarray:
    """Predictions on a chained batch [U, L, K] -> the per-trial layout of `like` [S, T, K]."""
    out = np.ones(like.y.shape + (like.kmask.shape[1],)) * like.kmask[:, None, :]
    rows, ts = cb.src
    out[rows[cb.mask], ts[cb.mask]] = p[cb.mask]
    return out


def _user_history(b: Batch, ordered: bool | None = None):
    """Yield (row, C, first, pop): counts over the participant's earlier trials only."""
    K = b.kmask.shape[1]
    for g in subject_sequences(b, ordered):
        C, first, pop = np.zeros((K, K)), np.zeros(K), np.zeros(K)
        for i in g:
            yield i, C, first, pop
            yi = b.y[i, :int(b.mask[i].sum())]
            np.add.at(C, (yi[:-1], yi[1:]), 1)
            first[yi[0]] += 1
            pop += np.bincount(yi, minlength=K)


def with_user_features(b: Batch, ordered: bool | None = None) -> Batch:
    """Append log transition / first-acquisition / popularity statistics of the participant's
    own earlier trials on this board (Dirichlet 1). A trial with no history gets zeros, which
    is the same as uniform statistics. Causal: trial j sees trials before j only."""
    S, Tm = b.y.shape
    K = b.kmask.shape[1]
    extra = np.zeros((S, Tm, K, 3), dtype=np.float32)
    for i, C, first, pop in _user_history(b, ordered):
        if pop.sum() == 0:
            continue
        n, km = int(b.mask[i].sum()), b.kmask[i]
        yi = b.y[i, :n]
        T = (C + 1) * km[None, :]
        extra[i, 1:n, :, 0] = np.log(np.maximum(T / T.sum(1, keepdims=True), 1e-12))[yi[:-1]]
        extra[i, 0, :, 1] = np.log((first + 1) / (first[km] + 1).sum())
        extra[i, :n, :, 2] = np.log((pop + 1) / (pop[km] + 1).sum())
    extra *= b.kmask[:, None, :, None]
    return Batch(b.name, b.trials, np.concatenate([b.Phi, extra], axis=-1), b.y, b.mask, b.kmask)


HIST_BACKOFF = ["hist_log_trans", "hist_log_first", "hist_log_pop"]
HIST_SPLIT = SITE_FEATURES + USER_FEATURES + ["user_log_trans_few", "user_log_first_few",
                                              "user_log_pop_few"]


def _site_counts(ref: Batch):
    """(C, first, pop) of a batch in total, and the same per participant."""
    K = ref.kmask.shape[1]
    zeros = lambda: [np.zeros((K, K)), np.zeros(K), np.zeros(K)]
    tot, per = zeros(), {}
    for i, tr in enumerate(ref.trials):
        yi = ref.y[i, :int(ref.mask[i].sum())]
        for c in (tot, per.setdefault(tr.subject, zeros())):
            np.add.at(c[0], (yi[:-1], yi[1:]), 1)
            c[1][yi[0]] += 1
            c[2] += np.bincount(yi, minlength=K)
    return tot, per


def with_history_features(b: Batch, ref: Batch, kappa: float | None = None, loso: bool = False,
                          ordered: bool | None = None) -> Batch:
    """Site statistics of `ref` combined with the participant's own earlier trials.

    kappa given ("backoff", 3 features): log[(C_user + kappa * P_site) / (n + kappa)] for
    transition, first acquisition and popularity. No history gives the site statistic; a long
    history gives the participant's own.
    kappa None ("split", 9 features): the site statistics, the participant's statistics
    (Dirichlet 1, zero without history), and the participant's statistics divided by
    1 + the number of earlier trials.
    loso=True removes the participant's own trials from the site counts (use it when b's
    participants are in ref, i.e. on the fit split)."""
    tot, per = _site_counts(ref)
    S, Tm = b.y.shape
    K = b.kmask.shape[1]
    extra = np.zeros((S, Tm, K, 3 if kappa is not None else 9), dtype=np.float32)
    log = lambda x: np.log(np.maximum(x, 1e-12))
    for i, Cu, fu, pu in _user_history(b, ordered):
        n, km = int(b.mask[i].sum()), b.kmask[i]
        yi = b.y[i, :n]
        Cs, fs, ps = tot
        own = per.get(b.trials[i].subject) if loso else None
        if own is not None:
            Cs, fs, ps = Cs - own[0], fs - own[1], ps - own[2]
        site_T = (Cs + 1) * km[None, :]
        site_T = site_T / site_T.sum(1, keepdims=True)
        site_f, site_p = (fs + 1) * km, (ps + 1) * km
        site_f, site_p = site_f / site_f.sum(), site_p / site_p.sum()
        if kappa is not None:
            T = (Cu + kappa * site_T) / (Cu.sum(1, keepdims=True) + kappa)
            extra[i, 1:n, :, 0] = log(T)[yi[:-1]]
            extra[i, 0, :, 1] = log((fu + kappa * site_f) / (fu.sum() + kappa))
            extra[i, :n, :, 2] = log((pu + kappa * site_p) / (pu.sum() + kappa))
            continue
        extra[i, 1:n, :, 0] = log(site_T)[yi[:-1]]
        extra[i, 0, :, 1] = log(site_f)
        extra[i, :n, :, 2] = log(site_p)
        if pu.sum() > 0:
            T = (Cu + 1) * km[None, :]
            extra[i, 1:n, :, 3] = log(T / T.sum(1, keepdims=True))[yi[:-1]]
            extra[i, 0, :, 4] = np.log((fu + 1) / (fu[km] + 1).sum())
            extra[i, :n, :, 5] = np.log((pu + 1) / (pu[km] + 1).sum())
            extra[i, :, :, 6:9] = extra[i, :, :, 3:6] / (1.0 + fu.sum())
    extra *= b.kmask[:, None, :, None]
    return Batch(b.name, b.trials, np.concatenate([b.Phi, extra], axis=-1), b.y, b.mask, b.kmask)


class MarkovUser:
    """Matched control for the user features: the in-domain Markov chain, with the
    participant's own earlier counts added to kappa pseudo-counts that follow the site's
    transition (first-acquisition) probabilities. No history gives the plain Markov ranking."""

    def __init__(self, kappa: float = 5.0):
        self.kappa, self.name = kappa, f"markov+user(k={kappa:g})"

    def fit(self, b: Batch):
        self.base = Markov().fit(b)
        return self

    def predict(self, b: Batch, ordered: bool | None = None) -> np.ndarray:
        p = np.zeros(b.y.shape + (b.kmask.shape[1],))
        for i, C, first, _ in _user_history(b, ordered):
            n, km = int(b.mask[i].sum()), b.kmask[i]
            yi = b.y[i, :n]
            pf = self.base.first * km
            PT = self.base.C * km[None, :]
            p[i, 0] = self.kappa * pf / pf.sum() + first
            p[i, 1:n] = (self.kappa * PT / PT.sum(1, keepdims=True) + C)[yi[:-1]]
        p = np.where(b.mask[..., None], p, 1.0) * b.kmask[:, None, :]
        return p / p.sum(-1, keepdims=True)


def step_metrics(p: np.ndarray, b: Batch) -> dict[str, np.ndarray]:
    """Per-step attr@1, attr@2 (exact expected value under random tie-breaking) and logp."""
    p = p / p.sum(-1, keepdims=True)
    py = np.take_along_axis(p, b.y[..., None], -1)[..., 0]
    km = b.kmask[:, None, :]
    gt = ((p > py[..., None] + 1e-12) & km).sum(-1)
    eq = ((np.abs(p - py[..., None]) <= 1e-12) & km).sum(-1)
    out = {}
    for k in (1, 2):
        out[f"attr@{k}"] = np.clip((k - gt) / eq, 0, 1)[b.mask]
    out["logp"] = np.log(np.maximum(py, 1e-300))[b.mask]
    return out


def subjects_per_step(b: Batch) -> np.ndarray:
    subj = np.array([t.subject for t in b.trials])
    return np.broadcast_to(subj[:, None], b.y.shape)[b.mask]


def cluster_ci(diff: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Mean step difference with a participant-cluster bootstrap 95% CI."""
    u, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, weights=diff)
    n = np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), size=(n_boot, len(u)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def macro_ci(diffs: dict[str, np.ndarray], clusters: dict[str, np.ndarray],
             domain: dict[str, str], n_boot: int = 2000, seed: int = 0):
    """Dataset-macro mean of per-step differences with a participant-cluster bootstrap.

    Participants are resampled within each domain, jointly for datasets of the same domain
    (carbon_milk and carbon_bread share participants). Returns (estimate, lo, hi)."""
    rng = np.random.default_rng(seed)
    names = sorted(diffs)
    est = float(np.mean([diffs[d].mean() for d in names]))
    per_dom = {}
    for d in names:
        per_dom.setdefault(domain[d], []).append(d)
    stats, n_ids = {}, {}
    for dom, ds in per_dom.items():
        ids = np.unique(np.concatenate([clusters[d] for d in ds]))
        pos = {p: i for i, p in enumerate(ids)}
        for d in ds:
            idx = np.array([pos[p] for p in clusters[d]])
            stats[d] = (np.bincount(idx, weights=diffs[d], minlength=len(ids)),
                        np.bincount(idx, minlength=len(ids)).astype(float))
        n_ids[dom] = len(ids)  # kept apart from stats: a dataset may share its domain's name
    boots = np.zeros(n_boot)
    for b in range(n_boot):
        vals = []
        for dom, ds in per_dom.items():
            draw = np.bincount(rng.integers(0, n_ids[dom], n_ids[dom]), minlength=n_ids[dom])
            for d in ds:
                sm, n = stats[d]
                vals.append((draw * sm).sum() / max((draw * n).sum(), 1.0))
        boots[b] = np.mean(vals)
    return est, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
