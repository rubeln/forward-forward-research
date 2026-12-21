"""
FF-ResMSE - FF-MSE plus input skip connections and residual cascade targets
===========================================================================
An enhanced version of ``../ff_mse`` (the naive Forward-Forward regression baseline of the FFR
paper, arXiv:2606.03927, section 4.1).  Everything of FF-MSE is kept: local MSE on the layer-wide
mean activation (no negatives, no competition), linear -> ReLU -> group / batch normalisation,
greedy layer-wise training with Adam, multi-scale group goodness ``g_{l,k} = mean_{j in k} h_j^2``
and a linear head on the frozen goodness.  Exactly two things are added, the two remedies the
thesis proposes against dimensional collapse and the lazy-depth problem of greedy FF:

1. **Input skip connections** (thesis Section 2.3.2, Eq. 3.7).  Layer 1 sees ``x / ||x||`` as in
   FF-MSE.  Every deeper layer ``l > 1`` receives the normalised activity of the layer below *and*
   the standardised input itself, concatenated::

       a_l = [ norm(h_{l-1}) , x ]

   so depth never takes the raw features away: ``[h; x] = [W; I] x`` always carries all ``d``
   directions of ``x``, however far the layer below has collapsed.  ``x`` is passed on as it is
   standardised (no length normalisation), as in the thesis; the length of ``x`` is information
   the skip connection is meant to keep.  The only addition is a per-feature clip to a robust
   training range (the 0.1 % / 99.9 % quantiles, ``skip_input``): ``x`` is unbounded, and a few
   extreme values (UJIIndoorLoc's near-constant access-point columns in training, out-of-range test
   rows on Machine Tool Wear) made layers 2.. diverge.  Inside that range the skip input is exactly
   ``x``.  Layer 1 keeps FF-MSE's ``x / ||x||`` so that the first layer stays identical to
   FF-MSE's (paired comparison).

2. **Residual cascade targets.**  Layer ``l`` is not asked to explain ``y`` again but the part of
   ``y`` the shallower layers have left unexplained::

       r_1 = y,      r_{l+1} = r_l - yhat_l,      L_l = (mean_j h_j - rescale_l(r_l))^2

   ``yhat_l`` is the prediction of layer ``l``: a linear head on that layer's own group goodness
   (the FF-MSE head, one per layer instead of one for all layers jointly), fitted on the frozen
   layer.  The final prediction is the sum over all layers, ``yhat = sum_l yhat_l``.  Like in
   FF-MSE every loss is computed on a target rescaled to [0, 1] with its training minimum and
   range, here the one of the layer's own residual (a residual is signed, the mean of a ReLU is
   not, so the rescaling is also what makes the residual reachable for the layer).  A head maps
   its output back with the same minimum and range, so ``yhat_l`` is on the target scale.

No gradient crosses a layer boundary: a layer's loss depends only on its own input and its own
residual target, which is a constant that the shallower, frozen layers produced.  Layer 1 trains on
exactly the data, target, initialisation and mini-batch order FF-MSE's layer 1 does, so with the
same seed the two methods share an identical first layer and differ only from layer 2 on.

Prediction never uses the target: ``predict`` forwards ``x`` only.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8
NORM_EPS = 1e-5           # epsilon of the normalisation (paper Eq. 6)
GROUP_BASE_EXP = 4        # K_1 = 2^4 = 16, doubled every layer (paper Eq. 5)
NORMS = ("group", "batch")
SKIP_CLIP_QUANTILE = 0.001   # skip input is clipped to the [q, 1 - q] quantiles of each training feature (as thesis Eq. 3.1)


def default_groups(n_layers: int) -> tuple:
    """Paper Eq. (5): K_l = 2^(d0 + l - 1), i.e. 16, 32, 64, ..."""
    return tuple(2 ** (GROUP_BASE_EXP + level) for level in range(n_layers))


class _Adam:
    __slots__ = ("m", "v", "t", "b1", "b2")

    def __init__(self, shape, b1: float = 0.9, b2: float = 0.999):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0
        self.b1, self.b2 = b1, b2

    def delta(self, grad: np.ndarray, lr: float) -> np.ndarray:
        self.t += 1
        self.m = self.b1 * self.m + (1.0 - self.b1) * grad
        self.v = self.b2 * self.v + (1.0 - self.b2) * grad * grad
        m_hat = self.m / (1.0 - self.b1 ** self.t)
        v_hat = self.v / (1.0 - self.b2 ** self.t)
        return -lr * m_hat / (np.sqrt(v_hat) + EPS)


class _Layer:
    """One hidden layer plus the group matrices of its goodness and normalisation."""

    def __init__(self, in_dim: int, width: int, n_groups: int, rng: np.random.Generator):
        self.W = rng.standard_normal((in_dim, width)) * np.sqrt(2.0 / in_dim)
        self.b = np.zeros(width)
        self.opt_W = _Adam(self.W.shape)
        self.opt_b = _Adam(self.b.shape)
        # contiguous, near-equal groups: G (width, K) averages a group, M (K, width) broadcasts it back
        bounds = np.linspace(0, width, n_groups + 1).astype(int)
        self.G = np.zeros((width, n_groups))
        for k in range(n_groups):
            self.G[bounds[k]:bounds[k + 1], k] = 1.0 / (bounds[k + 1] - bounds[k])
        self.M = (self.G > 0).astype(np.float64).T
        # population statistics of batch normalisation, set when the layer is frozen
        self.mu = np.zeros(width)
        self.var = np.ones(width)


class _Head:
    """Linear readout from one layer's group goodness to that layer's [0, 1]-scaled residual."""

    def __init__(self, n_features: int):
        self.w_out = np.zeros(n_features)
        self.b_out = np.zeros(1)
        self.opt_W = _Adam(self.w_out.shape)
        self.opt_b = _Adam(self.b_out.shape)


class FFResMSERegressor:

    def __init__(self, in_size: int, hidden=(64, 32, 16), groups=None, norm: str = "group",
                 seed: int = 42):
        if norm not in NORMS:
            raise ValueError(f"unknown norm {norm!r}; choices: {NORMS}")
        self.in_size = int(in_size)
        self.hidden = tuple(int(h) for h in hidden)
        self.norm = norm
        groups = default_groups(len(self.hidden)) if groups is None else tuple(groups)
        if len(groups) != len(self.hidden):
            raise ValueError(f"need one group count per hidden layer, got {groups} for {self.hidden}")
        # every group keeps at least two units (one for a single-unit layer)
        self.groups = tuple(max(1, min(int(k), w // 2)) for k, w in zip(groups, self.hidden))

        # same generator and draw order as FF-MSE: layer 1 is initialised identically
        rng = np.random.default_rng(seed)
        self.layers: list[_Layer] = []
        dim = self.in_size
        for width, k in zip(self.hidden, self.groups):
            self.layers.append(_Layer(dim, width, k, rng))
            dim = width + self.in_size           # input skip connection: [norm(h), x]
        self.heads = [_Head(k) for k in self.groups]

        # per-feature range of the standardised training inputs, the clip bounds of the skip input
        # (set by ``fit_skip_range``)
        self.skip_lo = None
        self.skip_hi = None
        # per-layer min-max scaling of that layer's residual target (set by ``set_target``)
        self.t_lo = [0.0] * len(self.layers)
        self.t_span = [1.0] * len(self.layers)
        # per-epoch training loss of every layer / head (diagnostics only)
        self.history = {"layers": [[] for _ in self.layers], "heads": [[] for _ in self.layers]}

    # ── residual targets ────────────────────────────────────────────────────

    def set_target(self, level: int, residual: np.ndarray) -> np.ndarray:
        """Fit the [0, 1] scaling of layer ``level``'s residual target and return the scaled target."""
        self.t_lo[level] = float(np.min(residual))
        self.t_span[level] = float(np.max(residual) - np.min(residual)) + EPS
        return (residual - self.t_lo[level]) / self.t_span[level]

    # ── forward pieces ──────────────────────────────────────────────────────

    @staticmethod
    def normalize_input(X: np.ndarray) -> np.ndarray:
        """Length-normalise the raw input rows, ``x / ||x||`` (the FF layer of paper section 3); layer 1's input.

        Without it a single extreme feature value (UJIIndoorLoc's official test file has standardised
        entries of several hundred) makes layer 1's activity, and with it the squared-activation
        goodness that feeds the heads, explode.
        """
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return X / np.sqrt((X * X).sum(axis=1, keepdims=True) + EPS)

    def skip_input(self, X: np.ndarray) -> np.ndarray:
        """The input as re-injected into every deeper layer: the standardised ``x`` itself (thesis Eq. 3.7),
        clipped per feature to the robust training range of ``fit_skip_range`` (quantiles ``SKIP_CLIP_QUANTILE``).

        The clip touches only extreme values (the outer ~0.2 % of a feature's training values, and anything
        outside that range at test time); everywhere else the skip input is exactly ``x``.  It is needed because
        ``x`` is unbounded and layers 2.. cannot cope with it: UJIIndoorLoc's standardised features reach 141 in
        *training* (near-constant access-point columns) and 370 in the official test file, and Machine Tool Wear's
        random test splits 89..183 against ~35 in training.  Layers 2.. then diverge, in training (UJI: train MSE
        5e10 after 5 epochs, the min/max range does not help because the extremes are training rows) or on the
        out-of-range test rows (Machine Tool Wear: test MSE 6.6 against 0.055 with the clip).
        """
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if self.skip_lo is None:
            raise RuntimeError("fit_skip_range() must be called on the training inputs before the skip input is used")
        return np.clip(X, self.skip_lo, self.skip_hi)

    def fit_skip_range(self, X_train: np.ndarray, q: float = SKIP_CLIP_QUANTILE) -> None:
        """Remember the robust per-feature range of the (standardised) training inputs for ``skip_input``:
        the ``q`` and ``1 - q`` quantiles of every feature (``q = 0`` is the plain min / max)."""
        X_train = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        self.skip_lo = np.quantile(X_train, q, axis=0)
        self.skip_hi = np.quantile(X_train, 1.0 - q, axis=0)

    def activity(self, level: int, a: np.ndarray) -> np.ndarray:
        """ReLU activity ``h`` of one layer given its input ``a``."""
        layer = self.layers[level]
        return np.maximum(0.0, a @ layer.W + layer.b)

    def freeze(self, level: int, h: np.ndarray) -> None:
        """Called once a layer is trained: batch normalisation takes its population statistics."""
        if self.norm == "batch":
            layer = self.layers[level]
            layer.mu = h.mean(axis=0)
            layer.var = np.maximum(0.0, (h * h).mean(axis=0) - layer.mu * layer.mu)

    def normalize(self, level: int, h: np.ndarray) -> np.ndarray:
        """Group-wise (paper Eq. 6) or batch normalisation of ``h``."""
        layer = self.layers[level]
        if self.norm == "group":
            mu = h @ layer.G                                            # group mean, (n, K)
            var = np.maximum(0.0, (h * h) @ layer.G - mu * mu)          # group variance
            return (h - mu @ layer.M) / np.sqrt(var @ layer.M + NORM_EPS)
        return (h - layer.mu) / np.sqrt(layer.var + NORM_EPS)

    def next_input(self, level: int, h: np.ndarray, skip: np.ndarray) -> np.ndarray:
        """What layer ``level + 1`` receives: the normalised activity of ``level`` and the raw input."""
        return np.concatenate([self.normalize(level, h), skip], axis=1)

    def group_features(self, level: int, h: np.ndarray) -> np.ndarray:
        """Group goodness of one layer, mean squared activation per group (paper Eq. 2), (n, K)."""
        return (h * h) @ self.layers[level].G

    # ── local training of one layer ─────────────────────────────────────────

    def _local_step(self, layer: _Layer, a_b: np.ndarray, t_b: np.ndarray):
        """Local MSE of one batch and its gradient (nothing flows to the layers below)."""
        m, width = len(a_b), layer.W.shape[1]
        z = a_b @ layer.W + layer.b
        e = np.maximum(0.0, z).mean(axis=1) - t_b                      # y_hat_l - t, (m,)
        g_z = (2.0 / (m * width)) * e[:, None] * (z > 0)               # dL/dz, (m, width)
        return float((e * e).sum()), a_b.T @ g_z, g_z.sum(axis=0)

    def train_step(self, level: int, a_b: np.ndarray, t_b: np.ndarray, lr: float) -> float:
        layer = self.layers[level]
        loss, grad_W, grad_b = self._local_step(layer, a_b, t_b)
        layer.W += layer.opt_W.delta(grad_W, lr)
        layer.b += layer.opt_b.delta(grad_b, lr)
        return loss

    def train_layer(self, level: int, a: np.ndarray, t: np.ndarray, lr: float, epochs: int,
                    batch: int, rng: np.random.Generator, log_every: int = 10) -> None:
        """Train one layer on its local MSE for a fixed number of epochs (``t``: its [0, 1]-scaled residual)."""
        n = len(t)
        batch = min(batch, n)
        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            total = 0.0
            for start in range(0, n - batch + 1, batch):
                idx = perm[start:start + batch]
                total += self.train_step(level, a[idx], t[idx], lr)
            self.history["layers"][level].append(total / (n // batch * batch))
            if ep == 1 or ep % log_every == 0 or ep == epochs:
                print(f"    L{level + 1} epoch {ep:>3d}/{epochs}  local MSE={self.history['layers'][level][-1]:.4f}")

    # ── training of a layer's head on its frozen goodness vector ────────────

    def head_step(self, level: int, F_b: np.ndarray, t_b: np.ndarray, lr: float) -> float:
        head = self.heads[level]
        e = F_b @ head.w_out + head.b_out - t_b
        g = (2.0 / len(F_b)) * e
        head.w_out += head.opt_W.delta(F_b.T @ g, lr)
        head.b_out += head.opt_b.delta(g.sum(keepdims=True), lr)
        return float((e * e).sum())

    def train_head(self, level: int, F: np.ndarray, t: np.ndarray, lr: float, epochs: int, batch: int,
                   rng: np.random.Generator, log_every: int = 10) -> None:
        """MSE regression of the layer's [0, 1]-scaled residual from its detached group goodness."""
        n = len(t)
        batch = min(batch, n)
        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            total = 0.0
            for start in range(0, n - batch + 1, batch):
                idx = perm[start:start + batch]
                total += self.head_step(level, F[idx], t[idx], lr)
            self.history["heads"][level].append(total / (n // batch * batch))
            if ep == 1 or ep % log_every == 0 or ep == epochs:
                print(f"    L{level + 1} head epoch {ep:>3d}/{epochs}  MSE={self.history['heads'][level][-1]:.4f}")

    def layer_prediction(self, level: int, F: np.ndarray) -> np.ndarray:
        """Layer ``level``'s prediction of its residual on the target scale, from its group goodness ``F``."""
        head = self.heads[level]
        return (F @ head.w_out + head.b_out) * self.t_span[level] + self.t_lo[level]

    # ── inference ───────────────────────────────────────────────────────────

    def _cascade(self, X: np.ndarray):
        """ReLU activity ``h`` of every layer for a batch of inputs (one forward sweep)."""
        a, skip = self.normalize_input(X), self.skip_input(X)
        out = []
        for level in range(len(self.layers)):
            h = self.activity(level, a)
            out.append(h)
            if level < len(self.layers) - 1:
                a = self.next_input(level, h, skip)
        return out

    def layer_predictions(self, X: np.ndarray) -> list:
        """Every layer's prediction of its own residual, target scale; ``predict`` is their sum."""
        return [self.layer_prediction(level, self.group_features(level, h))
                for level, h in enumerate(self._cascade(X))]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prediction on the scale the targets were given in to ``set_target`` (standardised): sum over layers."""
        total = 0.0
        for level, h in enumerate(self._cascade(X)):
            total = total + self.layer_prediction(level, self.group_features(level, h))
        return total
