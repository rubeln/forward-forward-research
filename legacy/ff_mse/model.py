"""
FF-MSE - the naive Forward-Forward regression baseline
=======================================================
"FF-Baseline" / "FF-MSE" of the FFR paper (arXiv:2606.03927, start of section 4.1 and
Tables 1-2).  It is the "most intuitive adaptation of FF to regression": keep FF's local,
local training but replace the positive/negative contrast with a plain regression loss on
the layer's own activations.  There are no probe pairs, no negative samples, no ordinal soft
labels and no competition between neuron groups; that is exactly what the competitive FFR
objective (and this repository's ``ff_residual_goodness_landscape``) adds on top.

What each layer does (paper section 4.1 and appendix A.4: linear -> ReLU -> normalisation)
-------------------------------------------------------------------------------------------
Layer ``l`` receives the normalised activity of the layer below, treated as a constant::

    h        = relu(a W + b)
    y_hat_l  = mean_j h_j                      the layer's own scalar estimate
    L_l      = (y_hat_l - y)^2                 local MSE on the layer-wide mean, no negatives
    a_next   = norm(h)                         what the next layer receives

``dL_l/dW`` only involves this layer's input and activations, so the gradient never crosses a
layer boundary (stop-gradient on every input).

Simultaneous local training (no freezing)
-----------------------------------------
No layer is ever frozen.  All layers, and the linear head, are trained together with Adam in one
epoch loop: every mini-batch is pushed through the layers in order, each layer takes one local
update from its own loss, and the next layer receives the *current* normalised activity of the
layer below, which keeps changing while that layer trains.  The input distribution of a layer is
therefore non-stationary during training (a deeper layer chases a moving input), which is the
price of dropping the greedy, one-layer-at-a-time schedule.  Every layer, and the head, gets the
same number of epochs and updates.

Target: like the paper (appendix A.4) every loss, the layers' and the head's, is computed on the
target rescaled to [0, 1] with the training minimum and range.  ``predict`` maps back to the
shared protocol's scale (the standardised target), so the evaluation code is unchanged.

Normalisation (appendix A.4: "group-wise or batch normalization")
-----------------------------------------------------------------
* ``norm="group"`` (default; the paper's FF-MSE "uses grouped neurons"): Eq. (6), every neuron
  group is normalised to zero mean / unit variance over its own units, per sample.
* ``norm="batch"``: every unit is normalised over the mini-batch while training and with running
  population statistics (exponential moving average of the batch statistics) at inference.  The
  statistics follow the layer while it trains, since there is no frozen layer to compute them on.

The learnable scale and shift of Eq. (6) are omitted (fixed to 1 and 0): the local loss is
computed *before* the normalisation, so they would never receive a gradient.  Computing the
loss after the normalisation is not possible either, since the layer-wide mean of normalised
activations is just the shift.

Multi-scale aggregation and readout
-----------------------------------
The ``n_l`` units of layer ``l`` are split into ``K_l`` contiguous groups (K_l = 16, 32, 64 for
the three layers, paper Eq. 5, capped at half of the layer width so that every group keeps at
least two units) and each group reports its goodness, the mean squared activation (Eq. 2)::

    g_{l,k} = mean_{j in group k} h_j^2

The goodness vectors of all layers are concatenated and a single linear head predicts the
target with MSE.  The head is trained on the detached goodness vectors (computed with the
current weights of the layers, before their update), the hidden layers never see its gradient.
Prediction is the head output only (no per-layer ensemble).

Note: the appendix also mentions a per-group MSE for FF-MSE.  This implementation uses the
layer-wide mean of section 4.1; groups only define the normalisation and the head's features.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8
NORM_EPS = 1e-5           # epsilon of the normalisation (paper Eq. 6)
GROUP_BASE_EXP = 4        # K_1 = 2^4 = 16, doubled every layer (paper Eq. 5)
NORMS = ("group", "batch")
BN_MOMENTUM = 0.1         # running-statistics update of the batch normalisation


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
        # running population statistics of batch normalisation (updated while the layer trains)
        self.mu = np.zeros(width)
        self.var = np.ones(width)
        self.stat_steps = 0


class _Head:
    """Linear readout from the concatenated goodness vectors to the [0, 1]-scaled target."""

    def __init__(self, n_features: int):
        self.w_out = np.zeros(n_features)
        self.b_out = np.zeros(1)
        self.opt_W = _Adam(self.w_out.shape)
        self.opt_b = _Adam(self.b_out.shape)


class FFMSERegressor:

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

        rng = np.random.default_rng(seed)
        self.layers: list[_Layer] = []
        dim = self.in_size
        for width, k in zip(self.hidden, self.groups):
            self.layers.append(_Layer(dim, width, k, rng))
            dim = width
        self.head = _Head(sum(self.groups))

        # min-max scaling of the target to [0, 1] (set by ``set_target``)
        self.t_lo = 0.0
        self.t_span = 1.0
        # per-epoch training loss of every layer / the head (diagnostics only)
        self.history = {"layers": [[] for _ in self.layers], "head": []}

    # ── target ──────────────────────────────────────────────────────────────

    def set_target(self, y: np.ndarray) -> np.ndarray:
        """Fit the [0, 1] scaling of the target on ``y`` and return the scaled target."""
        self.t_lo = float(np.min(y))
        self.t_span = float(np.max(y) - np.min(y)) + EPS
        return (y - self.t_lo) / self.t_span

    # ── forward pieces ──────────────────────────────────────────────────────

    @staticmethod
    def normalize_input(X: np.ndarray) -> np.ndarray:
        """Length-normalise the raw input rows, ``x / ||x||`` (the FF layer of paper section 3).

        Only layer 1 sees raw data; the later layers get the normalised activity of the layer below.
        Without it a single extreme feature value (UJIIndoorLoc's official test file has standardised
        entries of several hundred) makes layer 1's activity, and with it the squared-activation
        goodness that feeds the head, explode.
        """
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return X / np.sqrt((X * X).sum(axis=1, keepdims=True) + EPS)

    def activity(self, level: int, a: np.ndarray) -> np.ndarray:
        """ReLU activity ``h`` of one layer given the normalised activity ``a`` of the layer below."""
        layer = self.layers[level]
        return np.maximum(0.0, a @ layer.W + layer.b)

    def set_statistics(self, level: int, h: np.ndarray) -> None:
        """Set the batch-normalisation population statistics of a layer to those of ``h`` (diagnostics)."""
        if self.norm == "batch":
            layer = self.layers[level]
            layer.mu = h.mean(axis=0)
            layer.var = np.maximum(0.0, (h * h).mean(axis=0) - layer.mu * layer.mu)
            layer.stat_steps = 1

    def normalize(self, level: int, h: np.ndarray, train: bool = False) -> np.ndarray:
        """What the next layer receives: group-wise (paper Eq. 6) or batch normalisation of ``h``.

        Batch normalisation uses the statistics of ``h`` itself while training (and updates the running
        statistics from them) and the running statistics otherwise.
        """
        layer = self.layers[level]
        if self.norm == "group":
            mu = h @ layer.G                                            # group mean, (n, K)
            var = np.maximum(0.0, (h * h) @ layer.G - mu * mu)          # group variance
            return (h - mu @ layer.M) / np.sqrt(var @ layer.M + NORM_EPS)
        if train:
            mu = h.mean(axis=0)
            var = np.maximum(0.0, (h * h).mean(axis=0) - mu * mu)
            m = BN_MOMENTUM if layer.stat_steps else 1.0                # first batch initialises the statistics
            layer.mu = (1.0 - m) * layer.mu + m * mu
            layer.var = (1.0 - m) * layer.var + m * var
            layer.stat_steps += 1
            return (h - mu) / np.sqrt(var + NORM_EPS)
        return (h - layer.mu) / np.sqrt(layer.var + NORM_EPS)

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

    # ── head on the goodness vectors ────────────────────────────────────────

    def head_step(self, F_b: np.ndarray, t_b: np.ndarray, lr: float) -> float:
        head = self.head
        e = F_b @ head.w_out + head.b_out - t_b
        g = (2.0 / len(F_b)) * e
        head.w_out += head.opt_W.delta(F_b.T @ g, lr)
        head.b_out += head.opt_b.delta(g.sum(keepdims=True), lr)
        return float((e * e).sum())

    # ── simultaneous training of all layers and the head ────────────────────

    def train_batch(self, a_b: np.ndarray, t_b: np.ndarray, lr: float):
        """One mini-batch of simultaneous local training; ``a_b`` is layer 1's normalised input.

        Every layer is updated from its own local loss on the *current* normalised activity of the layer
        below (computed with the weights from before this update, treated as a constant), then the head
        is updated on the concatenated goodness of the same pre-update activities.  Returns the local
        loss (sum of squared errors) of every layer and of the head.
        """
        a, feats, losses = a_b, [], []
        for level in range(len(self.layers)):
            h = self.activity(level, a)
            feats.append(self.group_features(level, h))
            losses.append(self.train_step(level, a, t_b, lr))
            if level + 1 < len(self.layers):
                a = self.normalize(level, h, train=True)
        return losses, self.head_step(np.concatenate(feats, axis=1), t_b, lr)

    def train(self, A: np.ndarray, t: np.ndarray, lr: float, epochs: int, batch: int,
              rng: np.random.Generator, log_every: int = 10, on_epoch=None) -> None:
        """Train all layers and the head together for ``epochs`` epochs (``A``: layer 1's normalised
        inputs, ``t``: the [0, 1] target); ``on_epoch(ep)`` is called after every epoch."""
        n = len(t)
        batch = min(batch, n)
        used = n // batch * batch
        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            tot, tot_head = np.zeros(len(self.layers)), 0.0
            for start in range(0, n - batch + 1, batch):
                idx = perm[start:start + batch]
                losses, head_loss = self.train_batch(A[idx], t[idx], lr)
                tot += losses
                tot_head += head_loss
            for level in range(len(self.layers)):
                self.history["layers"][level].append(float(tot[level]) / used)
            self.history["head"].append(tot_head / used)
            if ep == 1 or ep % log_every == 0 or ep == epochs:
                print(f"    epoch {ep:>3d}/{epochs}  local MSE " +
                      "  ".join(f"L{lv + 1}={self.history['layers'][lv][-1]:.4f}" for lv in range(len(self.layers))) +
                      f"  head MSE={self.history['head'][-1]:.4f}")
            if on_epoch is not None:
                on_epoch(ep)

    # ── inference ───────────────────────────────────────────────────────────

    def _cascade(self, X: np.ndarray):
        """ReLU activity ``h`` of every layer for a batch of inputs (one forward sweep)."""
        a = self.normalize_input(X)
        out = []
        for level in range(len(self.layers)):
            h = self.activity(level, a)
            out.append(h)
            a = self.normalize(level, h)
        return out

    def features(self, X: np.ndarray) -> np.ndarray:
        """Concatenated multi-scale group goodness, shape (n, sum K_l)."""
        return np.concatenate([self.group_features(level, h)
                               for level, h in enumerate(self._cascade(X))], axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prediction on the scale the targets were given in to ``set_target`` (standardised)."""
        return (self.features(X) @ self.head.w_out + self.head.b_out) * self.t_span + self.t_lo

    def layer_estimates(self, X: np.ndarray) -> list:
        """Each layer's own estimate ``y_hat_l`` on the same scale as ``predict`` (diagnostics)."""
        return [h.mean(axis=1) * self.t_span + self.t_lo for h in self._cascade(X)]
