"""
Adam Residual Cascade - the backprop control for the Local Residual Cascade
===========================================================================
Same architecture, same objective and the same tricks as
``../fo_local_residual_cascade/model.py`` - the *only* difference is the credit
assignment: here the gradient of every per-layer loss is propagated backwards
through the whole network (classic backprop + Adam), while the forward-only
version cuts the gradient at each layer boundary.  Everything else is held
constant so that a comparison isolates "does backprop still profit from the
optimisations that were invented to repair greedy layer-wise learning?".

Structure (``L`` hidden layers, widths ``hidden``)::

    u_0 = x                             (standardised inputs)
    u_l = [ s_{l-1} , x ]               input skip connection, l > 0
    z_l = u_l W_l + b_l
    h_l = leaky_relu(z_l)
    s_l = layer_norm(h_l)                representation passed on + head input
    r_l = s_l v_l + c_l                  per-layer prediction head (scalar)

    y_hat = sum_l g_l * r_l              g_0 = 1, g_{l>0} = `shrink`

Residual cascade (deep supervision with boosting targets)::

    t_0 = y
    t_l = t_{l-1} - g_{l-1} * r_{l-1}    target of layer l = what is still unexplained
    e_l = r_l - t_l

    L = sum_l [ 1/2 * mean(e_l^2) + lambda_var * var_hinge(s_l)
                                  + lambda_cov * cov_penalty(s_l) ]

The targets ``t_l`` are treated as constants (they are statistics of the
current predictions, exactly as in the forward-only version), but the error of
layer ``l`` now also reaches layers ``< l``: ``u_{l} = [s_{l-1}, x]``, so
``dL/ds_{l-1}`` receives a contribution from layer ``l`` on top of its own
head.  That extra term is the whole difference between this file and the
forward-only one::

    g_task_l = e_l v_l^T / n  +  carry_{l+1}        carry_L = 0 (forward-only: always 0)
    g_s_l    = g_task_l + capped anti-collapse gradient
    g_z_l    = layernorm_vjp(g_s_l) * leaky'(z_l)
    carry_l  = (g_z_l W_l^T)[:, :width_{l-1}]       the s_{l-1} block of dL/du_l

Kept from the forward-only version: input skip connections, boosting-style
residual targets with shrinkage, layer normalisation, leaky ReLU, the capped
variance/covariance anti-collapse regulariser, per-parameter Adam with
per-tensor gradient clipping, decoupled per-epoch weight decay and the
validation-selected cascade depth.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8


# ── normalisation helpers ───────────────────────────────────────────────────

def _layer_norm(a: np.ndarray):
    c = a - a.mean(axis=1, keepdims=True)
    sigma = np.sqrt((c * c).mean(axis=1, keepdims=True) + EPS)
    return c / sigma, sigma


def _layer_norm_vjp(g_s: np.ndarray, s: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Gradient w.r.t. the pre-normalisation activations."""
    return (g_s
            - g_s.mean(axis=1, keepdims=True)
            - s * (g_s * s).mean(axis=1, keepdims=True)) / sigma


# ── Adam state ──────────────────────────────────────────────────────────────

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
    """One hidden layer plus its own prediction head."""

    def __init__(self, fan_in: int, width: int, rng: np.random.Generator):
        self.W = rng.standard_normal((fan_in, width)) * np.sqrt(2.0 / fan_in)
        self.b = np.zeros(width)
        self.v = rng.standard_normal(width) / np.sqrt(width)
        self.c = np.zeros(1)
        self.opt = {name: _Adam(getattr(self, name).shape) for name in ("W", "b", "v", "c")}


# ── the model ───────────────────────────────────────────────────────────────

class AdamResidualCascade:

    def __init__(self, in_size: int, hidden=(64, 32, 16), leak: float = 0.1,
                 shrink: float = 1.0, lambda_var: float = 0.1,
                 lambda_cov: float = 0.01, reg_cap: float = 1.0,
                 weight_decay: float = 0.0, grad_clip: float = 5.0, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.in_size = int(in_size)
        self.hidden = tuple(hidden)
        self.leak = float(leak)
        self.lambda_var = float(lambda_var)
        self.lambda_cov = float(lambda_cov)
        self.reg_cap = float(reg_cap)
        self.weight_decay = float(weight_decay)
        self._wd_step = self.weight_decay
        self.grad_clip = float(grad_clip)
        self.gains = np.array([1.0] + [float(shrink)] * (len(self.hidden) - 1))
        self.layers = [
            _Layer(self.in_size if i == 0 else self.hidden[i - 1] + self.in_size, w, rng)
            for i, w in enumerate(self.hidden)
        ]
        self.active_depth = len(self.layers)   # how many cascade terms inference sums up

    def set_steps_per_epoch(self, steps: int) -> None:
        """``weight_decay`` is given per epoch; spread it over that epoch's updates."""
        self._wd_step = self.weight_decay / max(1, int(steps))

    # ── forward ─────────────────────────────────────────────────────────────

    def _forward(self, X: np.ndarray, cache: bool = False, depth: int | None = None):
        preds, caches = [], []
        s_prev = None
        for i, lay in enumerate(self.layers[:depth]):
            u = X if i == 0 else np.concatenate((s_prev, X), axis=1)
            z = u @ lay.W + lay.b
            h = np.where(z > 0.0, z, self.leak * z)
            s, sigma = _layer_norm(h)
            preds.append(s @ lay.v + lay.c[0])
            if cache:
                caches.append((u, z, s, sigma))
            s_prev = s
        return preds, caches

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict standardised targets for standardised features ``X`` (n, d)."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        preds, _ = self._forward(X, depth=self.active_depth)
        return sum(g * p for g, p in zip(self.gains, preds))

    def depth_profile(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """MSE of the cascade truncated after each layer - shows whether depth pays off."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        preds, _ = self._forward(X)
        out, running = [], np.zeros(len(X))
        for g, p in zip(self.gains, preds):
            running = running + g * p
            out.append(float(np.mean((running - y) ** 2)))
        return np.array(out)

    def select_depth(self, X_val: np.ndarray, y_val: np.ndarray) -> int:
        """Keep only the cascade prefix that helps on held-out data."""
        self.active_depth = int(np.argmin(self.depth_profile(X_val, y_val))) + 1
        return self.active_depth

    # ── regularisation ──────────────────────────────────────────────────────

    def _anti_collapse_grad(self, s: np.ndarray):
        """Gradient of the variance-hinge + covariance penalty w.r.t. ``s``."""
        n, d = s.shape
        if n < 3 or (self.lambda_var == 0.0 and self.lambda_cov == 0.0):
            return None
        centred = s - s.mean(axis=0, keepdims=True)
        g = np.zeros_like(s)
        if self.lambda_var > 0.0:
            std = np.sqrt((centred * centred).sum(axis=0) / (n - 1) + EPS)
            # hinge at 1: units whose batch variance has collapsed get spread out again
            coef = np.where(std < 1.0, -self.lambda_var / (d * (n - 1) * std), 0.0)
            g += centred * coef
        if self.lambda_cov > 0.0:
            cov = (centred.T @ centred) / (n - 1)
            np.fill_diagonal(cov, 0.0)
            g += (4.0 * self.lambda_cov / (d * (n - 1))) * (centred @ cov)
        return g

    def _capped_reg_grad(self, s: np.ndarray, g_task: np.ndarray):
        """Anti-collapse gradient, never allowed to outweigh the task gradient."""
        g_reg = self._anti_collapse_grad(s)
        if g_reg is None or self.reg_cap <= 0.0:
            return 0.0
        limit = self.reg_cap * float(np.linalg.norm(g_task))
        norm = float(np.linalg.norm(g_reg))
        return g_reg * (limit / norm) if norm > limit > 0.0 else g_reg

    def _apply(self, lay: _Layer, grads: dict, lr: float) -> None:
        for name, grad in grads.items():
            norm = float(np.linalg.norm(grad))
            if norm > self.grad_clip:
                grad = grad * (self.grad_clip / norm)
            param = getattr(lay, name)
            param[...] += lay.opt[name].delta(grad, lr)
            if self._wd_step > 0.0 and name in ("W", "v"):
                param *= 1.0 - lr * self._wd_step   # decoupled, AdamW-style

    # ── backprop training ───────────────────────────────────────────────────

    def train_batch(self, X: np.ndarray, y: np.ndarray, lr: float) -> float:
        """One Adam step on the summed per-layer losses, with full backprop."""
        n = X.shape[0]
        preds, caches = self._forward(X, cache=True)

        targets, running = [], np.asarray(y, dtype=np.float64).copy()
        for gain, r in zip(self.gains, preds):
            targets.append(running)
            running = running - gain * r       # boosting residual, treated as a constant

        loss = 0.0
        grads: list = [None] * len(self.layers)
        carry = 0.0                            # dL/ds_l coming from the layer above
        for level in reversed(range(len(self.layers))):
            lay = self.layers[level]
            u, z, s, sigma = caches[level]
            e = preds[level] - targets[level]
            loss += float(np.mean(e * e))
            e_mean = e / n

            g_task = np.outer(e_mean, lay.v) + carry
            g_s = g_task + self._capped_reg_grad(s, g_task)
            g_z = _layer_norm_vjp(g_s, s, sigma) * np.where(z > 0.0, 1.0, self.leak)
            grads[level] = {
                "W": u.T @ g_z,
                "b": g_z.sum(axis=0),
                "v": s.T @ e_mean,
                "c": np.array([e_mean.sum()]),
            }
            if level > 0:
                carry = (g_z @ lay.W.T)[:, :self.hidden[level - 1]]

        for lay, grad in zip(self.layers, grads):   # update only after the full backward pass
            self._apply(lay, grad, lr)
        return loss
