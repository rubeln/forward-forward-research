"""
FO-RCT - Forward-Once plus input skip connections and residual cascade targets
==============================================================================
An enhanced version of ``../fo_basic`` in its ``forward_once`` mode (``ForwardOnceRegressor``), in the same
way ``../ff_res_distance_aware_neg_sampling`` enhances ``../ff_mse``.  Everything of Forward-Once is kept:
online training with one sample per update, ``input -> 64 -> 32 -> 16`` ReLU layers whose inputs get a
bias neuron and are L2-normalised, the goodness-style layer update ``W -= lr_fo * outer(a, e * 2 h relu'(z))``
with a clipped update vector, a linear output neuron trained with the clipped delta rule
(``lr_out``), no backpropagation, final-epoch weights.  Two things are added:

1. **Input skip connections.**  Layer 1 sees ``bias_norm(x) = [x, 1] / ||[x, 1]||`` as in Forward-Once.  Every
   deeper layer ``l > 1`` receives the normalised activity of the layer below *and* that same input again,
   concatenated::

       a_l = [ bias_norm(h_{l-1}) ,  bias_norm(x) ]

   so depth never takes the features away from a layer, however little the layer below keeps of them.  Both
   parts are unit vectors, which keeps the scale of a layer's input (and with it the step size of the
   per-sample update ``lr_fo * outer(a, d)``) the same for all layers; a skip of the raw standardised
   ``x`` would make the effective step grow with the number of features (UJIIndoorLoc: 520).

2. **Residual cascade targets.**  Forward-Once feeds the one final error back to every layer.  Here each
   layer ``l`` has a linear head ``yhat_l = w_l . bias_norm(h_l) + b_l`` of its own and is only asked to explain
   the part of ``y`` the shallower layers have left unexplained::

       r_1 = y,      r_{l+1} = r_l - yhat_l,      e_l = yhat_l - r_l

   The error ``e_l`` replaces Forward-Once's global error in layer ``l``'s update and in its head's delta rule.
   The final prediction is the sum over all layers, ``yhat = sum_l yhat_l``.

All layers and heads are updated simultaneously from one forward sweep per sample (nothing is frozen, nothing is
propagated backwards): the residual of layer ``l + 1`` is computed with the current weights from the *pre-update*
prediction of layer ``l`` (a constant for that update).  Prediction never uses the target: ``predict`` forwards
``x`` only.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8

# hyper-parameters of ../fo_basic (forward_once mode), changed there and here together
LR_FO = 0.8e-3  # layers
LR_OUT = 0.8e-2  # heads
GRAD_CLIP = 1.0  # norm clip of a layer's update vector / abs clip of a head's error


def _bias_norm(H: np.ndarray) -> np.ndarray:
    """Append a bias neuron (value 1) to every row and L2-normalise the row."""
    H = np.concatenate([H, np.ones((len(H), 1))], axis=1)
    return H / (np.sqrt((H * H).sum(axis=1, keepdims=True)) + EPS)


class FORCTRegressor:
    def __init__(
        self,
        in_size: int,
        hidden=(64, 32, 16),
        seed: int = 42,
        lr_fo: float = LR_FO,
        lr_out: float = LR_OUT,
        grad_clip: float = GRAD_CLIP,
    ):
        self.in_size = int(in_size)
        self.hidden = tuple(int(h) for h in hidden)
        self.nh = len(self.hidden)
        self.lr_fo, self.lr_out, self.grad_clip = lr_fo, lr_out, grad_clip

        # same generator, init scale (He) and draw order as ForwardOnceRegressor: layer 1 is initialised
        # identically, deeper layers see the wider ``[bias_norm(h), bias_norm(x)]`` input
        rng = np.random.default_rng(seed)
        self.W: list = []
        dim = self.in_size + 1  # +1: built-in bias neuron
        for width in self.hidden:
            self.W.append(rng.standard_normal((dim, width)) * np.sqrt(2.0 / dim))
            dim = (width + 1) + (
                self.in_size + 1
            )  # input skip connection: [bias_norm(h), bias_norm(x)]
        self.w_out: list = []
        for width in self.hidden:  # one linear head per layer
            self.w_out.append(rng.standard_normal(width + 1) * np.sqrt(2.0 / (width + 1)))
        self.b_out = np.zeros(self.nh)

    # ── forward ─────────────────────────────────────────────────────────────

    def _cascade(self, X: np.ndarray):
        """One forward sweep for a batch ``X`` (n, d): per layer its input, pre-activation, activity, normalised
        activity and head prediction ``yhat_l`` (n,)."""
        a0 = _bias_norm(np.atleast_2d(np.asarray(X, dtype=np.float64)))
        a = a0
        ins, zs, hs, hns, preds = [], [], [], [], []
        for layer in range(self.nh):
            z = a @ self.W[layer]
            h = np.maximum(0.0, z)
            hn = _bias_norm(h)
            ins.append(a)
            zs.append(z)
            hs.append(h)
            hns.append(hn)
            preds.append(hn @ self.w_out[layer] + self.b_out[layer])
            a = np.concatenate([hn, a0], axis=1)
        return ins, zs, hs, hns, preds

    def layer_predictions(self, X: np.ndarray) -> list:
        """Every layer's prediction of its own residual, (n,) each; ``predict`` is their sum."""
        return self._cascade(X)[4]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prediction on the scale the targets were trained on (standardised): sum over the layers' heads."""
        total = 0.0
        for p in self._cascade(X)[4]:
            total = total + p
        return total

    # ── online training, one sample ─────────────────────────────────────────

    def train_sample(self, x: np.ndarray, y_true: float) -> list:
        """One simultaneous local update of every layer and head from one sample.

        Going up the cascade with the current weights: layer ``l``'s error is its head's prediction minus
        its residual target, the layer takes the Forward-Once goodness update with that error, its head the
        clipped delta rule, and the head's *pre-update* prediction is subtracted from the residual that
        becomes layer ``l + 1``'s target.  Returns the error ``e_l`` of every layer (diagnostics).
        """
        ins, zs, hs, hns, preds = self._cascade(np.asarray(x)[None, :])
        resid = float(y_true)
        errors = []
        for layer in range(self.nh):
            e = float(preds[layer][0]) - resid
            errors.append(e)

            h = hs[layer][0]
            d = e * 2.0 * h * (zs[layer][0] > 0.0)
            dn = np.sqrt(d @ d)
            if dn > self.grad_clip:
                d *= self.grad_clip / dn
            self.W[layer] -= self.lr_fo * np.outer(ins[layer][0], d)

            hn = hns[layer][0]
            ec = np.clip(e, -self.grad_clip, self.grad_clip)
            self.w_out[layer] -= self.lr_out * ec * hn
            self.b_out[layer] -= self.lr_out * ec

            resid = resid - float(preds[layer][0])
        return errors

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int,
        rng: np.random.Generator,
        log_every: int = 10,
        on_epoch=None,
    ) -> dict:
        """Online training for ``epochs`` epochs (a fresh permutation each epoch, one sample per update).
        Returns the per-epoch mean squared error ``e_l^2`` of every layer, measured on the fly."""
        n = len(y)
        history = [[] for _ in range(self.nh)]
        for ep in range(1, epochs + 1):
            tot = np.zeros(self.nh)
            for i in rng.permutation(n):
                tot += np.square(self.train_sample(X[i], y[i]))
            for layer in range(self.nh):
                history[layer].append(float(tot[layer]) / n)
            if ep == 1 or ep % log_every == 0 or ep == epochs:
                print(
                    f"    epoch {ep:>3d}/{epochs}  local MSE "
                    + "  ".join(
                        f"L{layer + 1}={history[layer][-1]:.4f}" for layer in range(self.nh)
                    )
                )
            if on_epoch is not None:
                on_epoch(ep)
        return {"layers": history}
