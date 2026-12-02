"""A small LSTM regressor implemented in NumPy (Hochreiter & Schmidhuber, 1997).

PyTorch/Keras DLLs are blocked by the Windows Application Control policy on the
project machine, so the report's LSTM is implemented directly: standard
input/forget/output/cell gates, back-propagation through time, Adam, L2 and
gradient-norm clipping.  ``tests/test_lstm.py`` checks the analytic gradients
against finite differences.

Inputs are min-max scaled with parameters computed on the training fold only
(report Section 6.5).  The final hidden state is concatenated with static
features (target-month calendar) before a linear output layer.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class MinMax:
    def fit(self, x: np.ndarray, axis):
        self.lo = np.nanmin(x, axis=axis, keepdims=True)
        self.hi = np.nanmax(x, axis=axis, keepdims=True)
        self.span = np.where(self.hi - self.lo > 1e-12, self.hi - self.lo, 1.0)
        return self

    def transform(self, x):
        return np.nan_to_num((x - self.lo) / self.span, nan=0.5)

    def inverse(self, x):
        return x * self.span + self.lo


class NumpyLSTMRegressor:
    def __init__(self, hidden_size: int = 8, epochs: int = 150, learning_rate: float = 0.01,
                 l2: float = 1e-4, seed: int = 0, clip_norm: float = 5.0):
        self.hidden_size, self.epochs, self.learning_rate = hidden_size, epochs, learning_rate
        self.l2, self.seed, self.clip_norm = l2, seed, clip_norm

    # -- parameters ---------------------------------------------------------
    def _init_params(self, n_inputs: int, n_static: int) -> dict:
        rng = np.random.default_rng(self.seed)
        H = self.hidden_size
        scale_in, scale_h = 1.0 / np.sqrt(max(n_inputs, 1)), 1.0 / np.sqrt(H)
        b = np.zeros(4 * H)
        b[H:2 * H] = 1.0  # forget-gate bias
        return {"W": rng.normal(0, scale_in, (n_inputs, 4 * H)),
                "U": rng.normal(0, scale_h, (H, 4 * H)), "b": b,
                "Wo": rng.normal(0, 1.0 / np.sqrt(H + n_static), (H + n_static,)), "bo": np.zeros(1)}

    # -- forward/backward ---------------------------------------------------
    def _forward(self, p: dict, X: np.ndarray, S: np.ndarray):
        n, T, _ = X.shape
        H = self.hidden_size
        h, c = np.zeros((n, H)), np.zeros((n, H))
        cache = []
        for t in range(T):
            z = X[:, t, :] @ p["W"] + h @ p["U"] + p["b"]
            i, f, o = _sigmoid(z[:, :H]), _sigmoid(z[:, H:2 * H]), _sigmoid(z[:, 2 * H:3 * H])
            g = np.tanh(z[:, 3 * H:])
            c_new = f * c + i * g
            h_new = o * np.tanh(c_new)
            cache.append((X[:, t, :], h, c, i, f, o, g, c_new))
            h, c = h_new, c_new
        head = np.concatenate([h, S], axis=1)
        return head @ p["Wo"] + p["bo"][0], head, cache

    def loss_and_grads(self, p: dict, X: np.ndarray, S: np.ndarray, y: np.ndarray):
        n = len(y)
        H = self.hidden_size
        yhat, head, cache = self._forward(p, X, S)
        err = yhat - y
        loss = 0.5 * float(np.mean(err ** 2)) + 0.5 * self.l2 * sum(float(np.sum(p[k] ** 2)) for k in ("W", "U", "Wo"))
        g = {k: np.zeros_like(v) for k, v in p.items()}
        dy = err / n
        g["Wo"] = head.T @ dy + self.l2 * p["Wo"]
        g["bo"] = np.array([dy.sum()])
        dh = np.outer(dy, p["Wo"][:H])
        dc = np.zeros_like(dh)
        for x_t, h_prev, c_prev, i, f, o, gg, c_t in reversed(cache):
            tanh_c = np.tanh(c_t)
            do = dh * tanh_c
            dc = dc + dh * o * (1 - tanh_c ** 2)
            dz = np.concatenate([dc * gg * i * (1 - i), dc * c_prev * f * (1 - f),
                                 do * o * (1 - o), dc * i * (1 - gg ** 2)], axis=1)
            g["W"] += x_t.T @ dz
            g["U"] += h_prev.T @ dz
            g["b"] += dz.sum(axis=0)
            dh = dz @ p["U"].T
            dc = dc * f
        g["W"] += self.l2 * p["W"]
        g["U"] += self.l2 * p["U"]
        return loss, g

    # -- public API -----------------------------------------------------------
    def fit(self, X_seq: np.ndarray, X_static: np.ndarray, y: np.ndarray):
        X_seq = np.asarray(X_seq, float)
        X_static = np.asarray(X_static, float).reshape(len(X_seq), -1)
        y = np.asarray(y, float)
        if len(y) < 10:
            raise ValueError("LSTM needs at least 10 training sequences")
        self.x_scaler = MinMax().fit(X_seq, axis=(0, 1))
        self.s_scaler = MinMax().fit(X_static, axis=0)
        self.y_scaler = MinMax().fit(y.reshape(-1, 1), axis=0)
        X = self.x_scaler.transform(X_seq)
        S = self.s_scaler.transform(X_static)
        t = self.y_scaler.transform(y.reshape(-1, 1)).ravel()
        p = self._init_params(X.shape[2], S.shape[1])
        m = {k: np.zeros_like(v) for k, v in p.items()}
        v = {k: np.zeros_like(val) for k, val in p.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        for step in range(1, self.epochs + 1):
            _, grads = self.loss_and_grads(p, X, S, t)
            norm = np.sqrt(sum(float(np.sum(gr ** 2)) for gr in grads.values()))
            scale = min(1.0, self.clip_norm / (norm + 1e-12))
            for k in p:
                gk = grads[k] * scale
                m[k] = b1 * m[k] + (1 - b1) * gk
                v[k] = b2 * v[k] + (1 - b2) * gk ** 2
                p[k] -= self.learning_rate * (m[k] / (1 - b1 ** step)) / (np.sqrt(v[k] / (1 - b2 ** step)) + eps)
        self.params_ = p
        return self

    def predict(self, X_seq: np.ndarray, X_static: np.ndarray) -> np.ndarray:
        X = self.x_scaler.transform(np.asarray(X_seq, float))
        S = self.s_scaler.transform(np.asarray(X_static, float).reshape(len(X), -1))
        yhat, _, _ = self._forward(self.params_, X, S)
        return self.y_scaler.inverse(yhat.reshape(-1, 1)).ravel()
