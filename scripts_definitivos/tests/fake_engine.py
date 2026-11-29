"""Motor numpy con la misma interfaz que TorchEngine: clasificador por centroides de clase (aprende con train_batch)."""
import pickle
import numpy as np


class FakeEngine:
    def __init__(self, C=15, lr0=1.0, freeze_after=None, crash_at_batch=None, seed=0, nan_batches=()):
        rng = np.random.default_rng(seed)
        self.C = C
        self.means = rng.normal(0, 0.5, (C, 3))
        self.cnt = np.zeros(C)
        self.lr = lr0
        self.epoch = 0
        self.freeze_after = freeze_after
        self.crash_at_batch = crash_at_batch
        self.nan_batches = set(nan_batches)
        self.n_train_batches = 0
        self.training = True

    # --- interfaz
    def set_train(self):
        self.training = True
        self.epoch += 1

    def set_eval(self):
        self.training = False

    def _predict(self, xyz):
        d = ((xyz[:, :, None, :] - self.means[None, None]) ** 2).sum(-1)
        return d.argmin(-1).astype(np.int64), d

    def _loss(self, d, y):
        picked = np.take_along_axis(d, y[:, :, None], 2)[:, :, 0]
        w = np.where(y == 0, 0.03, 1.0)
        return float((picked * w).sum()), float(w.sum())

    def train_batch(self, xyz, y):
        self.n_train_batches += 1
        if self.crash_at_batch is not None and self.n_train_batches == self.crash_at_batch:
            raise RuntimeError("caída simulada")
        pred, d = self._predict(xyz)
        ls, ws = self._loss(d, y)
        if self.n_train_batches in self.nan_batches or 'all' in self.nan_batches:
            return pred, float('nan'), ws
        if self.freeze_after is None or self.epoch <= self.freeze_after:
            for c in range(self.C):
                m = (y == c)
                if m.any():
                    k = m.sum(); mu = xyz[m].mean(0)
                    self.means[c] = (self.means[c] * self.cnt[c] + mu * k) / (self.cnt[c] + k); self.cnt[c] += k
        return pred, ls, ws

    def eval_batch(self, xyz, y, seed):
        pred, d = self._predict(xyz)
        ls, ws = self._loss(d, y)
        return pred, ls, ws

    def step_scheduler(self):
        self.lr *= 0.9

    def current_lr(self):
        return float(self.lr)

    def save(self, path, extra):
        with open(path, "wb") as f:
            pickle.dump({"means": self.means, "cnt": self.cnt, "lr": self.lr, "epoch": self.epoch, "extra": extra,
                         "nb": self.n_train_batches}, f)

    def load(self, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.means, self.cnt, self.lr, self.epoch, self.n_train_batches = d["means"], d["cnt"], d["lr"], d["epoch"], d["nb"]
        return d["extra"]
