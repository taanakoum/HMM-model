"""aeon MiniRocket as a label-free transform fitted on fit-tool windows only.

MiniRocket draws its bias values from quantiles of the convolution outputs of the data it is fitted on,
so `fit` must only ever see fit tools (harness.context enforces this). The ridge on top is the lab's
tool-balanced ridge with tool-grouped penalty tuning, not aeon's RidgeCV (whose efficient leave-one-out
runs over samples, leaking neighbouring windows of the same tool).
"""

import numpy as np

N_KERNELS = 2000  # bounded configuration (aeon rounds to a multiple of 84)


class RocketFeatures:
    def __init__(self, n_kernels=N_KERNELS, seed=0):
        self.n_kernels, self.seed, self.n_out = n_kernels, seed, None

    @staticmethod
    def _clean(w):
        # Per-window, per-axis centring; an unknown axis or bin is 0 after centring (no level leak) and
        # the arm keeps the bank / usage blocks for absolute levels.
        w = np.asarray(w, float)
        mean = np.nanmean(np.where(np.isfinite(w), w, np.nan), axis=2, keepdims=True)
        w = w - np.nan_to_num(mean)
        return np.nan_to_num(w, nan=0.0).astype(np.float32)

    def fit(self, windows):
        try:
            from aeon.transformations.collection.convolution_based import MiniRocket
        except ImportError:  # older aeon layout
            from aeon.transformations.collection.rocket import MiniRocket
        try:
            self.tr = MiniRocket(n_kernels=self.n_kernels, random_state=self.seed)
        except TypeError:
            self.tr = MiniRocket(num_kernels=self.n_kernels, random_state=self.seed)
        self.tr.fit(self._clean(windows))
        self.n_out = self.transform(windows[:1]).shape[1]
        return self

    def transform(self, windows):
        return np.asarray(self.tr.transform(self._clean(windows)), float)
