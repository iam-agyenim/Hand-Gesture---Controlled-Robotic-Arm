"""One Euro filter for landmark smoothing.

Casiez, G., Roussel, N. and Vogel, D. (2012). "1 Euro Filter: A Simple
Speed-based Low-pass Filter for Noisy Input in Interactive Systems."
Proc. CHI 2012, pp. 2527-2530. https://doi.org/10.1145/2207676.2208639

The idea: a first-order low-pass filter whose cutoff frequency rises with the
signal's speed. When the hand is still, the cutoff is low (``min_cutoff``) and
jitter is removed; when it moves fast, the cutoff rises (``beta`` * speed) so
lag stays small. The speed itself is estimated from a low-passed derivative
(cutoff ``d_cutoff``).

    alpha(fc, Te) = 1 / (1 + tau / Te),   tau = 1 / (2 * pi * fc)
    dx_hat_i      = alpha(d_cutoff, Te) * (x_i - x_hat_{i-1}) / Te + (1 - alpha) * dx_hat_{i-1}
    fc_i          = min_cutoff + beta * |dx_hat_i|
    x_hat_i       = alpha(fc_i, Te) * x_i + (1 - alpha(fc_i, Te)) * x_hat_{i-1}

Works element-wise on numpy arrays, so one filter can smooth a whole (21, 3)
landmark array.
"""

from __future__ import annotations

import math

import numpy as np

from .landmarks import Hand, Observation


def smoothing_factor(te: float, cutoff) -> np.ndarray:
    """alpha = 1 / (1 + tau/Te) with tau = 1/(2*pi*cutoff); equivalently r/(r+1), r = 2*pi*cutoff*Te."""
    r = 2.0 * math.pi * np.asarray(cutoff, dtype=float) * te
    return r / (r + 1.0)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("min_cutoff and d_cutoff must be > 0, beta >= 0")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    def __call__(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._x is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.copy()
        te = t - self._t
        if te <= 0:  # duplicate or out-of-order timestamp: keep the last estimate
            return self._x.copy()
        a_d = smoothing_factor(te, self.d_cutoff)
        dx = (x - self._x) / te
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        a = smoothing_factor(te, cutoff)
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x.copy()


class LandmarkSmoother:
    """One filter per hand, keyed by MediaPipe's handedness label.

    A hand's filter is reset when that hand disappears, so a hand that comes
    back does not get smeared toward where it was seconds ago.
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float):
        self.params = (min_cutoff, beta, d_cutoff)
        self._filters: dict[str, OneEuroFilter] = {}

    def __call__(self, obs: Observation) -> Observation:
        seen = set()
        out = []
        for k, hand in enumerate(obs.hands):
            key = hand.handedness if hand.handedness not in seen else f"{hand.handedness}#{k}"
            seen.add(key)
            f = self._filters.setdefault(key, OneEuroFilter(*self.params))
            out.append(Hand(f(hand.points, obs.t), hand.handedness, hand.score))
        for key in list(self._filters):
            if key not in seen:
                del self._filters[key]
        return Observation(obs.t, out)
