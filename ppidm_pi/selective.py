"""Selective prediction: abstain on low Pi, and score the result with AURC.

The manuscript's rule has three steps (section 3):

    1. predict y_hat = h(x);
    2. form a label-conditioned denoised estimate x_hat_0 of x under y_hat, by
       diffusing x to t_star and applying the one-step Tweedie denoiser;
    3. abstain if Pi(x_hat_0, y_hat) < eta, otherwise return y_hat.

Two conventions here are not the usual ones and both are load-bearing.

AURC follows eq:aurc: the trapezoidal area over exactly the four prespecified
coverage levels {0.6, 0.7, 0.8, 0.9}, **normalized by the window width 0.3**, so
it lands on the scale of the risks themselves. The manuscript says explicitly
that this is "correspondingly not comparable" to an unnormalized full-range AURC.

Selective risk is the **macro-averaged** error rate of the three-bin classifier
over retained patients, so the bins weigh equally regardless of prevalence and
chance sits at 2/3, not at the marginal error rate.

Proposition "chow" is the reason this module keeps Pi and confidence apart rather
than treating one as a proxy for the other: they are not related by any monotone
transformation, even at fixed ||x||. Scaling x changes confidence and leaves Pi
alone. Fusing them is therefore a modelling choice, made on validation data, not
a redundancy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

COVERAGE_GRID = (0.6, 0.7, 0.8, 0.9)



def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integral of y over x.

    Written out rather than delegated, for two reasons. NumPy renamed ``trapz``
    to ``trapezoid`` in 2.0, so calling either one directly pins the floor; and
    eq:aurc is a four-point rule whose arithmetic a reader should be able to see.
    """
    return float(np.sum((y[:-1] + y[1:]) * 0.5 * np.diff(x)))


def entropy_confidence(logits: np.ndarray) -> np.ndarray:
    """Negative predictive entropy, the confidence baseline the manuscript compares to.

    Higher is more confident, so it sorts the same way Pi does.
    """
    logits = np.asarray(logits, dtype=float)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    return (probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=-1)


def macro_error(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> float:
    """Macro-averaged error rate: per-class error, then a mean over classes.

    Classes absent from the retained set are skipped rather than counted as zero
    error, which would flatter a score that abstains away a whole bin.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    per_class = [float((y_pred[m] != y_true[m]).mean())
                 for k in range(n_classes) if (m := (y_true == k)).any()]
    return float(np.mean(per_class)) if per_class else float("nan")


def threshold_for_coverage(scores: np.ndarray, coverage: float) -> float:
    """eta retaining ``coverage`` of samples, the quantile rule used on validation.

    The manuscript sets eta on the validation split to retain 80% and then applies
    it unchanged, so test coverage need not equal 80%.
    """
    return float(np.quantile(np.asarray(scores, dtype=float), 1.0 - coverage))


def selective_risk(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray,
                   coverage: float, n_classes: int = 3) -> float:
    """Macro-averaged error over the retained fraction at the given coverage."""
    scores = np.asarray(scores, dtype=float)
    keep = scores >= threshold_for_coverage(scores, coverage)
    return macro_error(np.asarray(y_true)[keep], np.asarray(y_pred)[keep], n_classes)


def risk_coverage(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray,
                  grid: Sequence[float] = COVERAGE_GRID,
                  n_classes: int = 3) -> np.ndarray:
    """Selective risk at each level of the prespecified coverage grid."""
    return np.array([selective_risk(y_true, y_pred, scores, z, n_classes) for z in grid])


def aurc(risks: Sequence[float], grid: Sequence[float] = COVERAGE_GRID) -> float:
    """AURC of eq:aurc: trapezoid over the grid, normalized by the window width.

        AURC = (1 / (zeta_max - zeta_min)) int_{zeta_min}^{zeta_max} r(zeta) dzeta

    evaluated by the trapezoidal rule on the four prespecified levels. Dividing by
    the width is what puts AURC on the scale of the risks, which is why the
    manuscript's tables can be checked by recomputing AURC from the four risks
    beside it. Do not compare this to an unnormalized full-range AURC.
    """
    y = np.asarray(risks, dtype=float)
    x = np.asarray(grid, dtype=float)
    width = float(x[-1] - x[0])
    return _trapezoid(y, x) / width


def fuse(pi: np.ndarray, confidence: np.ndarray, weight: float = 0.5) -> np.ndarray:
    """Calibrated linear fusion of Pi with confidence, on a common rank scale.

    Both scores are mapped to their within-split ranks before mixing, so the
    weight is not at the mercy of their very different natural scales. The
    manuscript freezes ``weight`` on validation and applies it unchanged.
    """
    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = v.argsort()
        out = np.empty_like(order, dtype=float)
        out[order] = np.arange(len(v), dtype=float)
        return out / max(len(v) - 1, 1)

    return weight * ranks(pi) + (1.0 - weight) * ranks(confidence)


def abstain(pi: np.ndarray, eta: float) -> np.ndarray:
    """Boolean mask of samples to abstain on, step 3 of the selective rule."""
    return np.asarray(pi, dtype=float) < float(eta)
