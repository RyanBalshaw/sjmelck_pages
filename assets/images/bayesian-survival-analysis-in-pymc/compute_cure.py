"""Compute the simulated cure model example in this post.

Runs in the bayes-survival environment, like compute_curves.py:

    python <this file>
"""

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from bayes_survival import (
    LogLogisticAFTModel,
    LogLogisticCureModel,
)
from lifelines import KaplanMeierFitter

OUT = Path(__file__).resolve().parent
FIT = {"draws": 1000, "tune": 1000, "chains": 2, "progressbar": False}


def cure() -> None:
    """The returns data from notebooks/Cure_Introduction.ipynb."""
    np.random.seed(42)
    n, end = 1000, 30
    x = np.column_stack(
        [
            np.random.normal(4, 0.8, n),
            np.random.binomial(1, 0.4, n),
            np.random.binomial(1, 0.25, n),
        ]
    )
    pi = 1 / (1 + np.exp(-(-0.8 + x @ np.array([-0.3, 1, 2]))))
    returns = np.random.binomial(1, pi)
    lam = np.exp(1.95 + x @ np.array([0.2, -0.5, -0.4]))
    u = np.random.uniform(size=n)
    latent = lam * (u / (1 - u)) ** (1 / 3)
    seen = (returns == 1) & (latent <= end)
    t, event = np.where(seen, latent, float(end)), seen.astype(float)

    days = np.linspace(0.5, 120, 80)
    km = KaplanMeierFitter().fit(t, event)
    out = {
        "days": days,
        "truth": [(1 - pi + pi / (1 + (d / lam) ** 3)).mean() for d in days],
        "kaplan_meier": np.where(days <= end, km.predict(days), np.nan),
    }
    for name, cls in (("cure", LogLogisticCureModel), ("aft", LogLogisticAFTModel)):
        model = cls().fit(x, t, event, random_seed=42, **FIT)
        # Average over customers, one time at a time to keep memory down.
        mean = np.column_stack(
            [
                model._predict_survival_samples(x, np.array([d]))[:, :, 0].mean(1)
                for d in days
            ]
        )
        hdi = np.array([az.hdi(mean[:, j], hdi_prob=0.8) for j in range(len(days))])
        out[name] = mean.mean(0)
        out[f"{name}_lower"], out[f"{name}_upper"] = hdi.T
        div = int(model.idata.sample_stats["diverging"].sum())
        print(name, "divergences", div, "S(120)", mean[:, -1].mean().round(3))
    pd.DataFrame(out).round(5).to_csv(OUT / "cure.csv", index=False)
    print(
        "events", event.mean(), "true S(120)", out["truth"][-1], "cured", 1 - pi.mean()
    )


if __name__ == "__main__":
    cure()
