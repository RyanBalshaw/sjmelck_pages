"""Compute the SUPPORT2 results in this post.

Fits one AFT family with bayes-survival and with lifelines on the same SUPPORT2
training fold, then writes both sets of survival curves for three held-out
patients. Also prints the parameter agreement, the LOO score and the held-out
metrics, and writes the calibration table.

This needs PyMC, so it runs in the bayes-survival environment rather than this
site's. From a clone of https://github.com/JohannBouwer/bayes-survival, after
running scripts/prepare_support2.py:

    python <this file> <path to clone> LogNormal

Settings match notebooks/SUPPORT2_AFT_Comparison.ipynb in that repository.
"""

import json
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from bayes_survival import (
    LogLogisticAFTModel,
    LogNormalAFTModel,
    WeibullAFTModel,
    calibration_table,
    evaluate,
)
from lifelines import LogLogisticAFTFitter, LogNormalAFTFitter, WeibullAFTFitter

REPO, FAMILY = Path(sys.argv[1]), sys.argv[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "scripts"))
from prepare_support2 import BENCH14, prepare_fold

SEED = 20260819
GRID = np.linspace(1.0, 730.0, 150)
# model, fitter, our shape name, lifelines coefficient block, lifelines shape block
FAMILIES = {
    "Weibull": (WeibullAFTModel, WeibullAFTFitter, "alpha", "lambda_", "rho_"),
    "LogNormal": (LogNormalAFTModel, LogNormalAFTFitter, "sigma", "mu_", "sigma_"),
    "LogLogistic": (
        LogLogisticAFTModel,
        LogLogisticAFTFitter,
        "alpha",
        "alpha_",
        "beta_",
    ),
}


def main() -> None:
    model_cls, fitter_cls, shape, coef_block, shape_block = FAMILIES[FAMILY]
    x_train, x_test, t_train, t_test, e_train, e_test = prepare_fold(BENCH14)
    scale = float(np.median(t_train))

    train = x_train.copy()
    train["t_days"], train["event"] = t_train, e_train
    mle = fitter_cls(penalizer=0.0).fit(train, "t_days", event_col="event")

    # Held-out patients at the 10th, 50th and 90th percentile of predicted
    # 180-day survival, so the choice is a rule and not a hand pick.
    s180 = mle.predict_survival_function(x_test, times=[180.0]).to_numpy()[0]
    order = np.argsort(s180)
    rows = [order[int(q * (len(order) - 1))] for q in (0.1, 0.5, 0.9)]
    patients = x_test.iloc[rows]

    model = model_cls(
        priors={
            shape: (pm.Gamma, {"alpha": 2, "beta": 2}),
            "beta": (pm.Normal, {"mu": 0, "sigma": 2.5}),
        }
    )
    model.fit(
        x_train.to_numpy(float),
        t_train / scale,
        e_train,
        draws=1000,
        tune=1000,
        chains=2,
        target_accept=0.9,
        progressbar=False,
        random_seed=SEED,
    )

    beta = model.idata.posterior["beta"].to_numpy().reshape(-1, len(BENCH14) + 1)
    names = ["Intercept", *BENCH14]
    b_mle = np.array([mle.params_[(coef_block, n)] for n in names])
    b_mle[0] -= np.log(scale)
    z = np.abs(beta.mean(0) - b_mle) / beta.std(0)

    pred = model.predict_survival_function(
        patients.to_numpy(float), GRID / scale, hdi_prob=0.8
    )
    s_mle = mle.predict_survival_function(patients, times=GRID).to_numpy().T

    frames = [
        pd.DataFrame(
            {
                "patient": label,
                "days": GRID,
                "bayes_mean": pred.mean[i],
                "hdi_lower": pred.hdi_lower[i],
                "hdi_upper": pred.hdi_upper[i],
                "lifelines": s_mle[i],
            }
        )
        for i, label in enumerate(("Higher risk", "Median risk", "Lower risk"))
    ]
    pd.concat(frames).round(6).to_csv(OUT / f"curves_{FAMILY}.csv", index=False)

    # Held-out metrics. Patients go through in batches to keep memory down.
    horizons = np.array([30.0, 180.0, 365.0])
    grid = np.union1d(np.linspace(1.0, 730.0, 60), horizons)
    x_all = x_test.to_numpy(float)
    surv = np.vstack(
        [
            model._predict_survival_samples(x_all[i : i + 200], grid / scale).mean(0)
            for i in range(0, len(x_all), 200)
        ]
    )
    metrics = evaluate(
        surv,
        t_test,
        e_test,
        times=grid,
        horizons=horizons,
        train=(t_train, e_train),
        name=FAMILY,
    )
    calibration_table(surv, grid, t_test, e_test, horizon=180.0).round(4).to_csv(
        OUT / f"calibration_{FAMILY}.csv"
    )

    print(
        json.dumps(
            {
                **{
                    k: v if isinstance(v, str) else float(v) for k, v in metrics.items()
                },
                "elpd_loo": float(az.loo(model.idata).elpd_loo),
                "family": FAMILY,
                "n_train": len(x_train),
                "n_test": len(x_test),
                "divergences": int(model.idata.sample_stats["diverging"].sum()),
                "max_abs_z": float(z.max()),
                "max_curve_gap": float(np.abs(pred.mean - s_mle).max()),
                "shape_bayes": float(model.idata.posterior[shape].mean()),
                "shape_mle": float(np.exp(mle.params_[(shape_block, "Intercept")])),
            }
        )
    )


if __name__ == "__main__":
    main()
