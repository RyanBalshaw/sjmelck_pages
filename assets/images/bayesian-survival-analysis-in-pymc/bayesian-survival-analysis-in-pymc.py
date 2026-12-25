import marimo

app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ---
    title: "Bayesian survival analysis in PyMC"
    publishdate: 2026-12-25T10:30:29+02:00
    author: Johann Bouwer
    description: What I learned building bayes-survival, a small PyMC library for survival models, and how I checked it against lifelines and a published benchmark.
    draft: false
    toc: true
    math: true
    hasMermaid: false
    OverviewFig: "survival-curves.png"
    tags: ["Bayesian statistics", "Machine learning", "PyMC", "Python", "Survival analysis"]
    categories: ["Machine learning"]
    build:
      list: always
      publishResources: true
      render: always
    ---
    """
    )


@app.cell
def _():
    # sjmelck: hide
    from pathlib import Path

    import matplotlib.pyplot as plt
    import pandas as pd

    IMAGE_DIR = Path(__file__).resolve().parent
    return IMAGE_DIR, pd, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    I spent the last few months getting a better understanding of two things at once: Bayesian workflows and survival analysis. [bayes-survival](https://github.com/JohannBouwer/bayes-survival) is what I have to show for it: a small library built on [PyMC](https://www.pymc.io/) that fits Bayesian survival models.

    This post covers how I checked that the implementation is valid, and three things I had to learn to get there.

    ## Is the implementation valid?

    Since it's a learning project, I wanted to verify that the implementation is valid. I did that in two ways, both on SUPPORT2, a public dataset of 9,105 hospitalised patients. After preparing the data, I trained on 6,181 patients and held out 2,650.

    ### Against lifelines

    The first check compares the library with [lifelines](https://lifelines.readthedocs.io/), a mature package that fits the same models by maximum likelihood. I used three accelerated failure time (AFT) families: Weibull, log-normal and log-logistic. With weak priors and this much data, the posterior means should land very close to the maximum-likelihood estimates.

    They do. Across all three families, every posterior mean is within 0.08 standard errors of the lifelines estimate.

    ![Survival curves for three held-out patients over two years. The Bayesian posterior mean and the lifelines curve overlap for each patient, inside a shaded 80% interval](survival-curves.png "Log-normal AFT curves for three held-out patients. The Bayesian and maximum-likelihood curves lie on top of one another. The shaded band is the 80% HDI.")

    The figure shows the same agreement in the predictions, using the log-normal model. For these three held-out patients, my posterior-mean curves and the lifelines curves never differ by more than about 0.002 in \\(S(t)\\). The shaded band is the 80% highest density interval (HDI), which is what the Bayesian fit adds on top.

    ### Against a published benchmark

    The second check is about the data preparation and the evaluation code. [Kvamme, Borgan and Scheel (2019)](https://jmlr.org/papers/volume20/18-424/18-424.pdf) report a concordance of 0.598 for a classical Cox model on SUPPORT. I fitted a Cox model with lifelines on the same 14 covariates, and scored it with my own implementation of the same concordance definition. The result was 0.6002.

    ## Three things I had to learn

    ### Writing a censored likelihood

    In survival data, some subjects never have the event while you are watching. They are censored: all you know is that they survived at least until time \\(t\\). The likelihood therefore isn't a single density. With \\(\delta_i = 1\\) for subjects who had the event and \\(\delta_i = 0\\) for those still alive,

    $$
    L = \prod_{i=1}^{n} f(t_i)^{\delta_i} \, S(t_i)^{1 - \delta_i}.
    $$

    Subjects who had the event contribute the density \\(f(t)\\), and subjects still alive contribute the survival probability \\(S(t)\\).

    PyMC covers the standard case directly. The mixture cure models don't fit that mould. They assume that only a fraction \\(\pi\\) of the population is susceptible to the event at all, so

    $$
    S(t) = \pi \, S_u(t) + (1 - \pi),
    $$

    where \\(S_u(t)\\) is the survival function of the susceptible group. A censored subject might be cured, or might simply not have had the event yet, and that likelihood had to be written out by hand.

    The figure below shows why this matters. I simulated 1,000 online orders where about 72% of customers never return the item, and stopped watching after 30 days. A standard log-logistic AFT model has to assume that everyone returns their item eventually, so its curve keeps falling. By day 120 it predicts that only 41% of items are still unreturned. The cure model levels off at 72%, which is the true value.

    ![Share of items not yet returned over 120 days. The cure model levels off at 72 percent along with the truth, while the standard model keeps falling to 41 percent](cure-model.png "Both models see only the first 30 days. The cure model levels off with the truth, while the standard AFT model keeps falling. The shaded bands are 80% HDIs.")

    ### Comparing models with az.loo and az.compare

    [ArviZ](https://python.arviz.org/) can rank models by how well they predict each observation when it is left out. For that it needs a pointwise log-likelihood on a common scale, and three of my models each needed a different fix before their scores could be compared at all:

    - **Mixture cure models:** a likelihood written with `pm.Potential` is not an observed variable, so PyMC silently produced no log-likelihood until I went looking. I now record it separately.
    - **Piecewise Cox model:** the likelihood is computed over many rows per subject, one for each time interval. Those rows have to be summed back to one value per subject.
    - **Log-logistic AFT:** the model is fitted to \\(\log T\\) rather than \\(T\\), so its density needs a Jacobian correction: \\(\log f_T(t) = \log f_{\log T}(\log t) - \log t\\). Without it, this model won every comparison by a landslide.

    `az.compare` doesn't check any of this. It will happily rank models whose scores are not comparable.

    ### Evaluating on censored data

    Standard out-of-sample metrics aren't suitable for censored data. You need:

    - **Time-dependent concordance**, which measures whether the model ranks subjects in the right order.
    - **An inverse-probability-weighted Brier score**, which measures the error in the predicted probabilities and corrects for the subjects lost to censoring.
    - **Calibration against Kaplan-Meier**, which shows whether the predicted risks match the observed ones.

    A baseline without covariates scores exactly 0.5 on concordance, which is the reference to read every other concordance against.

    Here is how the three AFT families do on the 2,650 held-out SUPPORT2 patients. The exception is the expected log predictive density (elpd) from `az.loo`, which is estimated on the training data.

    | Model | elpd (higher is better) | Concordance (higher is better) | Brier score at 180 days (lower is better) |
    |---|---|---|---|
    | Log-normal | **-5801** | **0.605** | **0.234** |
    | Log-logistic | -5921 | **0.605** | 0.235 |
    | Weibull | -6046 | 0.599 | 0.238 |
    | Kaplan-Meier (no covariates) | n/a | 0.500 | 0.249 |

    Concordance can't separate the log-normal and log-logistic models, because it only looks at the order of the patients. `az.compare` separates them clearly: the gap is 119 in elpd, with a standard error of about 4. One metric is not enough.

    Concordance also can't tell you whether the probabilities themselves are right. For that, I split the held-out patients into five groups by predicted risk, and compared each group's average prediction with what Kaplan-Meier says happened.

    ![Predicted against observed probability of death within 180 days for five risk groups. All five points lie close to the diagonal](calibration.png "Calibration of the log-normal model at 180 days on held-out patients. Points on the dashed line are perfectly calibrated.")

    The groups are in the right order and close to the diagonal, with the largest miss at about 4 percentage points.

    ## What this doesn't show

    - **Being Bayesian didn't improve the predictions here.** On SUPPORT2, my models and their lifelines equivalents score almost identically. What the Bayesian version adds is a full posterior, so every prediction comes with its uncertainty.
    - **The intervals are not validated.** Matching the maximum-likelihood estimates supports the posterior means. It doesn't show that an 80% interval contains the truth 80% of the time.
    - **The SUPPORT2 checks only cover the AFT models.** The cure model is only tested on simulated data here, and the piecewise Cox model isn't tested at all.

    ## Try it out

    The code is on [GitHub](https://github.com/JohannBouwer/bayes-survival), with a worked notebook for each type of model. The [SUPPORT2 notebook](https://github.com/JohannBouwer/bayes-survival/blob/main/notebooks/SUPPORT2_AFT_Comparison.ipynb) contains both of the checks above.

    As this is a learning project, feedback from anyone who does this for a living is very welcome.
    """
    )


@app.cell
def _(IMAGE_DIR, pd, plt):
    # sjmelck: hide
    # The curves come from compute_curves.py, which needs PyMC and lifelines.
    curves = pd.read_csv(IMAGE_DIR / "curves_LogNormal.csv")
    colours = {
        "Lower risk": "#0F766E",
        "Median risk": "#B45309",
        "Higher risk": "#7C3AED",
    }

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for patient, colour in colours.items():
        d = curves[curves["patient"] == patient]
        ax.fill_between(
            d["days"], d["hdi_lower"], d["hdi_upper"], color=colour, alpha=0.2, lw=0
        )
        ax.plot(d["days"], d["bayes_mean"], color=colour, lw=2.5)
        ax.plot(d["days"], d["lifelines"], color="black", lw=1.3, ls=(0, (4, 4)))
        ax.text(
            738, d["bayes_mean"].iloc[-1], patient, color=colour, va="center", size=12
        )

    ax.plot([], [], color="grey", lw=2.5, label="bayes-survival (posterior mean)")
    ax.plot([], [], color="black", lw=1.3, ls=(0, (4, 4)), label="lifelines (MLE)")
    ax.fill_between([], [], [], color="grey", alpha=0.3, lw=0, label="80% HDI")
    ax.legend(frameon=False, fontsize=11)
    ax.set_xlim(0, 730)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Days since study entry", size=12)
    ax.set_ylabel("Survival probability S(t)", size=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(IMAGE_DIR / "survival-curves.png", dpi=150, bbox_inches="tight")


@app.cell
def _(IMAGE_DIR, pd, plt):
    # sjmelck: hide
    # From compute_cure.py
    cure = pd.read_csv(IMAGE_DIR / "cure.csv")

    fig_cure, ax_cure = plt.subplots(figsize=(8, 4.8))
    ax_cure.axvspan(0, 30, color="grey", alpha=0.1, lw=0)
    ax_cure.text(15, 0.04, "Observed", ha="center", color="dimgrey", size=11)
    for column, name, shade in (
        ("cure", "Cure model", "#0F766E"),
        ("aft", "Standard AFT", "#B45309"),
    ):
        ax_cure.fill_between(
            cure["days"],
            cure[f"{column}_lower"],
            cure[f"{column}_upper"],
            color=shade,
            alpha=0.2,
            lw=0,
        )
        ax_cure.plot(cure["days"], cure[column], color=shade, lw=2.5, label=name)
    ax_cure.plot(
        cure["days"],
        cure["truth"],
        color="black",
        lw=1.3,
        ls=(0, (4, 4)),
        label="Truth",
    )
    ax_cure.legend(frameon=False, fontsize=11, loc="lower right")
    ax_cure.set_xlim(0, 120)
    ax_cure.set_ylim(0, 1)
    ax_cure.set_xlabel("Days since purchase", size=12)
    ax_cure.set_ylabel("Share not yet returned", size=12)
    ax_cure.spines[["top", "right"]].set_visible(False)
    fig_cure.savefig(IMAGE_DIR / "cure-model.png", dpi=150, bbox_inches="tight")


@app.cell
def _(IMAGE_DIR, pd, plt):
    # sjmelck: hide
    # From compute_curves.py
    cal = pd.read_csv(IMAGE_DIR / "calibration_LogNormal.csv")

    fig_cal, ax_cal = plt.subplots(figsize=(8, 5.2))
    ax_cal.plot([0, 1], [0, 1], color="grey", lw=1.3, ls=(0, (4, 4)))
    ax_cal.plot(cal["predicted"], cal["observed_KM"], "o-", color="#0F766E", lw=2, ms=9)
    ax_cal.set_xlim(0.2, 0.7)
    ax_cal.set_ylim(0.2, 0.7)
    ax_cal.set_aspect("equal")
    ax_cal.set_xlabel("Predicted probability of death by day 180", size=12)
    ax_cal.set_ylabel("Observed (Kaplan-Meier)", size=12)
    ax_cal.spines[["top", "right"]].set_visible(False)
    fig_cal.savefig(IMAGE_DIR / "calibration.png", dpi=150, bbox_inches="tight")


@app.cell
def _():
    # sjmelck: hide
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
