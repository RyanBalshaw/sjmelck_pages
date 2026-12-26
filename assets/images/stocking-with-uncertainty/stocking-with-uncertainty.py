import marimo

app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ---
    title: "Stocking with uncertainty"
    publishdate: 2026-12-25T13:07:04+02:00
    author: Johann Bouwer
    description: Two products, one forecast and two very different answers. How to use model uncertainty to make a decision, with a simulated bakery in Python.
    draft: false
    toc: true
    math: true
    hasMermaid: false
    OverviewFig: "same-forecast.png"
    tags: ["Bayesian statistics", "Forecasting", "Inventory optimization", "Python"]
    categories: ["Machine learning"]
    build:
      list: always
      publishResources: true
      render: always
    ---
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    Model uncertainty is your friend.

    Recently, while trying to learn more about modern Bayesian time-series modelling, I stumbled across inventory optimization, and it's the example that really solidified this concept for me.

    Let's say we run a small bakery that sells croissants and fruit tarts. Our model says we will sell 90 of each tomorrow. How many of each do we bake?

    My (naive) instinct was 90 of each. It turns out we should bake 120 croissants and only 68 tarts, from exactly the same forecast!

    This post is about how we *use* a model, not how we build one. So the bakery and its numbers are simulated, and we will assume that the forecast is as good as it can be: it knows the true distribution of demand, just not what will happen tomorrow.

    ## Being wrong has a price

    The forecast will be wrong, so the first question is what that costs us. Here are our two products:

    | | Sells for | Costs to make | Worth the next day |
    |---|---|---|---|
    | Croissant | €1.20 | €0.36 | €0.18 |
    | Fruit tart | €4.50 | €3.15 | nothing |

    If we bake one croissant too few, we lose the full margin of €0.84. If we bake one too many, we lose only €0.18, because some of the leftovers sell at a discount tomorrow. Running out is the expensive mistake.

    The tarts are the other way around. One too few loses €1.35, but one too many goes in the bin and takes €3.15 worth of fruit and cream with it.

    ![Money lost against the number baked too few or too many. For croissants the loss is steep when baking too few and shallow when baking too many. For fruit tarts it is the other way around](cost-of-a-mistake.png "The same mistake costs very different amounts, depending on the product and the direction.")

    ## So how many do we bake?

    We keep adding to the bake for as long as the next one is likely enough to sell. Work through it and the best quantity \\(q^*\\) sits at a specific percentile of the demand distribution:

    $$
    P(\text{demand} \le q^*) = \frac{\text{price} - \text{cost}}{\text{price} - \text{leftover value}}.
    $$

    That's the textbook "newsvendor" result, and it's obvious in hindsight. For the croissants it gives the 82nd percentile, and for the tarts the 30th.

    The catch is that it only works if we have a distribution. A point forecast of 90 can't tell us where its 82nd percentile is. A Bayesian model can, as it hands us thousands of samples of what tomorrow might look like. With those samples, the whole calculation is a few lines of Python:
    """
    )


@app.cell
def _():
    from dataclasses import dataclass

    import numpy as np

    rng = np.random.default_rng(42)

    @dataclass
    class Product:
        price: float
        cost: float
        leftover: float

        @property
        def best_percentile(self):
            return (self.price - self.cost) / (self.price - self.leftover)

    def simulate_demand(mean, size, spread=0.4):
        """Skewed demand, with a standard deviation of 40% of the mean."""
        sigma = np.sqrt(np.log(1 + spread**2))
        return np.round(rng.lognormal(np.log(mean) - sigma**2 / 2, sigma, size))

    croissant = Product(price=1.20, cost=0.36, leftover=0.18)
    tart = Product(price=4.50, cost=3.15, leftover=0.00)

    # Stand-in for the posterior predictive samples of a fitted model
    tomorrow = simulate_demand(mean=90, size=20_000)

    print(np.quantile(tomorrow, croissant.best_percentile))  # 120.0
    print(np.quantile(tomorrow, tart.best_percentile))  # 68.0
    return croissant, np, simulate_demand, tart, tomorrow


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    We can check this by working out the average profit for every possible bake:

    ![Top: one skewed forecast of demand with a mean of 90. Below: expected profit for croissants peaks at 120, to the right of the mean, and for fruit tarts at 68, to the left of the mean](same-forecast.png "One forecast, two answers. The mean (dashed) misses both peaks, one on each side.")

    Baking 90 tarts instead of 68 costs us almost a fifth of the profit we could have expected.

    This is also why "just bake a bit extra to be safe" isn't good advice. It's right for the croissants and exactly wrong for the tarts.

    ## A week at the bakery

    Demand isn't the same every day, so let's give the bakery quiet weekdays and a busy weekend. Each day gets its own forecast, and we bake a different percentile of it for each product:

    ![One week of forecasts, busier at the weekend, with an 80 percent interval. The croissant bake sits above the mean forecast every day and the tart bake sits below it](week.png "One forecast for each day, but two bake plans. The gap grows on the busy days, when the uncertainty is largest.")

    Notice that the gap isn't a fixed number of pastries. On the busy days there is more uncertainty, so the plan moves further away from the mean. We don't have to tune anything for that to happen, the distribution does it for us.

    ## Is it worth it?

    I simulated a year of trading a thousand times. Both policies see the same forecasts and the same customers. The only difference is that one bakes the mean, and the other uses the whole distribution. On average, a year looks like this:

    | | Bake the mean | Use the distribution | Gain |
    |---|---|---|---|
    | Croissants | €22,421 | €23,622 | +5.4% |
    | Fruit tarts | €21,711 | €26,752 | **+23.2%** |
    | Together | €44,132 | €50,374 | **+14.1%** |

    That's over €6,000 a year from the same model! We didn't improve the forecast, we just stopped throwing most of it away.

    ![Extra profit over a year from using the distribution instead of the mean. It climbs to about 1,200 euros for croissants and 5,000 euros for tarts, with shaded bands that stay above zero by the end of the year](year.png "Extra profit compared to baking the mean, over a thousand simulated years. The lines are the averages, and the shaded bands cover 90% of the years.")

    The bands matter too. There are days, and even weeks, where baking the mean would have been the better call. A good decision can still have a bad day, but over the year it won every time.

    The bakery also looks different. We go from throwing away about 5,000 tarts a year to about 1,500. The price is that the tarts sell out on 69% of days, up from 42%. For the croissants we sell out less often, 17% of days instead of 42%, but have more left over.

    And the "15% extra to be safe" rule? It makes about 4% more on the croissants, and 35% *less* on the tarts.

    ## When does it matter?

    I picked these two products because they show the effect well, so it's fair to ask how general this is. Only two things matter: how uncertain the demand is, and which percentile the costs point to.

    ![Profit gained by using the distribution, against the best percentile, for three levels of uncertainty. The gain is near zero between about the 50th and 70th percentiles, and grows quickly towards either side, most of all at the low end](when-it-matters.png "The gain for any product, not just ours. The uncertainty is the standard deviation of demand as a share of its mean.")

    In the middle, where running out and throwing away cost about the same, the mean is nearly perfect and you can save yourself the trouble. The further the costs are out of balance, the more the uncertainty is worth. And the more uncertain the demand, the more you gain by taking it into account.

    Meaning, the less sure your model is, the more important it is that it tells you so.

    ## Where to go from here

    A single percentile is enough when each product stands on its own. It stops working when the products share an oven or a budget, when some of the bake fails (burnt trays, collapsed proofs, etc.), or when you would rather avoid a really bad day than chase the best average. The idea stays the same though: take the samples, work out the profit for each one, and pick the decision that does best across all of them. I built [OptiStock](https://github.com/JohannBouwer/OptiStock) on top of PyMC to learn how to do exactly that.

    One warning, as I gave our bakery a perfect forecast. In practice the percentile is only as good as the distribution it comes from, so check that your model's uncertainty is calibrated before you trust it with the baking.

    I'm sure there's plenty I'm still missing here, like the customer who finds an empty shelf and never comes back. If this is your field, I'd genuinely welcome the critique, and any papers or resources you'd point me to.

    Kind regards,

    Johann Bouwer
    """
    )


@app.cell
def _():
    # sjmelck: hide
    from pathlib import Path

    import matplotlib.pyplot as plt

    IMAGE_DIR = Path(__file__).resolve().parent
    TEAL, AMBER = "#0F766E", "#B45309"
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 12}
    )
    return AMBER, IMAGE_DIR, TEAL, plt


@app.cell
def _(np):
    # sjmelck: hide
    def profit(bake, demand, product):
        sold = np.minimum(bake, demand)
        income = product.price * sold + product.leftover * (bake - sold)
        return income - product.cost * bake

    return (profit,)


@app.cell
def _(AMBER, IMAGE_DIR, TEAL, croissant, np, plt, tart):
    # sjmelck: hide
    fig_cost, _axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    _off = np.linspace(-20, 20, 201)
    for _ax, _name, _p, _colour in (
        (_axes[0], "Croissants", croissant, TEAL),
        (_axes[1], "Fruit tarts", tart, AMBER),
    ):
        _loss = np.where(
            _off < 0, -_off * (_p.price - _p.cost), _off * (_p.cost - _p.leftover)
        )
        # As a share of the price, so that the two panels can be compared.
        _ax.plot(_off, _loss / _p.price, color=_colour, lw=3)
        _ax.fill_between(_off, _loss / _p.price, color=_colour, alpha=0.15, lw=0)
        _ax.axvline(0, color="black", lw=1)
        _ax.set_title(_name, loc="left", size=13, color=_colour)
        _ax.set_xticks([-20, 0, 20], ["Too few", "Just right", "Too many"])
        _ax.set_ylim(0, 16)
        _ax.set_yticks([])
    _axes[0].set_ylabel("Money lost, relative to price")
    fig_cost.tight_layout()
    fig_cost.savefig(IMAGE_DIR / "cost-of-a-mistake.png", dpi=150, bbox_inches="tight")


@app.cell
def _(AMBER, IMAGE_DIR, TEAL, croissant, np, plt, profit, tart, tomorrow):
    # sjmelck: hide
    fig_same, _axes = plt.subplots(3, 1, figsize=(8, 7.6), sharex=True)
    _axes[0].hist(tomorrow, bins=np.arange(0, 251, 5), color="grey", alpha=0.4)
    _axes[0].set_yticks([])
    _axes[0].set_title("The forecast for both products", loc="left", size=13)
    _axes[0].text(93, _axes[0].get_ylim()[1] * 0.93, "Mean: 90", size=11)

    _bakes = np.arange(0, 251)
    for _ax, _name, _p, _colour in (
        (_axes[1], "Croissants: expected profit (€)", croissant, TEAL),
        (_axes[2], "Fruit tarts: expected profit (€)", tart, AMBER),
    ):
        _curve = np.array([profit(q, tomorrow, _p).mean() for q in _bakes])
        _best = int(np.quantile(tomorrow, _p.best_percentile))
        _ax.plot(_bakes, _curve, color=_colour, lw=2.5)
        _ax.plot(_best, _curve[_best], "o", color=_colour, ms=10)
        _ax.annotate(
            f"Bake {_best}",
            (_best, _curve[_best]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=_colour,
            size=12,
        )
        _ax.plot(90, _curve[90], "o", mfc="white", mec="black", ms=8)
        _ax.set_ylim(0, _curve.max() * 1.35)
        _ax.set_title(_name, loc="left", size=13)
    for _ax in _axes:
        _ax.axvline(90, color="black", lw=1.2, ls=(0, (4, 4)), zorder=0)
        _ax.set_xlim(0, 250)
    _axes[2].set_xlabel("Number of pastries")
    fig_same.tight_layout()
    fig_same.savefig(IMAGE_DIR / "same-forecast.png", dpi=150, bbox_inches="tight")


@app.cell
def _(croissant, np, simulate_demand, tart):
    # sjmelck: hide
    week = np.array([70, 65, 70, 75, 95, 130, 125])
    days = np.tile(week, 52)
    forecasts = np.array([simulate_demand(m, 4000) for m in days])
    bake_mean = np.round(forecasts.mean(axis=1))
    bakes = {
        "croissant": np.quantile(forecasts, croissant.best_percentile, axis=1),
        "tart": np.quantile(forecasts, tart.best_percentile, axis=1),
    }
    return bake_mean, bakes, days, forecasts


@app.cell
def _(AMBER, IMAGE_DIR, TEAL, bake_mean, bakes, forecasts, np, plt):
    # sjmelck: hide
    fig_week, _ax = plt.subplots(figsize=(8, 4.6))
    _x = np.arange(7)
    _low, _high = np.quantile(forecasts[:7], [0.1, 0.9], axis=1)
    _ax.fill_between(_x, _low, _high, color="grey", alpha=0.2, lw=0)
    _ax.plot(_x, bake_mean[:7], color="black", lw=1.5, ls=(0, (4, 4)))
    _ax.plot(_x, bakes["croissant"][:7], "o-", color=TEAL, lw=2.5, ms=7)
    _ax.plot(_x, bakes["tart"][:7], "o-", color=AMBER, lw=2.5, ms=7)
    for _y, _label, _colour in (
        (_high[-1], "80% interval", "dimgrey"),
        (bakes["croissant"][6], "Bake croissants", TEAL),
        (bake_mean[6], "Mean forecast", "black"),
        (bakes["tart"][6], "Bake tarts", AMBER),
    ):
        _ax.text(6.15, _y, _label, color=_colour, va="center", size=11)
    _ax.set_xticks(_x, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    _ax.set_xlim(-0.2, 6.1)
    _ax.set_ylim(0, None)
    _ax.set_ylabel("Number of pastries")
    fig_week.savefig(IMAGE_DIR / "week.png", dpi=150, bbox_inches="tight")


@app.cell
def _(
    AMBER,
    IMAGE_DIR,
    TEAL,
    bake_mean,
    bakes,
    croissant,
    days,
    np,
    plt,
    profit,
    simulate_demand,
    tart,
):
    # sjmelck: hide
    YEARS = 1000
    fig_year, _ax = plt.subplots(figsize=(8, 4.6))
    for _name, _label, _p, _colour in (
        ("croissant", "Croissants", croissant, TEAL),
        ("tart", "Fruit tarts", tart, AMBER),
    ):
        _demand = np.array([simulate_demand(m, YEARS) for m in days])
        _q_mean, _q_best = bake_mean[:, None], bakes[_name][:, None]
        _mean = profit(_q_mean, _demand, _p)
        _best = profit(_q_best, _demand, _p)
        _extra = np.cumsum(_best - _mean, axis=0)
        _low, _high = np.quantile(_extra, [0.05, 0.95], axis=1)
        _x = np.arange(1, len(days) + 1)
        _ax.fill_between(_x, _low, _high, color=_colour, alpha=0.2, lw=0)
        _ax.plot(_x, _extra.mean(axis=1), color=_colour, lw=2.5)
        _ax.text(368, _extra[-1].mean(), _label, color=_colour, va="center", size=12)

        # The numbers quoted in the post
        _safe = profit(np.round(1.15 * _q_mean), _demand, _p).sum()
        print(
            f"{_label}: mean {_mean.sum() / YEARS:.0f}, best {_best.sum() / YEARS:.0f}, "
            f"gain {_best.sum() / _mean.sum() - 1:+.1%}, "
            f"15% extra {_safe / _mean.sum() - 1:+.1%}, "
            f"years won {(_extra[-1] > 0).mean():.1%}"
        )
        for _policy, _q in (("mean", _q_mean), ("best", _q_best)):
            _left = np.maximum(_q - _demand, 0).sum() / YEARS
            print(
                f"  {_policy}: left {_left:.0f}, sold out {(_demand > _q).mean():.1%}"
            )
    _ax.axhline(0, color="black", lw=1)
    _ax.set_xlim(0, 364)
    _ax.set_xlabel("Day of the year")
    _ax.set_ylabel("Extra profit so far (€)")
    _ax.yaxis.set_major_formatter("{x:,.0f}")
    fig_year.savefig(IMAGE_DIR / "year.png", dpi=150, bbox_inches="tight")


@app.cell
def _(AMBER, IMAGE_DIR, TEAL, croissant, np, plt, tart):
    # sjmelck: hide
    # Relative to perfect foresight, profit depends only on the percentile f and the
    # spread: 1 - E[short] - (1 - f) / f * E[over], with demand scaled to a mean of 1.
    _z = np.random.default_rng(1).normal(size=200_000)

    def _gain(f, spread):
        sigma = np.sqrt(np.log(1 + spread**2))
        demand = np.exp(sigma * _z - sigma**2 / 2)

        def share(q):
            short = np.maximum(demand - q, 0).mean()
            over = np.maximum(q - demand, 0).mean()
            return 1 - short - (1 - f) / f * over

        return 100 * (share(np.quantile(demand, f)) / share(1.0) - 1)

    fig_when, _ax = plt.subplots(figsize=(8, 4.6))
    _f = np.linspace(0.25, 0.95, 71)
    for _spread, _shade in ((0.2, "#C4B5FD"), (0.4, "#8B5CF6"), (0.6, "#4C1D95")):
        _curve = np.array([_gain(f, _spread) for f in _f])
        _ax.plot(100 * _f, _curve, color=_shade, lw=2.5, label=f"±{_spread:.0%}")
    for _p, _name, _colour, _shift in (
        (croissant, "Croissants", TEAL, (-6, 14)),
        (tart, "Tarts", AMBER, (9, 1)),
    ):
        _point = (100 * _p.best_percentile, _gain(_p.best_percentile, 0.4))
        _ax.plot(*_point, "o", color=_colour, ms=10, zorder=3)
        _ax.annotate(
            _name,
            _point,
            xytext=_shift,
            textcoords="offset points",
            color=_colour,
            size=12,
            ha="left" if _name == "Tarts" else "right",
        )
    _ax.legend(title="Uncertainty", frameon=False, fontsize=11, loc="upper right")
    _ax.set_xlim(25, 95)
    _ax.set_ylim(0, 60)
    _ax.set_xlabel("Best percentile to bake")
    _ax.set_ylabel("Extra profit (%)")
    fig_when.savefig(IMAGE_DIR / "when-it-matters.png", dpi=150, bbox_inches="tight")
    print(
        [(round(100 * f), round(_gain(f, 0.4), 1)) for f in np.arange(0.4, 0.75, 0.05)]
    )
    print(
        [(round(100 * f), round(_gain(f, 0.6), 1)) for f in np.arange(0.4, 0.75, 0.05)]
    )


@app.cell
def _():
    # sjmelck: hide
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
