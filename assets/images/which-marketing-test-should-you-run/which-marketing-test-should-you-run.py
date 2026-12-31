import marimo

app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ---
    title: "Which marketing test should you run?"
    publishdate: 2026-12-29T13:00:00+02:00
    author: Johann Bouwer
    description: A marketing test costs money, so which one do you run? I compare picking the test that teaches the most with picking the one that earns the most.
    draft: false
    toc: true
    math: true
    hasMermaid: false
    OverviewFig: "gains.png"
    tags: ["Bayesian statistics", "Experimental design", "Marketing mix modelling", "PyMC", "Python"]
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
    A marketing mix model (MMM) estimates what each ad channel does for your sales. Those estimates come with a lot of uncertainty, and a good way to reduce it is a geo test: change the spend on one channel in some regions, and see what happens to sales there.

    But a test costs money, and you can't test everything. So which channel do you test, and do you pause it, cut it or double it?

    A common answer is to test whatever you are most unsure about. In my simulations, that roughly broke even. Asking what the answer is *worth* did a lot better.

    This follows on from [Explore or exploit?]({{< relref "explore-or-exploit.md" >}}), where the model learnt from the weekly budget itself. Here it learns from one proper test.

    ## Two ways to score a test

    A Bayesian MMM doesn't have one answer but thousands of plausible ones. Before running a test, you can use them to imagine the results it might give, and how each result would change what you believe. There are two well-known ways to turn that into a score.

    Both are laid out side by side in the [measurement and calibration guide](https://redam94.github.io/mmm-framework/measurement-calibration.html) of Matthew Reda's `mmm-framework` [1]. The ideas themselves go back to Lindley [2] and to Raiffa and Schlaifer [3].

    **Expected information gain (EIG)** asks *how much will I learn?*

    $$
    \text{EIG} = \text{uncertainty now} - \text{average uncertainty after the test}
    $$

    It counts all learning the same, whether or not it changes what you do.

    **Expected value of information (EVOI)** asks *how much more will I earn?*

    $$
    \text{EVOI} = \text{average profit if you test, then set the budget} - \text{profit if you set the budget now}
    $$

    If no result would change your budget, EVOI is zero, however much you learn. It is also in money, so you can subtract what the test costs:

    $$
    \text{net value} = \text{EVOI} - \text{cost of the test}
    $$

    The guide combines EIG, EVOI, cost and risk into one priority score. I wanted to know what each does by itself, so I let them compete.

    {{< reveal "The same scores as equations" >}}

    Write \\( \theta \\) for one plausible answer of the MMM, \\( d \\) for a test, \\( y \\) for its result and \\( b \\) for a budget. Then

    $$
    \mathrm{EIG}(d) = \mathbb{E}_{\theta,\,y}\left[\log \frac{p(y \mid \theta, d)}{p(y \mid d)}\right]
    $$

    $$
    \mathrm{EVOI}(d) = \mathbb{E}_{y}\left[\max_b \, \mathbb{E}\big[\mathrm{profit}(b) \mid y, d\big]\right] - \max_b \, \mathbb{E}\big[\mathrm{profit}(b)\big]
    $$

    Refitting the MMM for every imagined result would take far too long. Instead, I give each posterior draw a weight for how well it explains the imagined result, and take the best budget under those weights.

    {{< /reveal >}}

    ## An example where they disagree

    Here is one simulated market with four channels, and every test you could run. The percentage is the spend during the test compared with today, so 0% means pausing the channel.

    ![Scores of 16 possible tests in one simulated market. EIG is highest for pausing channel x1, at 0.84, just ahead of pausing x3 at 0.79. EVOI minus cost is highest for pausing x3, at 105 thousand a year, while pausing x1 is at minus 17 thousand](example.png "The same 16 tests, scored in two ways. The coloured bar is the test each score picks.")

    EIG picks pausing x1. That teaches the most, but the pause is expected to cost 40k and the lesson is only worth 23k. EVOI picks pausing x3. It teaches almost as much, is expected to earn a little while it runs, and could change the budget a lot.

    As the market is simulated, we can check how it turned out. Both tests lost money, and EVOI's lost more: after costs, the year ended 73k worse than without a test, against 21k worse for EIG's. A good bet can still lose, so one market tells us very little. Let's look at 200.

    ## The setup

    In each of the 200 simulated markets:

    1. **Fit** an MMM on a year of weekly sales and ad spend.
    2. **Choose a test.** One of four channels, at 0%, 50%, 150% or 200% of today's spend.
    3. **Run it** for four weeks in 20% of the market, and add the result to the MMM.
    4. **Set the best budget** with the updated MMM. The total stays the same.
    5. **Score it** with the true yearly profit, minus what the test cost.

    Three rules choose a test:

    - **EVOI:** the highest EVOI minus expected cost.
    - **EIG:** the highest EIG.
    - **Rule of thumb:** pause the channel whose effect on sales is most uncertain.

    I compare them with **no test**, where the MMM gets the same four extra weeks but with normal spend. The weekly ad budget is 100k, so about 5.2 million a year.

    ## Does the test pay off?

    ![Average extra yearly profit over no test for the three rules, with 90 percent intervals. Before the cost of the test, EVOI adds 41 thousand, EIG 24 thousand and the rule of thumb 27 thousand. After the cost, EVOI adds 46 thousand, EIG 0 and the rule of thumb 5 thousand](gains.png "Extra yearly profit over no test, in thousands, averaged over 200 markets. The lines are 90% intervals.")

    | Rule | Gain before cost | Test cost | Gain after cost |
    |---|---|---|---|
    | EVOI | 41k (28k to 54k) | -5k | 46k (33k to 59k) |
    | EIG | 24k (12k to 38k) | 24k | 0k (-14k to 16k) |
    | Rule of thumb | 27k (16k to 39k) | 22k | 5k (-7k to 18k) |

    All three tests improve the budget. But EIG and the rule of thumb pay about as much for the lesson as it is worth. EVOI's tests even earn a little while they run, as it often pauses a channel that was getting too much.

    EVOI beats EIG by 46k (34k to 58k). Only about a third of that comes from learning more useful things, and the rest comes from cheaper tests. That is partly by design, because EVOI is the only one that looks at the cost. If you want to compare just the learning, look at the gains before cost.

    To put 46k in perspective: simply following the MMM, without any test, already earned about 930k more than keeping today's budget. A perfect budget would add another 142k. So the test is the last bit, not the first.

    ## What do they test?

    | Rule | Pause | Cut to 50% | Double | Tests the biggest channel |
    |---|---|---|---|---|
    | EVOI | 75% | 4% | 22% | 18% |
    | EIG | 100% | 0% | 0% | 66% |
    | Rule of thumb | 100% | 0% | 0% | 55% |

    Nobody ever picked 150%. EIG paused a channel in every single market. That makes sense: here a pause moves sales the most, so it's where the plausible answers disagree the most. And it usually paused the channel that the MMM thinks brings in the most sales, which is also the most expensive one to switch off.

    EVOI mostly left the biggest channel alone. You may be very unsure *how* good your best channel is, and still be sure that it deserves its budget. Then there is little to gain from testing it.

    ## It's still a bet

    ![Extra yearly profit after cost in each of the 200 markets, sorted from worst to best, for the three rules. EVOI ends below zero in 26 percent of the markets, EIG in 68 percent and the rule of thumb in 65 percent. All three have a few markets with gains of several hundred thousand](markets.png "Each bar is one market, sorted from worst to best. Grey means worse off than without a test.")

    EVOI's test left you worse off in about one in four markets. For the other two it was about two in three. The averages lean on a few big wins: in the typical (median) market, EVOI adds 18k, while EIG loses 21k and the rule of thumb 16k.

    EVOI is also a poor forecast. The correlation between the predicted value of a test and what it really brought in is only 0.21. I would use it to choose between tests, and not to promise anyone a number.

    ## What I take from this

    **Ask what you would do differently.** Before running a test, write down which budget you would pick for each possible result. If it's the same budget every time, you don't need the test.

    **Count the cost of the test itself.** Pausing your best channel teaches you a lot, and you pay for it in lost sales. This mattered more here than the quality of the lesson.

    **Uncertain isn't the same as important.** The channel you know the least about is a tempting one to test, but often not the one that changes your budget.

    ## What to keep in mind

    - **The model is right here.** Every market is drawn from the MMM's own assumptions, which helps EVOI. In an earlier benchmark the MMM was wrong in half of the 200 markets. EVOI still did best on average there, but when something hidden drove both ad spend and sales, it had no clear edge.
    - **EIG doesn't get to see the cost.** I didn't test EIG per unit of cost, or the combined score from the guide. Either could do better than EIG alone.
    - **Every test is equally precise.** They have the same length, size and noise. A more precise test could change the ranking.
    - **Only one test, for one year.** I don't look at a series of tests, or at results that go out of date.

    {{< reveal "The exact settings" >}}

    - **Markets:** 200, each with four channels, geometric carryover, saturation and noise. Ads drive 78% of sales on average, which is a lot.
    - **Model:** an MMM in [PyMC-Marketing](https://www.pymc-marketing.io/) with the same formula and priors as the markets (4 chains, 500 draws each). After a test it is really refitted, with the result in the likelihood.
    - **Test precision:** a minimum detectable effect of 10% of sales in the test regions. At 80% power, that is a standard error of 3.6%. Within a market, every rule gets the same luck.
    - **Budgets:** the total is fixed, and each channel can move by up to 60%.
    - **Profit:** sales minus ad spend. An average week of sales brings in about 200k before ad spend.
    - **Test cost:** extra ad spend minus the extra sales it brings in, including the 12 weeks after the test. A negative cost means the test earned money.
    - **Intervals:** 90% bootstrap intervals of the mean over markets.
    - **Fit quality:** in 49 markets at least one fit was a bit shaky (r-hat of 1.02 or more, or at least 10 divergences). Without them EVOI adds 40k after costs, EIG loses 10k and the rule of thumb loses 2k, so the conclusion is the same.
    - **Code:** the notebook, results and experiment are in [mmm-botorch](https://github.com/JohannBouwer/mmm-botorch).

    {{< /reveal >}}

    If you choose your tests in another way, I would love to hear how.

    Kind regards,

    Johann Bouwer

    ## References

    1. M. Reda, *MMM Framework: Measurement & Calibration*. [Documentation](https://redam94.github.io/mmm-framework/measurement-calibration.html) and [package](https://pypi.org/project/mmm-framework/), accessed 29 December 2026.
    2. D. V. Lindley, "On a measure of the information provided by an experiment", *The Annals of Mathematical Statistics*, 27(4), 986-1005, 1956.
    3. H. Raiffa and R. Schlaifer, *Applied Statistical Decision Theory*, Harvard University, 1961.
    """
    )


@app.cell
def _():
    # sjmelck: hide
    # The data comes from summarise_results.py.
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    IMAGE_DIR = Path(__file__).resolve().parent
    plt.style.use(IMAGE_DIR / "paper.mplstyle")
    INK, STONE, RULE = "#1F1B16", "#8A8174", "#CBBFAD"
    TITLE = {"fontfamily": "serif", "fontsize": 14}
    STYLE = {
        "evoi": ("EVOI", "#A3312A"),
        "eig": ("EIG", "#1F5A73"),
        "simple": ("Rule of thumb", "#B07A1E"),
    }
    picks = pd.read_csv(IMAGE_DIR / "picks.csv")
    return IMAGE_DIR, INK, RULE, STONE, STYLE, TITLE, np, pd, picks, plt


@app.cell
def _(IMAGE_DIR, RULE, STONE, STYLE, TITLE, pd, plt):
    # sjmelck: hide
    _market = pd.read_csv(IMAGE_DIR / "example.csv")
    _names = [f"{_r.channel} at {_r.level:.0%}" for _r in _market.itertuples()]
    fig_example, _axes = plt.subplots(1, 2, figsize=(8, 5), sharey=True)
    for _ax, _column, _rule, _title in (
        (_axes[0], "eig", "eig", "EIG"),
        (_axes[1], "net", "evoi", "EVOI minus cost"),
    ):
        _colours = [RULE] * len(_market)
        _colours[_market[_column].idxmax()] = STYLE[_rule][1]
        _ax.barh(_names, _market[_column], color=_colours, height=0.7)
        _ax.axvline(0, color=STONE, lw=1, zorder=1)
        _ax.set_title(_title, **TITLE)
        _ax.grid(True, axis="x")
        _ax.grid(False, axis="y")
    _axes[0].set_xlabel("How much you learn (nats)")
    _axes[1].set_xlabel("What you expect to earn (thousand)")
    _axes[0].invert_yaxis()
    fig_example.tight_layout()
    fig_example.savefig(IMAGE_DIR / "example.png", dpi=200)


@app.cell
def _(IMAGE_DIR, INK, STONE, STYLE, TITLE, np, picks, plt):
    # sjmelck: hide
    def interval(values, n=10_000):
        """90% bootstrap interval of the mean over markets."""
        values = np.asarray(values)
        rng = np.random.default_rng(0)
        means = values[rng.integers(len(values), size=(n, len(values)))].mean(1)
        return np.quantile(means, [0.05, 0.95])

    fig_gains, _axes = plt.subplots(1, 2, figsize=(8, 3), sharex=True, sharey=True)
    for _ax, _column, _title in (
        (_axes[0], "gain", "Before test cost"),
        (_axes[1], "net_gain", "After test cost"),
    ):
        for _y, (_rule, (_name, _colour)) in enumerate(STYLE.items()):
            _values = picks.loc[picks["arm"] == _rule, _column]
            _mean = _values.mean()
            _ax.plot(interval(_values), [_y, _y], color=_colour, lw=3)
            _ax.plot(_mean, _y, "o", color=_colour, ms=10)
            _ax.annotate(
                f"{_mean:.0f}k",
                (_mean, _y),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                size=11,
                color=INK,
                bbox={"facecolor": "#F7F3EC", "edgecolor": "none", "pad": 1},
            )
        _ax.axvline(0, color=STONE, lw=1, zorder=1)
        _ax.grid(True, axis="x")
        _ax.grid(False, axis="y")
        _ax.set_title(_title, **TITLE)
        _ax.set_xlabel("Extra yearly profit (thousands)")
    _axes[0].set_yticks(range(len(STYLE)), [_name for _name, _ in STYLE.values()])
    _axes[0].set_ylim(len(STYLE) - 0.6, -0.6)
    fig_gains.tight_layout()
    fig_gains.savefig(IMAGE_DIR / "gains.png", dpi=200)


@app.cell
def _(IMAGE_DIR, INK, RULE, STONE, STYLE, TITLE, np, picks, plt):
    # sjmelck: hide
    fig_markets, _axes = plt.subplots(1, 3, figsize=(8, 3.6), sharex=True, sharey=True)
    for _ax, (_rule, (_name, _colour)) in zip(_axes, STYLE.items()):
        _values = np.sort(picks.loc[picks["arm"] == _rule, "net_gain"])
        _colours = np.where(_values < 0, STONE, _colour)
        _ax.bar(range(len(_values)), _values, color=_colours, width=1)
        _ax.axhline(0, color=RULE, lw=1)
        _ax.set_title(_name, **TITLE)
        _ax.text(
            0.04,
            0.9,
            f"{(_values < 0).mean():.0%} worse off",
            transform=_ax.transAxes,
            color=INK,
            size=11,
        )
        _ax.set_xticks([])
        _ax.spines["bottom"].set_visible(False)
        _ax.set_xlabel("Markets, worst to best")
    _axes[0].set_ylabel("Extra yearly profit\n(thousands)")
    fig_markets.tight_layout()
    fig_markets.savefig(IMAGE_DIR / "markets.png", dpi=200)


@app.cell
def _():
    # sjmelck: hide
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
