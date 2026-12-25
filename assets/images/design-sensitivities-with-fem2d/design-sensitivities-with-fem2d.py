import marimo

app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ---
    title: "Where do design sensitivities come from?"
    publishdate: 2026-12-25T15:45:00+02:00
    author: Johann Bouwer
    description: An introduction to fem2d, a small finite element code from my PhD with hand-derived shape sensitivities, told through an arch that snaps through.
    draft: false
    toc: true
    math: true
    hasMermaid: false
    OverviewFig: "snap-through.png"
    tags: ["Finite element method", "Gradients", "Optimisation", "Python", "Surrogate models"]
    categories: ["Python"]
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
    Push down on the top of an arch and at first it pushes back. Push a bit harder and it suddenly gives way, and snaps through to a completely different shape.

    ![Left: an arch deforming in steps as its crown is pushed down, from its original shape until it has folded inwards. Right: the load against the displacement of the crown, which rises to a peak, falls below zero and rises again](snap-through.png "An arch being pushed down at the crown. The load rises, drops below zero during the snap, and climbs again. The colours match the shapes to the points on the curve. The model has no contact, so the arch can pass through itself.")

    My PhD was about designing structures that do this *on purpose*. Given the curve on the right, which arch produces it?

    To answer that, we need to know how the whole curve changes when we change the shape of the arch. Those derivatives are called design sensitivities, and [fem2d](https://github.com/JohannBouwer/fem2D) is the small finite element code I wrote to work with them. I've recently added notebooks to it that reproduce results from my thesis and papers, so here's a proper introduction.

    ## Why derive them by hand?

    Most open-source finite element projects that give you design sensitivities get them by automatic differentiation or automated adjoints, for example dolfin-adjoint and JAX-FEM. That's the right choice for production. It's the wrong one if what you want is to understand where the sensitivities come from.

    fem2d goes the other way, the derivatives are derived by hand and readable. Let's look at the idea for a linear problem, where the displacements \\(\boldsymbol{U}\\) follow from the stiffness matrix \\(\boldsymbol{K}\\) and the loads \\(\boldsymbol{F}\\):

    $$
    \boldsymbol{K}(x)\boldsymbol{U}(x) = \boldsymbol{F}.
    $$

    If the loads don't depend on the design variable \\(x\\), we can differentiate both sides and rearrange:

    $$
    \boldsymbol{K}\frac{d\boldsymbol{U}}{dx} = -\frac{d\boldsymbol{K}}{dx}\boldsymbol{U}.
    $$

    This is the same system of equations we have just solved, with a different right-hand side. We already have the factorised \\(\boldsymbol{K}\\), so each design variable only costs one more cheap solve. All the hard work is in \\(d\boldsymbol{K}/dx\\), which means working through how every element changes when its nodes move.

    In fem2d, that work is written once, against the interface that all the elements share. Meaning, if you add a new displacement-based element you get its sensitivities without writing any derivative code for it. (More exotic elements, like the assumed-stress one, still need a bit extra.)

    ## Can't we just use finite differences?

    We can, and it's what most optimisers do if we don't give them a gradient. We nudge the design, solve again, and look at the difference. The problem is choosing the size of the nudge:

    ![Relative error of forward and central finite differences against step size, on log axes. Both errors fall as the step shrinks, reach a minimum, and then grow again](finite-differences.png "The error in the derivative of a cantilever's tip deflection with respect to its length. Too large a step is inaccurate, and too small a step drowns in round-off.")

    Too large and we get the wrong slope, too small and round-off takes over. The best step is different for every problem, and we don't know it beforehand. The analytical derivative doesn't have a step to choose.

    It's also cheaper. For the arch in this post, with four design variables, one analytical gradient took about half the time of the finite difference version, and the gap grows with every variable we add.

    In fem2d you ask any of the solvers for it with one argument:

    ```python
    from fem2d.materials import PlaneState
    from fem2d.meshers import Mesh
    from fem2d.solvers import LinearSolver

    beam = Mesh(E=210000.0, v=0.3, thickness=1.0, plane=PlaneState.Strain, ElementType="5B")
    beam.SimpleBeam(el_num=20, Length=9.0, Height=0.5, Load=-25.0)

    LinearSolver(beam, Sensitivity=True).Solve()

    print(beam.dUdx[-1])  # tip deflection w.r.t. length and height
    ```

    ## Following the arch through the snap

    The arch is harder. If we increase the load step by step, the solver fails at the top of the curve, because there is no nearby solution with a higher load. The arc-length method gets around this by stepping along the *curve* instead, and letting the load go up or down as it needs to.

    This means that the load is now also an unknown, so it also needs a sensitivity. fem2d differentiates the arc-length equations as well, and returns how the displacements *and* the load change at every point along the path. I haven't found another open-source code that does this.

    What does that give us? Our arch is described by its radius at four points. Below, I solved one arch, and used only its sensitivities to predict the curve of a different arch, with the fourth radius 3 mm larger:

    ![Load against crown displacement for the original arch, the curve predicted from its sensitivities for a changed arch, and the changed arch solved directly. The prediction follows the solved curve closely](prediction.png "One solve, and we already know roughly what the neighbouring arch will do.")

    The dots land on the solved curve, to within 1% of the load range, without solving the second arch at all. An optimiser can now see which way to move each radius to push the peak down or pull the dip up, instead of having to guess.

    ## Finding the arch from its curve

    Now we can turn the question around. I took the curve of an arch with radii of 85, 85, 85 and 100 mm as the target, forgot the radii, and asked an optimiser to find them. The objective is the mean squared difference between the two curves, so a perfect match scores zero.

    The obvious choice is SLSQP from SciPy, with our analytical gradient. It reported that it had *successfully* converged after 113 solves, with one of the radii still 7 mm off.

    So what went wrong? We can walk in a straight line from where it stopped to the answer, and look at the objective along the way:

    ![The objective along a straight line from where SLSQP stopped to the target. The true objective is jagged, with jumps where the number of arc steps changes, while the surrogate is a smooth curve that follows it](jumps.png "The objective between where SLSQP stopped (left) and the answer (right).")

    It stopped right at the edge of a jump, and there are more of them on the way. At one point the objective is suddenly almost ten times higher than next door.

    These jumps have nothing to do with the arch. When an arc step doesn't converge, the solver cuts it and tries again, so a tiny change in shape can change where along the curve we get our points. The objective is worked out from those points, so it jumps when they move. SLSQP decides when to stop by looking at the objective, so a jump can look like the end of the road.

    The gradient is still correct on either side of a jump, it's only the *value* that can't be trusted. That was the argument in [our 2023 paper](https://doi.org/10.1080/15397734.2021.1950549): use an optimiser that never looks at the value. ADAM, the one everyone knows from training neural networks, is exactly that. It got to within 1.5 mm in 40 solves.

    ## Spending the gradients

    The second way out is to stop asking the solver. In [my first post](/sjmelck_pages/blog/rbf-models/) I introduced radial basis function surrogates, and promised that we would get to gradient-enhanced models. This is why I like them so much.

    I solved 20 arches spread over the design space, and fitted surrogates to the curves themselves with [ge_rbf](https://github.com/JohannBouwer/GE_RBF), my package for gradient-enhanced RBFs. Every solve gives us a point at each arc step, not just one, and every one of those points comes with a gradient in every direction. So 20 solves turn into 387 samples, each with its own slopes.

    The surrogate is the smooth line in the figure above. It has no arc steps, so it has nothing to jump over, and SLSQP has no trouble with it. It isn't perfect, as it doesn't quite reach zero at the target, but its lowest point is close to the right place. Here is how the three compare:

    | | Solves | Objective | Worst radius error |
    |---|---|---|---|
    | Where we started | | 4.6 × 10⁻³ | 9.7 mm |
    | SLSQP on the solver | 113 | 3.6 × 10⁻⁴ | 7.0 mm |
    | ADAM on the solver | 40 | 2.9 × 10⁻⁵ | 1.5 mm |
    | SLSQP on the surrogate | **20** | **2.8 × 10⁻⁵** | **0.5 mm** |

    ![Load against crown displacement for the target and the designs found by each of the three methods. All follow the target, with SLSQP on the solver visibly furthest off](designs.png "The curves of the three designs, against the target.")

    The surrogate matches the curve as well as ADAM does, for half the solves, and lands closer to the real arch. I wouldn't read anything into the small difference in the objective, as it's smaller than the fitting error of the surrogate.

    There is another benefit that I think is underrated. We fitted the *curves*, not the objective. If we want a different target tomorrow, or only care about the peak load, we change the objective and optimise again, without a single new solve.

    ## What it isn't

    Being honest about scope: fem2d is 2D only (with one 1D element), built for small meshes, and written for learning and testing ideas. If you need to solve something big, use CalculiX or FEniCS. The comparison above is also one problem, one starting point and one set of samples, so don't take it as a ranking of optimisers.

    But if you want to see how design sensitivities are actually derived and implemented, that's what this is for. A good place to start is the [sensitivity notebook](https://github.com/JohannBouwer/fem2D/blob/master/notebooks/Example_sensitivity.ipynb), which checks every element and solver against finite differences. The [research folder](https://github.com/JohannBouwer/fem2D/tree/master/research) has everything on the arch.

    If you know of another open-source code that gives you sensitivities along an arc-length path, please let me know.

    Kind regards,

    Johann Bouwer
    """
    )


@app.cell
def _():
    # sjmelck: hide
    # All the data comes from compute_fem2d.py, which needs fem2d.
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    IMAGE_DIR = Path(__file__).resolve().parent
    TEAL, AMBER, VIOLET = "#0F766E", "#B45309", "#7C3AED"
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 12}
    )

    def read(name):
        return pd.read_csv(IMAGE_DIR / f"{name}.csv")

    return AMBER, IMAGE_DIR, TEAL, VIOLET, np, plt, read


@app.cell
def _(IMAGE_DIR, np, plt, read):
    # sjmelck: hide
    from matplotlib.collections import PolyCollection

    path = read("path")
    _shapes = np.load(IMAGE_DIR / "shapes.npz")
    _nodes, _moves = _shapes["nodes"], _shapes["moves"]
    # The eight nodes are listed corners first, then midsides: walk round the edge.
    _ring = _shapes["elements"][:, [0, 4, 1, 5, 2, 6, 3, 7]]
    _load = int(_shapes["load_node"])

    _last = len(path) - 1
    _show = np.unique(np.linspace(0, _last, 7).astype(int))
    _colours = plt.cm.viridis(np.linspace(0, 0.9, len(_show)))

    fig_snap, (_left, _right) = plt.subplots(
        1, 2, figsize=(9, 4.3), gridspec_kw={"width_ratios": [1, 1.1]}
    )
    for _i, _colour in zip(_show, _colours):
        _xy = _nodes + _moves[:, _i].reshape(-1, 2)
        _left.add_collection(
            PolyCollection(_xy[_ring], facecolor=_colour, edgecolor="none", zorder=_i)
        )
        _left.plot(*_xy[_load], "o", color=_colour, ms=5, zorder=_i + 1)
    _top = _nodes[_load]
    _left.annotate(
        "",
        xy=(_top[0], _top[1] + 4),
        xytext=(_top[0], _top[1] + 42),
        arrowprops={"arrowstyle": "-|>", "lw": 2, "color": "black"},
    )
    _left.set_aspect("equal")
    _left.set_xlim(-160, 110)
    _left.set_ylim(-160, 150)
    _left.axis("off")

    _right.axhline(0, color="black", lw=0.8)
    _right.plot(-path["u"], path["lam"], color="grey", lw=2)
    _right.scatter(
        -path["u"].iloc[_show], path["lam"].iloc[_show], c=_colours, s=60, zorder=3
    )
    _right.set_xlabel("How far the crown has moved down (mm)")
    _right.set_ylabel("Load factor")
    fig_snap.tight_layout()
    fig_snap.savefig(IMAGE_DIR / "snap-through.png", dpi=150, bbox_inches="tight")
    return (path,)


@app.cell
def _(AMBER, IMAGE_DIR, TEAL, plt, read):
    # sjmelck: hide
    _d = read("finite_difference")
    fig_fd, _ax = plt.subplots(figsize=(8, 4.4))
    _ax.loglog(_d["step"], _d["forward"], "o-", color=AMBER, lw=2, label="Forward")
    _ax.loglog(_d["step"], _d["central"], "o-", color=TEAL, lw=2, label="Central")
    _ax.legend(frameon=False, fontsize=11)
    _ax.set_xlabel("Step size")
    _ax.set_ylabel("Relative error")
    fig_fd.savefig(IMAGE_DIR / "finite-differences.png", dpi=150, bbox_inches="tight")


@app.cell
def _(AMBER, IMAGE_DIR, TEAL, path, plt, read):
    # sjmelck: hide
    _moved = read("path_moved")
    fig_pred, _ax = plt.subplots(figsize=(8, 4.6))
    _ax.axhline(0, color="black", lw=0.8)
    _ax.plot(-path["u"], path["lam"], color="grey", lw=2, label="The arch we solved")
    _ax.plot(
        -_moved["u"],
        _moved["lam"],
        color=TEAL,
        lw=2.5,
        label="The changed arch, solved",
    )
    _ax.plot(
        -path["u_predicted"],
        path["lam_predicted"],
        "o",
        color=AMBER,
        ms=5,
        label="The changed arch, predicted",
    )
    _ax.legend(frameon=False, fontsize=11, loc=(0.2, 0.2))
    _ax.set_xlabel("How far the crown has moved down (mm)")
    _ax.set_ylabel("Load factor")
    fig_pred.savefig(IMAGE_DIR / "prediction.png", dpi=150, bbox_inches="tight")


@app.cell
def _(AMBER, IMAGE_DIR, TEAL, np, plt, read):
    # sjmelck: hide
    _d = read("line")
    fig_jump, _ax = plt.subplots(figsize=(8, 4.6))
    # Break the line wherever the arc steps change, which shows up as a jump.
    _moved = (_d["steps"].diff().fillna(0) != 0) | (_d["true"].diff() > 1e-5)
    _runs = np.cumsum(_moved)
    for _i, _run in _d.groupby(_runs):
        _ax.plot(
            _run["t"],
            1e4 * _run["true"],
            "o-",
            color=AMBER,
            lw=1.5,
            ms=3.5,
            label="Solver" if _i == 0 else None,
        )
    _ax.plot(_d["t"], 1e4 * _d["surrogate"], color=TEAL, lw=2.5, label="Surrogate")
    _ax.axvline(0, color="black", lw=1, ls=(0, (4, 4)), zorder=0)
    _ax.axvline(1, color="black", lw=1, ls=(0, (4, 4)), zorder=0)
    _ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["SLSQP\nstopped", "", "", "", "Target"])
    _ax.set_ylim(0, None)
    _ax.set_ylabel("Objective (× 10⁻⁴)")
    _ax.legend(frameon=False, fontsize=11)
    fig_jump.savefig(IMAGE_DIR / "jumps.png", dpi=150, bbox_inches="tight")


@app.cell
def _(AMBER, IMAGE_DIR, TEAL, VIOLET, plt, read):
    # sjmelck: hide
    fig_found, _axes = plt.subplots(1, 3, figsize=(10, 3.8), sharex=True, sharey=True)
    _target = read("design_target")
    for _ax, _name, _title, _colour in (
        (_axes[0], "slsqp", "SLSQP, 113 solves", AMBER),
        (_axes[1], "adam", "ADAM, 40 solves", VIOLET),
        (_axes[2], "found", "Surrogate, 20 solves", TEAL),
    ):
        _d = read(f"design_{_name}")
        _ax.plot(-_target["u"], _target["lam"], color="black", lw=1.5, label="Target")
        _ax.plot(-_d["u"], _d["lam"], "o--", color=_colour, ms=4, label="Found")
        _ax.set_title(_title, loc="left", size=12, color=_colour)
        _ax.set_xlabel("Crown displacement (mm)", size=10)
        _ax.legend(frameon=False, fontsize=10)
    _axes[0].set_ylabel("Load factor")
    fig_found.tight_layout()
    fig_found.savefig(IMAGE_DIR / "designs.png", dpi=150, bbox_inches="tight")


@app.cell
def _():
    # sjmelck: hide
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
