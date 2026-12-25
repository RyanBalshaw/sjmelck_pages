"""Finite element results behind the figures in this post.

Needs fem2d with its surrogate extra (https://github.com/JohannBouwer/fem2D).

    python compute_fem2d.py <cache-dir> solve    # about 130 solves, in parallel
    python compute_fem2d.py <cache-dir> collect  # fits the surrogate, writes the CSVs

The arch, the objective and the solver settings are those of the notebooks in
fem2d's research folder.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from fem2d.meshers import Mesh, Q8Mesh
from fem2d.solvers import ArcLengthSolver, LinearSolver
from scipy.optimize import minimize
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
LOWER = np.array([80.0, 80.0, 80.0, 90.0])
UPPER = np.array([90.0, 90.0, 90.0, 110.0])
TARGET = np.array([85.0, 85.0, 85.0, 100.0])
START = np.random.default_rng(0).uniform(LOWER, UPPER)
# Where the two solver-based optimisers stopped, from ArcLengthControlledShapeDesign.ipynb
SLSQP = np.array([85.716, 87.227, 80.000, 92.980])
ADAM = np.array([84.473, 85.000, 83.775, 98.538])
LINE = np.linspace(-0.1, 1.1, 97)  # 0 is where SLSQP stopped, 1 is the target


def solve(radii, arc=200.0, total=2600.0, sensitivity=False):
    for iterations in (9, 20):  # retried once on a larger budget, as in the notebooks
        m = Q8Mesh(210000.0, 0.3, 1.0, 0, "Q8")
        m.SemiCircularArch(
            20, 100.0, [float(r) for r in radii], 12**0.5, -1.0, Span=270.0
        )
        try:
            ArcLengthSolver(
                m,
                ArcLength=arc,
                TotalArcLength=total,
                tol=1e-6,
                MaxIter=iterations,
                Sensitivity=sensitivity,
            ).Solve()
            break
        except RuntimeError:
            if iterations == 20:
                raise
    out = {
        "s": m.ArcValues,
        "u": m.AllU[m.LoadNode],
        "lam": np.ravel(m.LoadValues),
        "all_u": m.AllU,
        "nodes": m.Nodes,
        "elements": m.Elements,
        "load_node": m.LoadNode,
    }
    if sensitivity:
        out |= {
            "dlam": m.dLdx,
            "du": np.atleast_3d(m.dUdx_All)[m.LoadNode].T,
            "dlam_ds": np.ravel(m.dLds),
            "du_ds": m.dUds_All[m.LoadNode],
        }
    return out


def jobs():
    fine = {"arc": 50.0, "total": 2600.0}
    todo = {
        "arch": (TARGET, fine | {"sensitivity": True}),
        "arch_moved": (TARGET + [0, 0, 0, 3.0], fine),
        "target": (TARGET, {}),
        "start": (START, {}),
        "slsqp": (SLSQP, {}),
        "adam": (ADAM, {}),
    }
    draw = qmc.LatinHypercube(d=4, seed=1).random(32) * (UPPER - LOWER) + LOWER
    for i, radii in enumerate(draw[:20]):
        todo[f"sample{i:02d}"] = (radii, {"sensitivity": True})
    for i, t in enumerate(LINE):
        todo[f"line{i:02d}"] = (SLSQP + t * (TARGET - SLSQP), {})
    return todo


def run(args):
    cache, name, radii, settings = args
    start = time.time()
    try:
        np.savez(cache / f"{name}.npz", radii=radii, **solve(radii, **settings))
        return f"{name}: {time.time() - start:.0f}s"
    except RuntimeError as error:
        return f"{name}: FAILED {error}"


def save(name, **columns):
    table = np.column_stack(list(columns.values()))
    header = ",".join(columns)
    with open(HERE / name, "w", newline="\n") as file:
        np.savetxt(file, table, "%.8g", ",", header=header, comments="")


def tip(length):
    """Tip deflection of a cantilever, and its analytical derivative."""
    beam = Mesh(210000.0, 0.3, 1.0, 1, "5B")
    beam.SimpleBeam(20, float(length), 0.5, -25.0)
    LinearSolver(beam, Sensitivity=True).Solve()
    return beam.U[-1, 0], beam.dUdx[-1, 0]


def collect(cache):
    def get(name):
        return dict(np.load(cache / f"{name}.npz"))

    # Finite differences against the analytical derivative
    exact = tip(9.0)[1]
    steps = np.logspace(-1, -10, 19)
    diff = np.array([(tip(9 + h)[0] - tip(9 - h)[0]) / (2 * h) for h in steps])
    forward = np.array([(tip(9 + h)[0] - tip(9)[0]) / h for h in steps])
    print("analytical", exact)
    save(
        "finite_difference.csv",
        step=steps,
        central=abs(diff / exact - 1),
        forward=abs(forward / exact - 1),
    )

    # One arch, its deformed shapes, and what the sensitivities say about another
    arch, moved = get("arch"), get("arch_moved")
    change = arch["dlam"][:, 3] * 3, arch["du"][:, 3] * 3
    save(
        "path.csv",
        s=arch["s"],
        u=arch["u"],
        lam=arch["lam"],
        u_predicted=arch["u"] + np.append(0, change[1]),
        lam_predicted=arch["lam"] + np.append(0, change[0]),
    )
    save("path_moved.csv", s=moved["s"], u=moved["u"], lam=moved["lam"])
    inside = arch["s"] <= moved["s"][-1]
    for key, step in (("lam", change[0]), ("u", change[1])):
        solved = np.interp(arch["s"], moved["s"], moved[key])
        predicted = arch[key] + np.append(0, step)
        scale = np.ptp(moved[key])
        print(
            key,
            "worst gap, share of range: predicted",
            abs(predicted - solved)[inside].max() / scale,
            "unchanged",
            abs(arch[key] - solved)[inside].max() / scale,
        )
    ring = arch["elements"][:, 1:].astype(int) - 1
    corners = arch["nodes"][:, 1:3]
    np.savez_compressed(
        HERE / "shapes.npz",
        nodes=corners.astype("float32"),
        elements=ring,
        moves=arch["all_u"].astype("float32"),
        load_node=arch["load_node"] // 2,
    )

    # The objective: mean squared mismatch with the target path
    target = get("target")
    scale = np.ptp(target["lam"]), np.ptp(target["u"])

    def mismatch(path):
        at = target["s"][1:][target["s"][1:] <= path["s"][-1]]
        n = len(at) + 1
        lam = np.interp(at, path["s"], path["lam"])
        u = np.interp(at, path["s"], path["u"])
        return np.mean(((target["lam"][1:n] - lam) / scale[0]) ** 2) + np.mean(
            ((target["u"][1:n] - u) / scale[1]) ** 2
        )

    for name in ("start", "slsqp", "adam"):
        print(name, mismatch(get(name)))

    # The surrogate of SurrogateBasedOptimisation.ipynb, from the same twenty designs
    from fem2d.surrogate import PathSurrogate

    paths = [get(f"sample{i:02d}") for i in range(20)]
    x = np.concatenate([np.repeat(p["radii"][None], len(p["s"]) - 1, 0) for p in paths])
    group = np.concatenate([np.full(len(p["s"]) - 1, i) for i, p in enumerate(paths)])

    def stack(key, skip=1):
        return np.concatenate([p[key][skip:] for p in paths])

    s = stack("s")
    fit_lam = PathSurrogate().Fit(
        x, s, stack("lam"), stack("dlam", 0), stack("dlam_ds", 0), Groups=group
    )
    fit_u = PathSurrogate().Fit(
        x, s, stack("u"), stack("du", 0), stack("du_ds", 0), Groups=group
    )
    keep = target["s"][1:] <= min(p["s"][-1] for p in paths)
    at, lam_t, u_t = (target[k][1:][keep] for k in ("s", "lam", "u"))

    def surrogate(radii):
        radii = np.atleast_2d(radii)
        lam, dlam, _ = fit_lam.Predict(radii, at, Gradient=True)
        u, du, _ = fit_u.Predict(radii, at, Gradient=True)
        e_lam, e_u = (lam_t - lam) / scale[0], (u_t - u) / scale[1]
        slope = -2 * (e_lam @ dlam / scale[0] + e_u @ du / scale[1]) / len(at)
        return np.mean(e_lam**2) + np.mean(e_u**2), slope

    best = minimize(
        surrogate,
        START,
        jac=True,
        method="SLSQP",
        bounds=list(zip(LOWER, UPPER)),
        options={"ftol": 1e-12, "maxiter": 100},
    )
    found = solve(best.x)
    print("sample rows", len(s), "surrogate found", best.x, "claims", best.fun)
    print("true objective there", mismatch(found), "worst", abs(best.x - TARGET).max())

    line = [get(f"line{i:02d}") for i in range(len(LINE))]
    save(
        "line.csv",
        t=LINE,
        true=[mismatch(p) for p in line],
        steps=[len(p["s"]) - 1 for p in line],
        surrogate=[surrogate(SLSQP + t * (TARGET - SLSQP))[0] for t in LINE],
    )
    print("steps along the line", [len(p["s"]) - 1 for p in line])
    for name in ("slsqp", "adam", "target"):
        path = get(name)
        save(f"design_{name}.csv", u=path["u"], lam=path["lam"])
    save("design_found.csv", u=found["u"], lam=found["lam"])


if __name__ == "__main__":
    cache, stage = Path(sys.argv[1]), sys.argv[2]
    cache.mkdir(parents=True, exist_ok=True)
    if stage == "solve":
        only = sys.argv[3:]
        todo = [
            (cache, name, *job)
            for name, job in jobs().items()
            if not (cache / f"{name}.npz").exists() and (not only or name in only)
        ]
        with ProcessPoolExecutor(max_workers=8) as pool:
            for done in as_completed([pool.submit(run, job) for job in todo]):
                print(done.result(), flush=True)
    else:
        collect(cache)
