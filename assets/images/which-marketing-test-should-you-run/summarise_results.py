"""Summarise the experiment behind this post into the two small files it plots.

    python summarise_results.py <mmm-botorch>/notebooks/data/test_selection

The experiment is in https://github.com/JohannBouwer/mmm-botorch. All money is in thousands.
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RULES = ["evoi", "eig", "simple"]
BUDGET = 100  # weekly ad budget, thousand


def main(data):
    arms = pd.read_csv(data / "arms.csv")
    scores = pd.read_csv(data / "scores.csv")
    scores[["evoi", "cost", "net"]] *= BUDGET
    arms[["profit", "cost"]] *= BUDGET

    no_test = arms[arms["arm"] == "no test"].set_index("seed")["profit"]
    picks = arms[arms["arm"].isin(RULES)].copy()
    picks["gain"] = picks["profit"] - picks["seed"].map(no_test)
    picks["net_gain"] = picks["gain"] - picks["cost"]
    picks = picks[["seed", "arm", "channel", "level", "gain", "cost", "net_gain"]]

    # The first market where EVOI and EIG choose different channels
    channel = picks.pivot(index="seed", columns="arm", values="channel")
    example = channel.index[channel["evoi"] != channel["eig"]][0]
    example = scores.loc[scores["seed"] == example]

    options = {"index": False, "float_format": "%.4g", "lineterminator": "\n"}
    picks.to_csv(HERE / "picks.csv", **options)
    example[["seed", "channel", "level", "eig", "evoi", "cost", "net"]].to_csv(
        HERE / "example.csv", **options
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
