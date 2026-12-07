"""Plot daily point error and upper-bound coverage from the taxi experiment."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


def plot(results):
    daily = pd.read_csv(results / "daily.csv", parse_dates=["date"])
    fig, (error, cover) = plt.subplots(2, 1, figsize=(9.4, 5.7), sharex=True)
    colors = {"local_median": "#146b67", "xgboost": "#a94a2c"}
    for model, label in [("local_median", "Pickup-zone median"), ("xgboost", "XGBoost")]:
        rows = daily[daily.model == model]
        error.plot(rows.date, rows.sum_absolute_error_minutes / rows["count"], lw=2, color=colors[model], label=label)
        cover.plot(rows.date, 100 * rows.covered / rows["count"], lw=2, color=colors[model])
    cover.axhline(90, color="#555555", ls="--", lw=1)
    cover.text(1, 90, " 90% target", transform=cover.get_yaxis_transform(), va="center", fontsize=9)
    error.set_ylabel("Mean absolute error\n(minutes)")
    cover.set_ylabel("Trips within bound\n(%)")
    cover.set_xlabel("August 2024 · pickup date in New York City", labelpad=9)
    cover.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 5, 10, 15, 20, 25, 31]))
    cover.xaxis.set_major_formatter(mdates.DateFormatter("%d"))
    error.legend(loc="upper left", frameon=False, ncol=2)
    fig.suptitle("Taxi ride duration at pickup", x=.12, ha="left", fontsize=18, fontweight="bold")
    for ax in (error, cover):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d5d5d2", lw=.7)
        ax.set_axisbelow(True)
        ax.margins(x=.015, y=.18)
    fig.subplots_adjust(left=.12, right=.87, top=.89, bottom=.14, hspace=.18)
    fig.savefig(results / "august.png", dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("runs/tlc"))
    plot(parser.parse_args().results)
