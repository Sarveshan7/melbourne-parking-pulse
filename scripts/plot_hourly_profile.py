"""Plot average occupancy by hour (weekday vs weekend) from the gold layer's report.

Reads  data/lake/_reports/gold_hourly_profile.csv   (written by spark/jobs/gold_build.py)
Writes docs/images/hourly_occupancy_2019.png         (used in the README)

Usage:
    python scripts/plot_hourly_profile.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed, just write the file
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROFILE = Path("data/lake/_reports/gold_hourly_profile.csv")
OUT = Path("docs/images/hourly_occupancy_2019.png")

# Colours: blue/orange pair checked for colour-blind separation. Weekend is also dashed with
# square markers, so the two lines never rely on colour alone.
WEEKDAY, WEEKEND = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def main() -> None:
    profile = pd.read_csv(PROFILE).pivot(index="hour", columns="day_type", values="mean_occupancy_rate")
    weekday, weekend = profile["weekday"], profile["weekend"]
    hours = profile.index

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    ax.axvspan(7.5, 18.5, color="#f5f5f5", zorder=0)
    ax.text(13, 0.205, "Typical metered hours 7:30–18:30", ha="center", va="bottom", color=MUTED, fontsize=9)

    ax.plot(hours, weekday, color=WEEKDAY, lw=2, marker="o", ms=4.5, mec="white", mew=1.5, label="Weekday")
    ax.plot(hours, weekend, color=WEEKEND, lw=2, ls=(0, (5, 2.5)), marker="s", ms=4.5, mec="white", mew=1.5,
            label="Weekend")
    ax.text(23.3, weekday.iloc[-1], "Weekday", color=TEXT, va="center", fontsize=10)
    ax.text(23.3, weekend.iloc[-1], "Weekend", color=TEXT, va="center", fontsize=10)

    # Label only the three moments worth noticing, computed from the data rather than typed in.
    arrow = {"arrowstyle": "-", "color": MUTED, "lw": 0.8}
    day_peak = weekday.loc[9:15].idxmax()
    ax.annotate(f"Midday peak {weekday[day_peak]:.0%}\n({day_peak:02d}:00 weekdays)",
                xy=(day_peak, weekday[day_peak]), xytext=(day_peak - 2.8, 0.735), fontsize=9, color=TEXT,
                arrowprops=arrow)
    eve_peak = weekend.loc[18:22].idxmax()
    ax.annotate(f"Evening peak {weekend[eve_peak]:.0%}\n({eve_peak:02d}:00 weekends)",
                xy=(eve_peak, weekend[eve_peak]), xytext=(eve_peak + 0.6, 0.735), fontsize=9, color=TEXT,
                arrowprops=arrow)
    dip = weekday.loc[14:18].idxmin()
    ax.annotate(f"Afternoon dip {weekday[dip]:.0%}", xy=(dip, weekday[dip]),
                xytext=(dip - 2.4, weekday[dip] - 0.07), fontsize=9, color=TEXT, arrowprops=arrow)

    ax.set_xlim(-0.5, 25.2)
    ax.set_ylim(0.2, 0.8)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)], color=MUTED, fontsize=9)
    ticks = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks], color=MUTED, fontsize=9)
    ax.tick_params(length=0)
    ax.set_xlabel("Hour of day (Melbourne time)", color=MUTED, fontsize=9)

    fig.suptitle("City of Melbourne on-street parking: average occupancy by hour, 2019",
                 x=0.06, ha="left", fontsize=13, color=TEXT, fontweight="bold")
    subtitle = (
        "Time-weighted share of sensor bays occupied, across 337 street blocks and 42.7M sensor intervals"
    )
    ax.set_title(subtitle, loc="left", color=MUTED, fontsize=9.5, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT, ncol=2)
    fig.text(0.06, 0.01, "Data: City of Melbourne Open Data, On-street Car Parking Sensor Data 2019 (CC BY)",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
