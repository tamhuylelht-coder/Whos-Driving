"""Generate figures, a portable readout and a race-by-race model explorer."""

import base64
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from common import OUT

INK, BLUE, RED, FADE = "#17263a", "#086c70", "#c83e30", "#dbe3e7"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.family": "DejaVu Sans",
    }
)


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="x", color=FADE, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(
        OUT / name, dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.22
    )
    plt.close(fig)
    return (
        "data:image/png;base64," + base64.b64encode((OUT / name).read_bytes()).decode()
    )


def identification(q):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.1), layout="constrained")
    for ax, col, title, chance, limit in zip(
        axes,
        ["accuracy", "team_accuracy"],
        ["Name the driver", "Choose between teammates"],
        [q.chance.iloc[0], 0.5],
        [1, 1],
    ):
        style(ax)
        y = np.arange(len(q))
        ax.barh(y, q[col], color=[BLUE] + ["#7399aa"] * (len(q) - 1), height=0.52)
        ax.errorbar(
            q[col],
            y,
            xerr=[q[col] - q[col + "_lo"], q[col + "_hi"] - q[col]],
            fmt="none",
            ecolor=INK,
            capsize=4,
            lw=1.5,
        )
        ax.axvline(chance, color=RED, linestyle="--", lw=1.7)
        ax.set_yticks(y, q.model)
        ax.set_ylim(len(q) - 0.4, -0.6)
        ax.set_xlim(0, limit)
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_title(title, loc="left", fontweight="bold", pad=14, color=INK)
        for i, (_, row) in enumerate(q.iterrows()):
            ax.text(
                row[col + "_hi"] + 0.018 * limit,
                i,
                f"{row[col]:.1%}",
                va="center",
                fontweight="bold",
            )
    return save(fig, "identification.png")


def importance():
    d = read("importance").head(6).sort_values("drop")
    fig, ax = plt.subplots(figsize=(9, 2.8), layout="constrained")
    style(ax)
    ax.barh(
        d.feature.str.replace("_", " ").str.capitalize(),
        d["drop"] * 100,
        color=BLUE,
        height=0.55,
    )
    ax.set_xlabel("Drop in accuracy when shuffled within a race (percentage points)")
    for i, val in enumerate(d["drop"] * 100):
        ax.text(val + 0.02 * d["drop"].max() * 100, i, f"{val:.2f}", va="center")
    ax.set_xlim(0, d["drop"].max() * 120)
    return save(fig, "importance.png")


def forecast_chart():
    d = read("forecast_by_race").pivot(
        index="session_id", columns="model", values="brier"
    )
    change = d["With style"] - d["Grid + team"]
    fig, ax = plt.subplots(figsize=(11, 2.5), layout="constrained")
    style(ax)
    ax.grid(False)
    ax.axhline(0, lw=0.8, color=INK)
    ax.axvline(23.5, ls=":", lw=1, color=INK)
    ax.bar(np.arange(48), change, color=np.where(change < 0, BLUE, RED))
    ticks = [0, 5, 11, 17, 23, 24, 29, 35, 41, 47]
    ax.set_xticks(
        ticks, ["R1", "6", "12", "18", "24", "R1", "6", "12", "18", "24"], fontsize=9
    )
    for x, year in [(0.25, "2024"), (0.75, "2025")]:
        ax.text(x, -0.27, year, ha="center", transform=ax.transAxes)
    ax.set_ylabel("Brier change")
    ax.set_xlim(-1, 48)
    return save(fig, "podium_change.png")


def main():
    q = read("identification").sort_values("accuracy", ascending=False)
    best = q.iloc[0]
    stats = read("forecast_metrics")
    pred = read("forecasts")
    metrics = stats.pivot(index="model", columns="metric", values="mean").reindex(
        pred.model.unique()
    )
    metrics.columns = ["Podium Brier ↓", "Finish rank ρ ↑"]
    metrics.index.name = None
    data = pred[
        [
            "session_id",
            "event_name",
            "model",
            "driver_id",
            "constructor_id",
            "grid",
            "win",
            "podium",
            "expected_finish",
            "position",
            "prior_orders",
            "response_prior",
            "style_available",
            "brake_lead_m",
            "corner_min_kph",
            "exit_throttle",
        ]
    ]
    order = read("orders_summary").rename(
        columns={
            "order": "Instruction",
            "n": "Pairs",
            "median_seconds": "Net seconds",
            "median_coast": "Net coast",
            "median_full": "Net full throttle",
            "response_rate": "Response",
        }
    )
    gate = read("battle_check").rename(
        columns={
            "signal": "Signal",
            "paired_drivers": "Drivers",
            "mean_battle_minus_other": "Mean change",
            "p_one_sided": "One-sided p",
            "passes": "Pass",
        }
    )
    gate["Signal"] = ["Pitch (Hz)", "Level (dBFS)", "Words / sec"]
    changes = stats[(stats.metric == "brier") & (stats.model == "With style")].iloc[0]
    params = dict(
        accuracy=identification(q),
        importance=importance(),
        forecast=forecast_chart(),
        best=best.model,
        hit=f"{best.accuracy:.1%}",
        team=f"{best.team_accuracy:.1%}",
        races=best.races,
        known=f"{best.known:,}",
        unknown=f"{best.laps-best.known:,}",
        chance=f"{best.chance:.1%}",
        pairs=f"{best.team_n:,}",
        pedals=f"{read('pedal_check').groupby('model').hit.mean()['Pedals only']:.1%}",
        metrics=metrics.to_html(border=0, float_format=lambda x: f"{x:.4f}"),
        change=f"{changes.delta_vs_base:+.4f}",
        lo=f"{changes.delta_lo:+.4f}",
        hi=f"{changes.delta_hi:+.4f}",
        orders=order.to_html(
            index=False, border=0, na_rep="—", float_format=lambda x: f"{x:.3f}"
        ),
        check=gate.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}"),
        total=order.Pairs.sum(),
        timeline=read("radio_timeline").to_json(orient="records"),
        data=data.to_json(orient="records", double_precision=5),
    )
    html = Path(__file__).with_name("template.html").read_text()
    for key, value in params.items():
        html = html.replace("{{" + key + "}}", str(value))
    (OUT / "report.html").write_text(html)


if __name__ == "__main__":
    main()
