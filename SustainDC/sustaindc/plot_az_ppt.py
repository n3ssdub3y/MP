"""PPT-ready charts for the Arizona MAPPO vs HAPPO runs and the fixed-day evaluation.

Writes PNGs (16:9, 200 dpi) to results/plots/az_ppt/.
Run:  python plot_az_ppt.py
"""
import glob
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

warnings.filterwarnings("ignore")

OUT = "results/plots/az_ppt"
os.makedirs(OUT, exist_ok=True)

RUNS = {
    "MAPPO": "results/sustaindc/az/mappo/mappo_2M_az/seed-00001-2026-11-19-21-20-31",
    "HAPPO": "results/sustaindc/az/happo/happo_2M_az/seed-00001-2026-11-19-23-22-57",
}
COLOR = {"MAPPO": "#2a78d6", "HAPPO": "#eb6834", "Do-nothing": "#8a8984"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def scalars(run_dir, tag):
    f = glob.glob(os.path.join(run_dir, "logs", "events*"))[0]
    ea = EventAccumulator(f, size_guidance={"scalars": 0})
    ea.Reload()
    s = ea.Scalars(tag)
    return np.array([e.step for e in s]), np.array([e.value for e in s])


def finish(fig, ax, title, subtitle, name):
    ax.set_title(title, loc="left", fontsize=18, fontweight="bold", color=INK, pad=30)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=12, color=INK2, va="bottom")
    fig.tight_layout()
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


def mfmt(x, _=None):
    if x == 0:
        return "0"
    return f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}k"


# 1. Eval reward during training -------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6.75))
for name, rd in RUNS.items():
    x, y = scalars(rd, "metrics/eval_average_episode_rewards")
    ax.plot(x, y, color=COLOR[name], lw=2, marker="o", ms=6, label=name, zorder=3)
    b = int(np.argmax(y))
    ax.scatter([x[b]], [y[b]], s=140, facecolor="none", edgecolor=COLOR[name], lw=2, zorder=4)
    ax.annotate(f"{name} best {y[b]:+.0f}", (x[b], y[b]), xytext=(0, 14), textcoords="offset points",
                ha="center", fontsize=11, color=INK)
ax.axhline(0, color=INK2, lw=0.8)
ax.axvline(409600, color=INK2, lw=1, ls=":")
ax.text(409600, -640, "  both stop dropping tasks\n  at 409,600 steps", fontsize=11, color=INK2, va="bottom")
ax.xaxis.set_major_formatter(mfmt)
ax.set_xlabel("Environment steps")
ax.set_ylabel("Eval episode reward (5-episode mean)")
ax.set_ylim(-700, 600)
ax.legend(loc="lower right")
finish(fig, ax, "Arizona: both algorithms learn on the same schedule",
       "Eval reward during training · one seed each · reward is noisy (±400 by start day)", "1_az_eval_reward.png")

# 2. Late drift: eval tasks in queue --------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6.75))
for name, rd in RUNS.items():
    x, y = scalars(rd, "eval_metrics/Total_Tasks_in_Queue")
    m = x >= 500000
    ax.plot(x[m], y[m], color=COLOR[name], lw=2, marker="o", ms=6, label=name, zorder=3)
    ax.annotate(f"{name}: {mfmt(y[-1])}", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=12, color=INK)
ax.xaxis.set_major_formatter(mfmt)
ax.yaxis.set_major_formatter(mfmt)
ax.set_xlabel("Environment steps")
ax.set_ylabel("Tasks left in queue at end of eval")
ax.set_xlim(450000, 2150000)
ax.legend(loc="upper left")
finish(fig, ax, "HAPPO resists the late over-deferral drift",
       "Arizona eval policy, after both had learned to clear the backlog (from 512k steps)", "2_az_eval_queue_drift.png")

# 3. Fixed-day CO2 saving, both states -----------------------------------------
rows = []
for st in ["ca", "az"]:
    df = pd.read_csv(f"results/fixed_day_eval_{st}.csv")
    base = df[df.policy == "do_nothing"].set_index("episode")
    for pol in ["mappo", "happo"]:
        g = df[df.policy == pol].set_index("episode")
        rows.append(dict(state=st.upper(), policy=pol.upper(),
                         co2_pct=(g.co2_kg.mean() / base.co2_kg.mean() - 1) * 100,
                         rew=(g.reward - base.reward).mean(),
                         per_day=((g.co2_kg / base.co2_kg - 1) * 100).values))
res = pd.DataFrame(rows)

fig, ax = plt.subplots(figsize=(12, 6.75))
states, w = ["CA", "AZ"], 0.34
for i, pol in enumerate(["MAPPO", "HAPPO"]):
    vals = [-res[(res.state == s) & (res.policy == pol)].co2_pct.iloc[0] for s in states]
    xs = np.arange(2) + (i - 0.5) * (w + 0.02)
    ax.bar(xs, vals, width=w, color=COLOR[pol], label=pol, edgecolor=SURFACE, linewidth=2)
    for xx, v in zip(xs, vals):
        ax.text(xx, v + 0.15, f"{v:.1f}%", ha="center", fontsize=14, fontweight="bold", color=INK)
ax.set_xticks(np.arange(2), ["California", "Arizona"], fontsize=14)
ax.set_ylabel("CO₂ saved vs do-nothing (%)")
ax.set_ylim(0, 11)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right")
finish(fig, ax, "Both algorithms cut CO₂ by ~9% in both states",
       "10 identical July start days per policy · best checkpoints · 0 tasks dropped", "3_fixed_day_co2_saving.png")

# 4. Per-day consistency --------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6.75))
days = np.arange(1, 11)
styles = {("CA", "MAPPO"): "-", ("CA", "HAPPO"): "-", ("AZ", "MAPPO"): "--", ("AZ", "HAPPO"): "--"}
for _, r in res.iterrows():
    ax.plot(days, -r.per_day, color=COLOR[r.policy], ls=styles[(r.state, r.policy)], lw=2,
            marker="o" if r.state == "CA" else "s", ms=7, label=f"{r.state} {r.policy}")
ax.set_xticks(days, [f"Day {d}" for d in days], fontsize=11)
ax.set_ylabel("CO₂ saved vs do-nothing (%)")
ax.set_ylim(0, 12)
ax.legend(loc="lower center", ncol=4)
finish(fig, ax, "The saving holds on every single day",
       "Per-day CO₂ reduction on the same 10 start days (solid = California, dashed = Arizona)", "4_fixed_day_per_day.png")

# 5. Reward vs CO2: small multiples --------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 6.75))
labels = [f"{s} {p}" for s, p in zip(res.state, res.policy)]
cols = [COLOR[p] for p in res.policy]
for ax, col, title, unit in [(axes[0], "rew", "Reward gain vs do-nothing", ""),
                             (axes[1], "co2_pct", "CO₂ saved vs do-nothing", "%")]:
    vals = res[col].values if col == "rew" else -res[col].values
    ax.barh(labels[::-1], vals[::-1], color=cols[::-1], edgecolor=SURFACE, linewidth=2)
    for yy, v in enumerate(vals[::-1]):
        ax.text(v + (abs(vals).max() * 0.02), yy, f"{v:+.1f}{unit}" if col == "rew" else f"{v:.1f}{unit}",
                va="center", fontsize=12, color=INK)
    ax.set_title(title, fontsize=14, color=INK, loc="left")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", visible=False)
axes[0].set_xlim(min(-20, res.rew.min() * 1.2), res.rew.max() * 1.25)
axes[1].set_xlim(0, 11)
fig.suptitle("Reward is a poor proxy for carbon", x=0.02, ha="left", fontsize=18, fontweight="bold")
fig.text(0.02, 0.905, "Same ~9% CO₂ saving everywhere, but reward gains range from -2 to +165",
         fontsize=12, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(os.path.join(OUT, "5_reward_vs_co2.png"), dpi=200)
plt.close(fig)
print("wrote", os.path.join(OUT, "5_reward_vs_co2.png"))

res.drop(columns="per_day").to_csv(os.path.join(OUT, "fixed_day_summary.csv"), index=False)
