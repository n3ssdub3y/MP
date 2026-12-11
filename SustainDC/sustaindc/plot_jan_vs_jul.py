"""January vs July comparison charts (California, fixed-day evaluations + training curves).

Writes PNGs (16:9, 200 dpi) to results/plots/jan_vs_jul/ and a summary CSV.
Run:  python plot_jan_vs_jul.py
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
OUT = "results/plots/jan_vs_jul"
os.makedirs(OUT, exist_ok=True)

COLOR = {"July": "#eb6834", "January": "#2a78d6"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})

# policy label -> (July csv policy name, January csv policy name)
POLICIES = [
    ("Original HAPPO\n(paper setup)", "happo_old", "happo_old_jul"),
    ("Shaped reward v1\n(from scratch)", "happo_shaped_v1", "happo_shaped_v1_jul"),
    ("Hand-written\ncarbon rule", "carbon_rule", "carbon_rule"),
    ("Warm start only\n(clone of rule)", "bc_rule_clone", "bc_rule_clone_jan"),
    ("Warm start +\nRL fine-tune", "happo_bc_finetune", "happo_bc_finetune_jan"),
]
JUL = pd.read_csv("results/fixed_day_eval_ca_happo_bc_finetune.csv")
JAN = pd.concat([pd.read_csv("results/fixed_day_eval_ca_jan_bc_finetune.csv"),
                 pd.read_csv("results/fixed_day_eval_ca_jan_julmodels.csv").query("policy == 'happo_shaped_v1_jul'")])


def per_day(df, pol):
    base = df[df.policy == "do_nothing"].drop_duplicates("episode").set_index("episode").co2_kg
    g = df[df.policy == pol].drop_duplicates("episode").set_index("episode").co2_kg
    return -(g / base - 1) * 100  # % CO2 saved, per day


def finish(fig, ax, title, subtitle, name, top=0.86):
    fig.suptitle(title, x=0.02, ha="left", fontsize=18, fontweight="bold")
    fig.text(0.02, top + 0.035, subtitle, fontsize=12, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


rows = []
for label, pj, pn in POLICIES:
    for month, df, p in [("July", JUL, pj), ("January", JAN, pn)]:
        s = per_day(df, p)
        rows.append(dict(policy=label.replace("\n", " "), month=month, mean=s.mean(), lo=s.min(), hi=s.max()))
summ = pd.DataFrame(rows)
summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)

# 1. CO2 saved by policy, July vs January ---------------------------------------
fig, ax = plt.subplots(figsize=(12, 6.75))
x = np.arange(len(POLICIES))
w = 0.38
for i, month in enumerate(["July", "January"]):
    s = summ[summ.month == month]
    xs = x + (i - 0.5) * (w + 0.02)
    ax.bar(xs, s["mean"], width=w, color=COLOR[month], label=month, edgecolor=SURFACE, linewidth=2)
    ax.errorbar(xs, s["mean"], yerr=[s["mean"] - s["lo"], s["hi"] - s["mean"]], fmt="none",
                ecolor=INK2, elinewidth=1.2, capsize=4)
    for xx, v in zip(xs, s["mean"]):
        ax.text(xx, v + 0.55, f"{v:.1f}%", ha="center", fontsize=12, color=INK, fontweight="bold")
ax.set_xticks(x, [p[0] for p in POLICIES], fontsize=11)
ax.set_ylabel("CO₂ saved vs do-nothing (%)")
ax.set_ylim(0, 16)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left")
ax.text(0.99, 0.97, "January bars for Original HAPPO and Shaped v1 use the July-trained models (not retrained)",
        transform=ax.transAxes, ha="right", va="top", fontsize=10, color=INK2)
finish(fig, ax, "The warm-started agent beats the paper-style HAPPO in both seasons",
       "California · 10 identical start days per month · bars = mean, whiskers = best/worst day · 0 tasks dropped in every case",
       "1_co2_saved_by_policy.png")

# 2. Where the saving comes from: cooling vs timing ------------------------------
fig, ax = plt.subplots(figsize=(12, 6.75))
months = ["July", "January"]
cool = [summ.query("month == @m and policy.str.startswith('Original')", engine="python")["mean"].iloc[0] for m in months]
best = [summ.query("month == @m and policy.str.startswith('Warm start + RL')", engine="python")["mean"].iloc[0] for m in months]
timing = [b - c for b, c in zip(best, cool)]
y = np.arange(2)
ax.barh(y, cool, color="#8a8984", height=0.5, edgecolor=SURFACE, linewidth=2, label="Efficient cooling setpoint (what the paper-style HAPPO learns)")
ax.barh(y, timing, left=cool, color=[COLOR[m] for m in months], height=0.5, edgecolor=SURFACE, linewidth=2,
        label="Carbon-aware timing: battery + load shifting (added by our method)")
for yy, c, t in zip(y, cool, timing):
    ax.text(c / 2, yy, f"{c:.1f}%", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
    ax.text(c + t / 2, yy, f"+{t:.1f}", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
    ax.text(c + t + 0.2, yy, f"{c + t:.1f}% total", va="center", fontsize=13, color=INK)
ax.set_yticks(y, months, fontsize=14)
ax.set_xlabel("CO₂ saved vs do-nothing (%)")
ax.set_xlim(0, 16)
ax.set_ylim(1.6, -1.2)  # inverted, with room above the bars for the legend
ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#8a8984", label="Efficient cooling setpoint (what the paper-style HAPPO learns)"),
                   Patch(color=COLOR["July"], label="Carbon-aware timing, July: battery + load shifting (our method)"),
                   Patch(color=COLOR["January"], label="Carbon-aware timing, January")],
          loc="upper left", fontsize=11)
finish(fig, ax, "Timing is worth more in winter",
       f"Cooling saves ~9% in both months; battery + load-shift timing adds +{timing[0]:.1f} points in July and +{timing[1]:.1f} in January (bigger daily carbon swings)",
       "2_saving_breakdown.png")

# 3. Per-day difference to the rule ---------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6.75))
for month, df, p in [("July", JUL, "happo_bc_finetune"), ("January", JAN, "happo_bc_finetune_jan")]:
    rule = df[df.policy == "carbon_rule"].drop_duplicates("episode").set_index("episode").co2_kg
    g = df[df.policy == p].drop_duplicates("episode").set_index("episode").co2_kg
    diff = (g / rule - 1) * 100
    days = np.arange(1, len(diff) + 1)
    ax.plot(days, diff.values, color=COLOR[month], lw=2, marker="o", ms=8, label=month)
    ax.annotate(f"{month}: {int((diff < 0).sum())}/10 days better than rule",
                (days[-1], diff.values[-1]), xytext=(10, 0), textcoords="offset points", va="center", fontsize=12, color=INK)
ax.axhline(0, color=INK2, lw=1)
ax.text(0.6, 0.01, "rule", fontsize=11, color=INK2, va="bottom")
ax.set_xticks(np.arange(1, 11), [f"Day {d}" for d in range(1, 11)], fontsize=11)
ax.set_xlim(0.5, 13.5)
ax.set_ylabel("CO₂ vs hand-written rule (%)  ·  below 0 = better")
ax.legend(loc="upper left")
finish(fig, ax, "Against the rule: a small, consistent win in July, a tie in January",
       "Warm start + RL fine-tune (each trained on its own month) vs the carbon rule on the same 10 start days",
       "3_vs_rule_per_day.png")

# 4. Training curves: eval CO2 and deferral, July vs January ----------------------
REF = {"July": 89605.27, "January": 93808.63}
runs = {"July": "results/run_metrics/ca_happo_bc_finetune/eval.csv",
        "January": "results/run_metrics/ca_happo_bc_finetune_jan/eval.csv"}
fig, axes = plt.subplots(1, 2, figsize=(12, 6.75))
for month, path in runs.items():
    e = pd.read_csv(path)
    saved = -(e.co2 / REF[month] - 1) * 100
    axes[0].plot(e.env_steps, saved, color=COLOR[month], lw=2, marker="o", ms=6, label=month)
    b = e[e.saved_checkpoint].iloc[-1]
    axes[0].scatter([b.env_steps], [-(b.co2 / REF[month] - 1) * 100], s=160, facecolor="none", edgecolor=COLOR[month], lw=2, zorder=4)
    axes[1].plot(e.env_steps, e.tasks_in_queue / 1e6, color=COLOR[month], lw=2, marker="o", ms=6, label=month)
for ax in axes:
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e6:.1f}M")
    ax.set_xlabel("Environment steps")
axes[0].set_title("Eval CO₂ saved vs do-nothing (%)", loc="left", fontsize=14)
axes[0].text(0.02, 0.03, "circle = saved (best) checkpoint\nevals use 5 random start days, so ±1–2 pts is noise",
             transform=axes[0].transAxes, fontsize=10, color=INK2)
axes[1].set_title("Eval queue-sum (M tasks·steps): deferral drift", loc="left", fontsize=14)
axes[0].legend(loc="upper right")
fig.suptitle("Training: July improves early and holds; January holds, then drifts", x=0.02, ha="left", fontsize=18, fontweight="bold")
fig.text(0.02, 0.895, "Warm start + RL fine-tune runs · 0 tasks dropped in every eval of both runs", fontsize=12, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(os.path.join(OUT, "4_training_curves.png"), dpi=200)
plt.close(fig)
print("wrote", os.path.join(OUT, "4_training_curves.png"))
