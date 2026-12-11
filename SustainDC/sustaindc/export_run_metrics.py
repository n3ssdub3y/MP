"""Export each training run's TensorBoard history to CSV, one folder per model.

For charts and research comparison. For every run listed in RUNS this writes
results/run_metrics/<name>/train.csv   one row per logged training update
results/run_metrics/<name>/eval.csv    one row per periodic evaluation (5-episode mean)
results/run_metrics/<name>/info.json   run dir, algorithm, location, rewards, saved checkpoint
and a combined results/run_metrics/all_eval.csv / all_train.csv (long format).

Notes for readers of the CSVs:
- `*_reward` columns use each run's own reward function, so rewards are NOT comparable
  across runs with different reward settings. CO2, energy, water, queue and dropped are.
- `tasks_in_queue` in eval.csv is a running sum over the episode's steps, not the work
  left at the end (see training_progress_log_shaped.md, 04:25 note).

Usage:  python export_run_metrics.py            (all runs)
        python export_run_metrics.py happo_shaped2_ca
"""
import glob
import json
import os
import re
import sys
import warnings

import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

warnings.filterwarnings("ignore")

OUT = "results/run_metrics"

# name -> run directory (the seed-* folder). Add new runs here.
RUNS = {
    "ca_mappo_default": "results/sustaindc/ca/mappo/mappo_2M/seed-00001-2026-11-18-23-34-09",
    "ca_happo_default": "results/sustaindc/ca/happo/happo_2M_matched/seed-00001-2026-11-19-06-42-14",
    "az_mappo_default": "results/sustaindc/az/mappo/mappo_2M_az/seed-00001-2026-11-19-21-20-31",
    "az_happo_default": "results/sustaindc/az/happo/happo_2M_az/seed-00001-2026-11-19-23-22-57",
    "ca_happo_co2": "results/sustaindc/ca/happo/happo_co2_ca/seed-00001-2026-11-26-00-49-36",
    "ca_happo_shaped_v1": "results/sustaindc/ca/happo/happo_shaped_ca/seed-00001-2026-11-26-03-14-17",
    "ca_happo_shaped_v2": "results/sustaindc/ca/happo/happo_shaped2_ca/seed-*",
    "ca_happo_bc_finetune": "results/sustaindc/ca/happo/happo_bc_finetune_ca/seed-*",
    "ca_happo_bc_finetune_jan": "results/sustaindc/ca/happo/happo_bc_finetune_ca_jan/seed-*",
    "ca_happo_bc_finetune_s2": "results/sustaindc/ca/happo/happo_bc_finetune_ca_s2/seed-*",
    "ca_happo_default_s2": "results/sustaindc/ca/happo/happo_2M_matched/seed-00002-*",
    "ca_happo_default_s3": "results/sustaindc/ca/happo/happo_2M_matched/seed-00003-*",
}

TRAIN_TAGS = {
    "train/average_step_rewards": "train_avg_episode_reward",  # HARL logs the episode reward under this tag
    "metrics/Average_Net_Energy": "net_energy",
    "metrics/Average_CO2_Footprint": "co2",
    "metrics/Total_Water_Usage": "water",
    "metrics/Total_Tasks_in_Queue": "tasks_in_queue",
    "metrics/Total_Tasks_Dropped": "tasks_dropped",
    "metrics/Average_HVAC_Power": "hvac_power",
    "metrics/Average_PUE": "pue",
}
EVAL_TAGS = {
    "metrics/eval_average_episode_rewards": "eval_reward",
    "metrics/eval_max_episode_rewards": "eval_max_reward",
    "eval_metrics/Average_Net_Energy": "net_energy",
    "eval_metrics/Average_CO2_Footprint": "co2",
    "eval_metrics/Total_Water_Usage": "water",
    "eval_metrics/Total_Tasks_in_Queue": "tasks_in_queue",
    "eval_metrics/Total_Tasks_Dropped": "tasks_dropped",
    "eval_metrics/Average_HVAC_Power": "hvac_power",
    "eval_metrics/Average_PUE": "pue",
}


def scalars_frame(ea, tags):
    available = set(ea.Tags()["scalars"])
    cols = {}
    for tag, col in tags.items():
        if tag in available:
            cols[col] = pd.Series({e.step: e.value for e in ea.Scalars(tag)})
    df = pd.DataFrame(cols)
    df.index.name = "env_steps"
    return df.reset_index()


def export(name, pattern):
    matches = sorted(glob.glob(pattern))
    if not matches:
        print(f"skip {name}: no run dir matching {pattern}")
        return None
    run_dir = matches[-1]
    events = glob.glob(os.path.join(run_dir, "logs", "events*"))
    if not events:
        print(f"skip {name}: no TensorBoard events in {run_dir}")
        return None
    ea = EventAccumulator(events[0], size_guidance={"scalars": 0})
    ea.Reload()
    train, ev = scalars_frame(ea, TRAIN_TAGS), scalars_frame(ea, EVAL_TAGS)
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    steps_per_ep = cfg["algo_args"]["train"]["episode_length"] * cfg["algo_args"]["train"]["n_rollout_threads"]
    for df in (train, ev):
        df.insert(1, "episode", (df["env_steps"] // steps_per_ep).astype(int))
    saves = []
    prog = os.path.join(run_dir, "progress.txt")
    if os.path.exists(prog):
        saves = [int(m.group(1)) for m in re.finditer(r"episode (\d+)", open(prog, encoding="utf-8").read())]
    ev["saved_checkpoint"] = ev["episode"].isin(saves)
    env = cfg["env_args"]
    info = dict(name=name, run_dir=run_dir.replace("\\", "/"), algo=cfg["main_args"]["algo"],
                location=env.get("location"), ls_reward=env.get("ls_reward"), dc_reward=env.get("dc_reward"),
                bat_reward=env.get("bat_reward"), individual_reward_weight=env.get("individual_reward_weight"),
                num_env_steps=cfg["algo_args"]["train"]["num_env_steps"],
                best_checkpoint_episode=saves[-1] if saves else None,
                train_rows=len(train), eval_rows=len(ev))
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    train.to_csv(os.path.join(d, "train.csv"), index=False)
    ev.to_csv(os.path.join(d, "eval.csv"), index=False)
    json.dump(info, open(os.path.join(d, "info.json"), "w"), indent=2)
    print(f"{name}: {len(train)} train rows, {len(ev)} evals, best ckpt ep {info['best_checkpoint_episode']} -> {d}")
    return name, train, ev, info


def main():
    names = sys.argv[1:] or list(RUNS)
    done = [r for r in (export(n, RUNS[n]) for n in names) if r]
    if len(sys.argv) == 1 and done:
        allt = pd.concat([t.assign(run=n, algo=i["algo"], location=i["location"]) for n, t, _, i in done])
        alle = pd.concat([e.assign(run=n, algo=i["algo"], location=i["location"]) for n, _, e, i in done])
        allt.to_csv(os.path.join(OUT, "all_train.csv"), index=False)
        alle.to_csv(os.path.join(OUT, "all_eval.csv"), index=False)
        print(f"combined: {len(allt)} train rows, {len(alle)} eval rows")


if __name__ == "__main__":
    main()
