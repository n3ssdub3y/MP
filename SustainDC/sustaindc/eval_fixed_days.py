"""
Fixed-day evaluation of trained SustainDC checkpoints against a do-nothing baseline.

During training, every eval episode starts on a random day (within +/-7 days of the
configured month start) and a random hour, which makes 5-episode eval scores swing by
hundreds of points. This script runs every policy on the SAME list of start (day, hour)
pairs, with the reward module's energy history cleared before each episode, so the
numbers are directly comparable.

Usage:
    python eval_fixed_days.py --location az --episodes 10 \
        --runs mappo=results/sustaindc/az/mappo/mappo_2M_az/seed-... \
               happo=results/sustaindc/az/happo/happo_2M_az/seed-... \
        --out results/fixed_day_eval_az.csv

Each episode uses a freshly built env, because the DC env keeps its CRAC setpoint
across reset().

The `models/` folder of each run holds the best checkpoint (HARL saves only when the
eval reward improves).
"""
import os
import sys
import json
import random
import argparse
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())

from harl.algorithms.actors import ALGO_REGISTRY
from harl.envs.sustaindc.harlsustaindc_env import HARLSustainDCEnv
import utils.reward_creator as reward_creator

DO_NOTHING = np.array([1, 1, 2])  # agent_ls, agent_dc, agent_bat do-nothing actions


def make_env(env_args):
    env_args = dict(env_args)
    env_args.setdefault("month", 6)
    return HARLSustainDCEnv(env_args)


def load_actors(run_dir, env):
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    algo = cfg["main_args"]["algo"]
    algo_args = cfg["algo_args"]
    actors = []
    for i in range(env.n_agents):
        a = ALGO_REGISTRY[algo]({**algo_args["model"], **algo_args["algo"]},
                                env.observation_space[i], env.action_space[i],
                                device=torch.device("cpu"))
        state = torch.load(os.path.join(run_dir, "models", f"actor_agent{i}.pt"), map_location="cpu")
        a.actor.load_state_dict(state)
        a.actor.eval()
        actors.append(a)
    rnn_n = algo_args["model"]["recurrent_n"]
    rnn_h = algo_args["model"]["hidden_sizes"][-1]
    return actors, rnn_n, rnn_h


def carbon_rule_actions(env, lo=40, hi=60, half_window=48):
    """Hand-written carbon-aware baseline. Cooling: always DC action 0 (the best fixed
    setpoint action). Load shifting + battery: compare current grid CI with the
    surrounding +/-12 h (48 steps); in the top (100-hi)% defer work and discharge the
    battery, in the bottom lo% run queued work and charge, otherwise do nothing / idle."""
    cm = env.env.unwrapped.env.ci_m
    t, cs = cm.time_step, cm.carbon_smooth
    win, cur = cs[max(0, t - half_window):t + half_window], cs[t]
    if cur >= np.percentile(win, hi):
        return np.array([0, 0, 1])   # defer, setpoint action 0, discharge
    if cur <= np.percentile(win, lo):
        return np.array([2, 0, 0])   # process queue, setpoint action 0, charge
    return np.array([1, 0, 2])       # do nothing, setpoint action 0, idle


def run_episode(env, start_seed, actors=None, rnn_n=1, rnn_h=16):
    reward_creator.energy_history.clear()
    random.seed(start_seed)          # SustainDC.reset draws start day/hour from `random`
    env.seed(start_seed)
    obs, _, avail = env.reset()
    n = env.n_agents
    rnn = np.zeros((n, rnn_n, rnn_h), dtype=np.float32)
    masks = np.ones((n, 1), dtype=np.float32)
    tot_reward = co2 = energy = water = dropped = 0.0
    start = None
    queue = 0
    while True:
        if actors is None:
            acts = DO_NOTHING
        elif actors == "carbon_rule":
            acts = carbon_rule_actions(env)
        else:
            acts = []
            for i, a in enumerate(actors):
                with torch.no_grad():
                    act, h = a.act(np.array([obs[i]]), rnn[i:i + 1], masks[i:i + 1],
                                   np.array([avail[i]]) if avail is not None else None,
                                   deterministic=True)
                rnn[i] = h.cpu().numpy()[0]
                acts.append(int(act.cpu().numpy().flatten()[0]))
            acts = np.array(acts)
        obs, _, rew, dones, infos, avail = env.step(acts.reshape(-1, 1))
        tot_reward += float(np.mean([r[0] for r in rew]))
        ls, dc, bat = infos[0], infos[1], infos[2]
        if start is None:
            start = (dc.get("day"), dc.get("hour"))
        co2 += bat.get("bat_CO2_footprint", 0.0)
        energy += bat.get("bat_total_energy_with_battery_KWh", 0.0)
        water += dc.get("dc_water_usage", 0.0)
        dropped += ls.get("ls_tasks_dropped", 0.0)
        queue = ls.get("ls_tasks_in_queue", 0)
        if all(dones):
            break
    return dict(start_day=start[0], start_hour=start[1], reward=tot_reward,
                co2_kg=co2, energy_MWh=energy / 1e3, water=water,
                final_queue=queue, dropped=dropped)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--location", required=True)
    p.add_argument("--month", type=int, default=None,
                   help="0-based month (0=Jan ... 6=Jul); default: the month in the run config")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--runs", nargs="*", default=[], help="name=run_dir pairs")
    p.add_argument("--out", default=None)
    p.add_argument("--rule", action="store_true",
                   help="also evaluate the hand-written carbon-aware rule baseline")
    args = p.parse_args()

    runs = [r.split("=", 1) for r in args.runs]
    if runs:
        with open(os.path.join(runs[0][1], "config.json"), encoding="utf-8") as f:
            env_args = json.load(f)["env_args"]
    else:
        from harl.utils.configs_tools import get_defaults_yaml_args
        _, env_args = get_defaults_yaml_args("mappo", "sustaindc")
    env_args["location"] = args.location
    if args.month is not None:
        env_args["month"] = args.month
    env = make_env(env_args)

    policies = [("do_nothing", None)] + ([("carbon_rule", "carbon_rule")] if args.rule else []) + runs
    rows = []
    for name, run_dir in policies:
        if run_dir is None or run_dir == "carbon_rule":
            actors, rn, rh = run_dir, 1, 16
        else:
            actors, rn, rh = load_actors(run_dir, env)
        for k in range(args.episodes):
            # Fresh env every episode: the DC env keeps its CRAC setpoint across reset()
            # (raw_curr_stpt is only set in __init__), so reusing an env leaks one
            # policy's setpoint into the next episode/policy.
            env = make_env(env_args)
            r = run_episode(env, args.seed0 + k, actors, rn, rh)
            r.update(policy=name, location=args.location, episode=k)
            rows.append(r)
            print(f"{args.location} {name:12s} ep{k} start d{r['start_day']} h{r['start_hour']}: "
                  f"reward {r['reward']:8.1f}  CO2 {r['co2_kg']:,.0f}  queue {r['final_queue']:,.0f}  dropped {r['dropped']:,.0f}",
                  flush=True)
    df = pd.DataFrame(rows)
    if args.out:
        df.to_csv(args.out, index=False)
    base = df[df.policy == "do_nothing"].set_index("episode")
    print("\nSummary (same start days for every policy):")
    for name, g in df.groupby("policy", sort=False):
        g = g.set_index("episode")
        d = g.reward - base.reward
        print(f"  {name:12s} reward {g.reward.mean():8.1f} +/- {g.reward.std():6.1f} | vs do-nothing {d.mean():+7.1f} "
              f"(wins {int((d > 0).sum())}/{len(d)}) | CO2 {g.co2_kg.mean():,.0f} ({(g.co2_kg.mean()/base.co2_kg.mean()-1)*100:+.1f}%) "
              f"| energy {g.energy_MWh.mean():,.1f} MWh | queue {g.final_queue.mean():,.0f} | dropped {g.dropped.mean():,.0f}")


if __name__ == "__main__":
    main()
