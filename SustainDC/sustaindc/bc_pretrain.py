"""Behaviour-cloning warm start: teach the HAPPO actors to copy the carbon-aware rule.

Steps
1. Roll out `eval_fixed_days.carbon_rule_actions` (DC action 0 + carbon-aware load
   shifting and battery timing) in the training env (random start days) and record each
   agent's observation and the rule's action.
2. Build a HAPPO runner with the same network as all earlier runs and train each actor
   by maximum likelihood (cross-entropy) on the rule's actions.
3. Save models/actor_agent{i}.pt plus critic/value-normaliser files and config.json in a
   HARL-style run dir, so that
     - eval_fixed_days.py can evaluate the cloned policy, and
     - train_sustaindc.py --model_dir <run>/models can fine-tune it with RL.

Usage:
  python bc_pretrain.py --location ca --episodes 30 --epochs 30 --out results/sustaindc/ca/happo/bc_rule
"""
import argparse
import json
import os
import random
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())

import eval_fixed_days as E
from harl.runners import RUNNER_REGISTRY
from harl.utils.configs_tools import get_defaults_yaml_args

# Same settings as every earlier CA run (happo_2M_matched / shaped runs) + v2 rewards and a
# team reward (individual_reward_weight 1/3), which is what the fine-tune will use.
ALGO_OVERRIDES = dict(lr=0.0003, critic_lr=0.0003, clip_param=0.25, entropy_coef=0.01,
                      actor_num_mini_batch=1, critic_num_mini_batch=1, hidden_sizes=[16, 16, 16],
                      initialization_method="orthogonal_", eval_episodes=5, eval_interval=25,
                      n_rollout_threads=1, n_eval_rollout_threads=1, use_eval=False)
ENV_OVERRIDES = dict(ls_reward="shaped2_ls_reward", dc_reward="shaped2_dc_reward",
                     bat_reward="shaped2_bat_reward", individual_reward_weight=1 / 3)


def set_nested(d, key, value):
    for k, v in d.items():
        if isinstance(v, dict):
            set_nested(v, key, value)
        elif k == key:
            d[k] = value


def collect(env_args, episodes, seed0):
    obs_buf = [[] for _ in range(3)]
    act_buf = [[] for _ in range(3)]
    for k in range(episodes):
        env = E.make_env(env_args)
        random.seed(seed0 + k)
        env.seed(seed0 + k)
        obs, _, _ = env.reset()
        while True:
            a = E.carbon_rule_actions(env)
            for i in range(3):
                obs_buf[i].append(np.array(obs[i], dtype=np.float32))
                act_buf[i].append(int(a[i]))
            obs, _, _, dones, _, _ = env.step(a.reshape(-1, 1))
            if all(dones):
                break
        print(f"  collected episode {k + 1}/{episodes} ({len(act_buf[0])} samples)", flush=True)
    return [np.stack(o) for o in obs_buf], [np.array(a) for a in act_buf]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--location", default="ca")
    p.add_argument("--month", type=int, default=6, help="0-based month (0=Jan ... 6=Jul)")
    p.add_argument("--co2_ref", type=float, default=None, help="do-nothing CO2 per step for this month/location")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed0", type=int, default=5000, help="start-day seeds (kept apart from eval seeds 1000+)")
    p.add_argument("--out", default="results/sustaindc/ca/happo/bc_rule")
    p.add_argument("--seed", type=int, default=1, help="torch/numpy seed for the cloning run")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    algo_args, env_args = get_defaults_yaml_args("happo", "sustaindc")
    for k, v in ALGO_OVERRIDES.items():
        set_nested(algo_args, k, v)
    set_nested(algo_args, "seed", args.seed)
    env_args.update(ENV_OVERRIDES, location=args.location, month=args.month)
    if args.co2_ref:
        env_args["co2_ref"] = args.co2_ref
    algo_args["logger"]["log_dir"] = os.path.join(args.out, "_runner_tmp")
    main_args = dict(algo="happo", env="sustaindc", exp_name="bc_rule", load_config="")

    print("Collecting carbon-rule demonstrations...", flush=True)
    t0 = time.time()
    X, Y = collect(env_args, args.episodes, args.seed0)
    print(f"  {len(Y[0])} samples per agent in {time.time() - t0:.0f}s")
    for i, name in enumerate(["load-shift", "cooling", "battery"]):
        print(f"  {name} action mix: " + " ".join(f"{a}:{(Y[i] == a).mean():.1%}" for a in range(3)))

    runner = RUNNER_REGISTRY["happo"](main_args, algo_args, env_args)
    device = runner.device
    n = len(Y[0])
    idx = np.random.permutation(n)
    split = int(0.9 * n)
    tr, va = idx[:split], idx[split:]
    rn = algo_args["model"]["recurrent_n"]
    rh = algo_args["model"]["hidden_sizes"][-1]

    for i in range(3):
        actor = runner.actor[i].actor
        opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
        Xt = torch.tensor(X[i], device=device)
        Yt = torch.tensor(Y[i], device=device).long().unsqueeze(-1)
        for ep in range(args.epochs):
            actor.train()
            perm = np.random.permutation(tr)
            tot = 0.0
            for b in range(0, len(perm), args.batch):
                bi = perm[b:b + args.batch]
                m = len(bi)
                logp, _, _ = actor.evaluate_actions(
                    Xt[bi], torch.zeros(m, rn, rh, device=device), Yt[bi],
                    torch.ones(m, 1, device=device))
                loss = -logp.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * m
            if ep % 5 == 4 or ep == args.epochs - 1:
                actor.eval()
                with torch.no_grad():
                    acts, _, _ = actor(Xt[va], torch.zeros(len(va), rn, rh, device=device),
                                       torch.ones(len(va), 1, device=device), None, deterministic=True)
                acc = (acts.squeeze(-1) == Yt[va].squeeze(-1)).float().mean().item()
                print(f"  agent {i} epoch {ep + 1}: train NLL {tot / len(tr):.4f}  val accuracy {acc:.1%}", flush=True)

    model_dir = os.path.join(args.out, "models")
    os.makedirs(model_dir, exist_ok=True)
    runner.save_dir = model_dir
    runner.logger.episode = 0                    # save() writes a log line that needs these
    runner.logger.avg_eval_episode_reward = float("nan")
    runner.save()  # actor_agent{i}.pt, critic_agent.pt (untrained), value_normalizer.pt
    cfg = dict(main_args=main_args, algo_args=algo_args, env_args=env_args)
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    runner.close()
    print(f"Saved behaviour-cloned actors to {model_dir}")


if __name__ == "__main__":
    main()
