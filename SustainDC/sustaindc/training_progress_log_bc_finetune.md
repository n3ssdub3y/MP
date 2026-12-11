# HAPPO warm-started from the carbon rule (behaviour cloning + RL fine-tune), California

**Goal:** CO2 ≤ **−11.1%** vs do-nothing. Earlier results on the 10 fixed days: old HAPPO −9.1%, CO2-reward −9.1%, shaped v1 **−9.9%** (best RL so far), shaped v2 −8.9%, carbon rule −12.1%.

## Two findings that shaped this run
1. **Credit-assignment bug in every earlier run.** HARL's default `state_type: EP` trains one shared critic on **agent 0's reward only** (`rewards[:, 0]`, the load-shifting agent's; see `harl/runners/on_policy_base_runner.py`). So all three agents' advantages came from the load shifter's reward. With `individual_reward_weight 0.8` the battery's and cooling agent's own rewards reached the critic at only 10% weight each, and in v2 (weight 1.0) **not at all**. That is the most likely reason the battery never acted and v2's cooling learned so late. Fix used here: a **team reward**, `individual_reward_weight 1/3`, so every agent's reward is the mean of all three and the critic sees the battery and cooling signals at full weight. (`state_type: FP` isn't a clean fix here: all agents share the same global observation, so one critic can't tell their rewards apart. `state_type` is now exposed in `sustaindc.yaml` for future use.)
2. **Behaviour cloning works.** `bc_pretrain.py` recorded the carbon rule in the training env (30 episodes, 86k samples per agent, start-day seeds 5000+, kept apart from the eval seeds 1000+) and trained the three HAPPO actors (same `[16,16,16]` network as every run) to copy it. Held-out accuracy: **load shifting 94.2% · cooling 100% · battery 93.1%**. On 5 fixed days the cloned network scores **−12.0% CO2** (rule −12.0%), with energy 925.3 MWh, 182 tasks left and 0 dropped.
   - Cloned model: `results/sustaindc/ca/happo/bc_rule/` (models/ + config.json); training log `results/bc_pretrain_ca.log`

## Fine-tune setup
- HAPPO, CA, 2,000,000 steps, seed 1, 4 rollout / 2 eval threads, `[16,16,16]`, 5-episode evals every 25 episodes
- Start from the cloned actors: `--model_dir results/sustaindc/ca/happo/bc_rule/models` (the critic starts untrained)
- Rewards: v2 (`shaped2_ls_reward`, `shaped2_dc_reward`, `shaped2_bat_reward`) with **`--individual_reward_weight 0.3333333`** (team reward). Team-average per-step reward check: rule +0.27 > rule-battery-only +0.23 > earlier agents' constant policy +0.17 > do-nothing +0.01 > always-defer −0.15
- Gentle RL so the cloned behaviour isn't wiped while the critic warms up: **actor lr 3e-5** (was 3e-4), critic lr 3e-4, **clip 0.1** (was 0.25), **entropy 0.001** (was 0.01)
- Run dir: `results/sustaindc/ca/happo/happo_bc_finetune_ca/seed-00001-2026-11-26-20-08-35` (started 20:08)
- Terminal tab: c5, "CA HAPPO BC fine-tune training"
- Chart data: `results/run_metrics/ca_happo_bc_finetune/` (refresh with `python export_run_metrics.py ca_happo_bc_finetune`)

## Success criteria (10 fixed days, `eval_fixed_days.py --rule`, at the end)
1. CO2 ≤ −11.1% vs do-nothing (the cloned start already reaches −12.0%, so the real questions are whether RL **keeps** it and whether it can **beat** the rule)
2. 0 dropped, small queue left
3. Match or beat the carbon rule (−12.1%)

**What to watch:** eval energy staying ~320–325 (it starts at 324) and eval CO2 staying low from the first eval, rather than the usual slow climb. A collapse in the first evals would mean the untrained critic is pulling the policy away from the rule. If so, the saved early checkpoint still holds close-to-rule weights. Rewards are on the team-v2 scale and not comparable with other logs.

---

## HAPPO BC fine-tune — 20:12 (baseline)
- Progress: updates 5/488, timesteps 20,480 / 2,000,000 (1%), FPS ~356
- Train avg episode reward: 1,208.5 · Avg step reward: 0.384
- Net Energy **324.141** (every from-scratch run started at ~350–360) · CO2 84,858 · Water 5,503,338
- Tasks in Queue 790,165 · Dropped 0
- **The cloned weights loaded correctly:** the very first training episodes already run at the efficient cooling setpoint

## HAPPO BC fine-tune — 20:22 (Report #1)
- Progress: updates 60/488, timesteps 245,760 / 2,000,000 (12%), FPS ~290, ETA ~22:02
- Train avg episode reward: 988.9 at ep 60. The 12 readings so far (ep 5–60) range from 959 to 1,209 and average **~1,082**, flat from the very first episode
- Net Energy 324.6 (**317.5–331.5 throughout**) · CO2 66,472 (66.5k–85.2k) · Tasks in Queue 724,110 (695k–860k) · Dropped 0
- Evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | shaped v1 at same ep: Energy / CO2 |
|---|---|---|---|---|---|---|
| 25 | 1,031.4 | 322.9 | 79.2k | 3.28M | 0 | 342.3 / 86.6k |
| 50 | **1,160.7** | **322.7** | **77.2k** | 3.28M | 0 | 374.6 / 94.4k |

- **Saved checkpoint = ep 50** (1,160.7).
- Interpretation: **RL is keeping the cloned rule behaviour.** Eval energy sits at 322.7–322.9, the efficient level, from the first eval, and nothing is dropped. Ep 50 has the **lowest eval CO2 of any run so far (77.2k)**, below shaped v1's best (77.8k at ep 225). For comparison, the from-scratch runs were still at 342–375 energy and 86–94k CO2 at these steps. So the warm start skips the whole slow phase that cost every earlier run 100–225 episodes. The eval queue-sum (~3.3M) matches what the rule itself produces: deferred work waiting for low-carbon hours, not hoarding, since nothing is dropped. With the untrained critic now warming up, the next few evals will show whether the gentle settings keep the policy stable.

## HAPPO BC fine-tune — 20:37 (Report #2)
- Progress: updates 120/488, timesteps 491,520 / 2,000,000 (25%), FPS ~282, ETA ~22:06
- Train avg episode reward: 921.7 at ep 120. The last 12 readings (ep 65–120) range from 857 to 1,106 and average **~999** (was ~1,082), so it is flat
- Net Energy 327.9 (318–330) · CO2 85,225 (69.5k–87.2k) · Tasks in Queue 904,174 (805k–933k) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | shaped v1 at same ep: Energy / CO2 |
|---|---|---|---|---|---|---|
| 75 | **1,234.1** | 323.2 | **76.2k** | 3.33M | 0 | 364.6 / 97.2k |
| 100 | 1,196.3 | 323.8 | 76.6k | 3.71M | 0 | 375.5 / 95.8k |

- **Saved checkpoint = ep 75** (1,234.1).
- Interpretation: **The fine-tune is stable and still holding the rule's behaviour.** Four evals in a row sit at energy 322.7–323.8 with nothing dropped, and eval CO2 has edged *down* each time (79.2k → 77.2k → **76.2k** → 76.6k), the lowest evals of any run. At the same steps shaped v1 was at 365–376 energy and 96–97k CO2. The only thing to watch is the eval queue-sum, which ticked up from ~3.3M to 3.71M at ep 100. That could be RL learning to defer a little more in high-carbon hours, which is fine if the work still gets done, or the start of the deferral creep seen before. Nothing is dropped, and the fixed-day check at ~40–60% will show how much work is left at the end.

## HAPPO BC fine-tune — 20:52 (Report #3)
- Progress: updates 190/488, timesteps 778,240 / 2,000,000 (39%), FPS ~295, ETA ~22:01
- Train avg episode reward: 1,086.4 at ep 190. The last 14 readings (ep 125–190) range from 857 to 1,284 and average **~1,073** (was ~999)
- Net Energy 323.3 (310–327) · CO2 74,123 (68.8k–84.9k) · Tasks in Queue 1,007,679 (834k–1.01M) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | shaped v1 at same ep: Energy / CO2 |
|---|---|---|---|---|---|---|
| 125 | 1,170.1 | 323.3 | 76.9k | 3.88M | 0 | 366.0 / 90.3k |
| 150 | 1,050.8 | 322.1 | 78.4k | 4.11M | 0 | 382.1 / 98.1k |
| 175 | 1,050.7 | 324.2 | 78.7k | 4.14M | 0 | 365.7 / 90.7k |

- **Saved checkpoint = still ep 75** (1,234.1; CO2 76.2k).
- Interpretation: Cooling is rock-steady (eval energy 322–324 in all seven evals) and nothing has ever been dropped, so RL is **not** losing the core of the cloned policy. But there's a slow drift on the timing side: the eval queue-sum has crept up every eval (3.28M → 3.71M → 3.88M → 4.11M → 4.14M), eval CO2 has edged back up from 76.2k to 78.7k, and eval reward is down from 1,234 to ~1,050. The policy is gradually deferring a bit more without gaining carbon. It's mild (still far better than any from-scratch run at these steps), and the best weights (ep 75) are saved. **A 5-day fixed check of the ep 75 checkpoint vs the clone is running now** to see whether the first 75 episodes of RL improved on the rule or just held it.

> **Interim fixed-day check (21:00): ep 75 checkpoint, 5 identical start days, fresh env**
>
> | Policy | CO2 vs do-nothing | CO2 total | Energy (MWh) | Queue left / Dropped |
> |---|---|---|---|---|
> | Do-nothing | — | 260.81M | 1,016.1 | 0 / 0 |
> | Carbon rule | −12.0% | 229.56M | 925.5 | 168 / 0 |
> | BC clone (start of fine-tune) | −12.0% | 229.60M | 925.4 | 182 / 0 |
> | **BC + RL fine-tune (ep 75)** | **−12.1%** | **229.24M** | 925.3 | 219 / 0 |
>
> **The 2% target is met on these 5 days, and RL slightly improved on the rule.** The fine-tuned checkpoint emits 0.14% less CO2 than the rule (−0.36M) and 0.16% less than its own starting clone, with the same energy and nothing dropped. It's a very small gain, within what one could call a tie, but it's the first RL policy in this project that **meets the −11.1% target and edges past the hand-written rule**. The final 10-day evaluation at the end of training is the official number.

## HAPPO BC fine-tune — 21:07 (Report #4)
- Progress: updates 250/488, timesteps 1,024,000 / 2,000,000 (51%), FPS ~289, ETA ~22:03
- Train avg episode reward: 1,019.3 at ep 250. The last 12 readings (ep 195–250) range from 888 to 1,241 and average **~1,067** (was ~1,073), so it is flat
- Net Energy 328.2 (311–328) · CO2 84,667 (68.4k–84.7k) · Tasks in Queue 1,016,783 (860k–1.05M) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | shaped v1 at same ep: Energy / CO2 |
|---|---|---|---|---|---|---|
| 200 | 1,114.3 | 321.5 | 77.4k | 4.23M | 0 | 354.5 / 89.6k |
| 225 | 957.7 | 321.4 | 79.8k | 4.31M | 0 | 323.8 / 77.8k |

- **Saved checkpoint = still ep 75** (1,234.1). It scored −12.1% on the 5-day fixed check, slightly better than the rule.
- Interpretation: Stable at the halfway point. Cooling holds at 321–324 in all nine evals and nothing has been dropped. The slow deferral creep continues (eval queue-sum 4.1–4.3M vs 3.3M early), and eval CO2 is wobbling at 77–80k without a new low since ep 75. RL is holding the cloned behaviour but isn't improving it further with these gentle settings. The ep 75 checkpoint, already at −12.1%, will most likely stay the best, unless a later eval beats 1,234.

## HAPPO BC fine-tune — 21:22 (Report #5)
- Progress: updates 320/488, timesteps 1,310,720 / 2,000,000 (66%), FPS ~295, ETA ~22:01
- Train avg episode reward: 989.6 at ep 320. The last 14 readings (ep 255–320) range from 957 to 1,193 and average **~1,073** (unchanged)
- Net Energy 327.3 (312–328) · CO2 85,216 (66.0k–85.5k) · Tasks in Queue 1,039,099 (901k–1.04M) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped |
|---|---|---|---|---|---|
| 250 | 941.5 | 322.2 | 80.1k | 4.25M | 0 |
| 275 | 1,048.8 | 322.2 | 78.5k | 4.24M | 0 |
| 300 | 1,173.5 | 321.7 | **76.5k** | 4.21M | 0 |

- **Saved checkpoint = still ep 75** (1,234.1).
- Interpretation: Steady on every count. Cooling has held at 321–324 in all 12 evals, nothing has been dropped, and the deferral creep has **stopped**: the eval queue-sum has been flat at ~4.2M for four evals. Eval CO2 is back down to 76.5k at ep 300, its second-best value, so the policy is moving around the cloned optimum rather than drifting away from it. With fine-tuning this gentle, RL is essentially **holding** the rule-level policy rather than finding big improvements. That's the expected outcome and fine for the target: the ep 75 checkpoint is already at −12.1%. About 40 minutes of training remain.

## HAPPO BC fine-tune — 21:37 (Report #6)
- Progress: updates 375/488, timesteps 1,536,000 / 2,000,000 (77%), FPS ~288, ETA ~22:04
- Train avg episode reward: 979.0 at ep 375. The last 11 readings (ep 325–375) range from 858 to 1,125 and average **~992** (was ~1,073), a slight dip
- Net Energy 323.0 (316–330) · CO2 73,675 (65.9k–87.2k) · Tasks in Queue 949,417 (941k–1.06M) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped |
|---|---|---|---|---|---|
| 325 | 1,163.2 | 322.5 | 76.7k | 4.27M | 0 |
| 350 | 1,020.9 | 322.8 | 78.7k | 4.34M | 0 |
| 375 | 950.2 | 321.4 | 79.7k | 4.30M | 0 |

- **Saved checkpoint = still ep 75** (1,234.1).
- Interpretation: Holding steady. Fifteen evals in a row have energy at 321–324, 0 dropped and queue-sum flat at ~4.2–4.3M. Eval CO2 swings between 76.5k and 80k depending on the random start days, with no trend in either direction. Unlike every from-scratch run, there is **no late over-deferral drift**. The ep 75 checkpoint remains the one to test. Training ends in ~27 minutes, then the official 10-day evaluation runs against the clone, the rule and all earlier HAPPO variants.

## HAPPO BC fine-tune — 21:52 (Report #7)
- Progress: updates 450/488, timesteps 1,843,200 / 2,000,000 (92%), FPS ~288, ETA ~22:03
- Train avg episode reward: 984.1 at ep 450. The last 15 readings (ep 380–450) range from 864 to 1,217 and average **~1,019**
- Net Energy 322.0 (317–329) · CO2 87,170 (61.4k–87.2k; 61.4k at ep 440 is the lowest training value of any run) · Tasks in Queue 1,062,090 (918k–1.11M) · Dropped 0
- New evals: ep 400 = 936.3 (Energy 321.3, CO2 80.2k, Queue-sum 4.29M, Dropped 0) · ep 425 = 1,029.4 (Energy 323.0, CO2 78.6k, Queue-sum 4.40M, Dropped 0)
- **Saved checkpoint = still ep 75** (1,234.1).
- Interpretation: Same steady state through the final stretch. All 17 evals have cooling at 321–324, nothing has ever been dropped, and the queue-sum is flat at ~4.3–4.4M. There's no late drift and no collapse: this is the most stable training run of the project. RL with gentle settings preserved the cloned rule for the full 2M steps but didn't move far beyond it. The ep 75 checkpoint stays the candidate for the official test. The 10-day evaluation starts when training finishes in ~10 minutes.

## HAPPO BC fine-tune — training finished (Report #8)
- **Finished at ~22:05** (488/488, 2,000,000 steps, ~1h57m at ~290 FPS)
- Final evals: ep 450 = 986.9 · ep 475 = 961.7 (Energy 323.3, CO2 79.7k, Queue-sum 4.45M, Dropped 0)
- Last training readings: ep 480 = 936.8, ep 485 = 987.2 · Net Energy 322.1 · CO2 64,318 · Dropped 0

### Training summary
| Metric | BC fine-tune | shaped v1 (best from-scratch RL) |
|---|---|---|
| Best checkpoint | **ep 75** (eval 1,234.1; energy 323.2; CO2 **76.2k**) | ep 225 (eval 1,637.3*; energy 323.8; CO2 77.8k) |
| Eval energy, whole run | **321–324 in all 19 evals** | 342–382 until ep 225, then 320–329 |
| Episodes before efficient cooling | **0** (cloned) | ~225 |
| Lowest eval CO2 | **76.2k** (ep 75) | 77.8k (ep 225) |
| Tasks dropped, whole run | 0 | 0 |
| Late drift | none (queue-sum flat at 4.2–4.45M from ep 150) | none after ep 225 |
| 5-day fixed check of best checkpoint | **−12.1%** | −9.9% |

\*different reward scale; rewards are not comparable across runs.

- Interpretation: The warm start removed the slow, unstable early phase that every from-scratch run went through, and gentle RL then **kept** the cloned behaviour for the full 2M steps, the most stable run of the project. RL improved on the clone only slightly (best eval CO2 76.2k at ep 75; the 5-day check gave −12.1% vs the clone's and rule's −12.0%) and didn't move further after that. Chart data for all 8 runs was refreshed (`results/run_metrics/`). **10-day fixed evaluation started at 22:07**, comparing the fine-tune, the clone, the rule, shaped v1/v2 and the old HAPPO.

---

## Final result: 10-day fixed evaluation (California, July)

`eval_fixed_days.py --rule`: 10 identical start days, fresh env per episode, deterministic best checkpoints. Raw data: `results/fixed_day_eval_ca_happo_bc_finetune.txt` / `.csv`.

| Policy | CO2 vs do-nothing | Per-day range | Days beating the rule | Energy (MWh) | Queue left / Dropped |
|---|---|---|---|---|---|
| Do-nothing | — | — | — | 1,016.3 | 0 / 0 |
| **HAPPO, BC warm start + RL fine-tune (ep 75)** | **−12.2%** | **−11.7% to −12.5%** | **10 / 10** | 925.5 | 219 / 0 |
| Carbon rule (hand-written) | −12.1% | −11.6% to −12.4% | — | 925.6 | 171 / 0 |
| HAPPO, BC clone only (no RL) | −12.0% | −11.6% to −12.4% | 4 / 10 | 925.6 | 180 / 0 |
| HAPPO shaped v1 (from scratch) | −9.9% | −9.8% to −10.1% | 0 / 10 | 925.0 | 224 / 0 |
| Old HAPPO, default reward | −9.1% | −9.0% to −9.2% | 0 / 10 | 923.9 | 0 / 0 |
| HAPPO shaped v2 (from scratch) | −8.9% | −8.8% to −9.0% | 0 / 10 | 933.4 | 93 / 0 |

**Deterministic action mix (2 fixed days)**

| Agent | Fine-tuned | Clone | Rule |
|---|---|---|---|
| Load shifting (defer / nothing / run queue) | 44.0% / 11.8% / 44.3% | 38.9% / 20.6% / 40.5% | 40.6% / 18.8% / 40.6% |
| Cooling (action 0 = efficient setpoint) | 100% | 100% | 100% |
| Battery (charge / discharge / idle) | **41.2% / 40.8% / 18.0%** | 40.0% / 41.0% / 19.0% | 40.6% / 40.6% / 18.8% |

### Success criteria
| # | Criterion | Result | Verdict |
|---|---|---|---|
| 1 | CO2 ≤ −11.1% vs do-nothing | **−12.2%** (3.1 points better than old HAPPO) | **MET** ✅ |
| 2 | 0 dropped, small queue left | 0 dropped, 219 tasks left (rule 171) | **MET** ✅ |
| 3 | Match or beat the carbon rule | **−12.2% vs −12.1%, better on all 10 days** | **MET** ✅ |

### Conclusions
1. **The 2% target is met, and RL beats the hand-written rule.** The fine-tuned HAPPO cuts CO2 by **12.2%** vs do-nothing: 3.1 points more than the original HAPPO (−9.1%) and 2.3 more than the best from-scratch RL (shaped v1, −9.9%). It emits less CO2 than the carbon rule on **every one of the 10 days**. The margin is small (0.15% of total CO2), but it's consistent, with the same energy and 0 dropped tasks.
2. **The battery finally works.** It charges ~41% of the time, discharges ~41% and idles 18%. That is the rule's pattern, learned through cloning and kept through RL, against ~99–100% idle in every from-scratch run.
3. **What RL added on top of the clone:** the clone alone ties the rule (−12.0%, better on only 4/10 days). Fine-tuning made the load-shifting agent a little more decisive (44% defer / 44% run, against the clone's 39% / 41%, with "do nothing" down from 21% to 12%), which turned the tie into a consistent win. The improvement is modest: gentle RL refined the rule rather than finding a new strategy.
4. **Why the from-scratch runs stalled at −9%:** (a) HARL's default `EP` critic learns only from agent 0's (load-shifting) reward, so the battery's own signal barely reached training; (b) battery arbitrage needs charging now for a pay-off hours later, which plain PPO didn't discover in 2M steps; (c) the three agents learning at the same time slowed the cooling agent. Warm-starting from the rule plus a team reward (`individual_reward_weight 1/3`) removes all three problems.
5. **Caveats:** one seed, one month (July), California only. The best checkpoint came early (ep 75), and the rest of the run held steady rather than improving. For the report, state this as "RL fine-tuning matched and slightly improved on an expert heuristic", not as RL discovering the strategy on its own.

### Suggested follow-ups (for the research comparison)
- Repeat with 2–3 seeds to put an error bar on the +0.1-point margin over the rule
- Run the same pipeline (BC + team-reward fine-tune) for **MAPPO** and for **Arizona** so the HAPPO-vs-MAPPO and CA-vs-AZ comparisons use the best method
- Try a slightly less gentle fine-tune (actor lr 1e-4) to see whether RL can move further beyond the rule
