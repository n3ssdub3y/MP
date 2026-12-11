# HAPPO with shaped reward v2: training progress log (California)

**Goal:** CO2 ≤ **−11.1%** vs do-nothing. Results so far: old/CO2-reward HAPPO −9.1%, shaped v1 −9.9%, carbon rule −12.0%.

**Why v2:** shaped v1 (`training_progress_log_shaped.md`) taught the load-shifting agent carbon-aware timing (+0.8 points) but left two problems:
- the **battery stayed idle 99% of the time**, though battery timing alone is worth ~2.2%
- the **cooling agent took until ep 225** to find the efficient setpoint, because its reward also carried the battery's noise

**v2 rewards** (`utils/reward_creator.py`), checked on a full episode (see the 04:05 note in the v1 log):
- `shaped2_dc_reward`: cooling agent scored on CO2 **with the battery removed** (a clean signal for the setpoint)
- `shaped2_bat_reward`: `10 × (−ci_dev × battery energy moved − 0.05 × |energy moved|)`, i.e. arbitrage credit minus a round-trip-loss cost
- `shaped2_ls_reward`: credit only when deferred work is **run** in a low-carbon hour (3× weight), small queue penalty, plus the overdue/age penalties
- `--individual_reward_weight 1.0`: each agent's reward is its own (no 10% mixing of the others' rewards)

| Policy (per-step reward) | load-shift | cooling | battery |
|---|---|---|---|
| do-nothing | +0.300 | −0.268 | 0.000 |
| earlier agents' constant policy | +0.300 | +0.209 | 0.000 |
| inefficient cooling (DC action 2) | +0.300 | −0.872 | 0.000 |
| **carbon rule** | **+0.378** | **+0.250** | **+0.173** |
| always defer | −0.674 | +0.218 | 0.000 |
| rule run backwards | +0.047 | +0.161 | −0.300 |

**Setup:** HAPPO, CA, 2,000,000 steps, seed 1, same hyperparameters as all earlier CA runs (lr 3e-4, clip 0.25, entropy 0.01, 1 mini-batch, `[16,16,16]`, orthogonal init, 5-episode evals every 25 episodes) plus `--ls_reward shaped2_ls_reward --dc_reward shaped2_dc_reward --bat_reward shaped2_bat_reward --individual_reward_weight 1.0`.
- Run dir: `results/sustaindc/ca/happo/happo_shaped2_ca/seed-00001-2026-11-26-05-33-49` (started 05:33)
- Terminal tab: c4, "CA HAPPO shaped-v2 training"
- Chart data: `results/run_metrics/ca_happo_shaped_v2/` (train.csv, eval.csv, info.json), refreshed with `python export_run_metrics.py ca_happo_shaped_v2`

**Success criteria (`eval_fixed_days.py --rule`, 10 fixed days, at the end):**
1. CO2 ≤ −11.1% vs do-nothing
2. 0 tasks dropped and a small queue left at the end
3. Match or beat the carbon rule (−12.0%)

**Early signals to watch:** eval energy falling toward ~320 by ep 100–150 (v1 took until ep 225); eval queue-sum (a running sum over the episode) not growing; eval CO2 below ~78k. Rewards use the v2 scale and are not comparable with other logs; CO2, energy, water, queue and dropped are.

---

## HAPPO shaped-v2 — 05:34 (baseline)
- Progress: updates 5/488, timesteps 20,480 / 2,000,000 (1%), FPS ~351
- Train avg episode reward: 73.9 · Avg step reward: 0.253
- Net Energy 351.602 · CO2 94,121 · Water 5,143,413
- Tasks in Queue 427,101 · Dropped 0
- No eval yet (first at ep 25)

## HAPPO shaped-v2 — 05:55 (Report #1)
- Progress: updates 90/488, timesteps 368,640 / 2,000,000 (18%), FPS ~300, ETA ~07:26
- Train avg episode reward: 271.0 at ep 90. The readings from ep 50 to 90 range from 146 to 271 and average **~200**
- Avg step reward: 0.344 (0.34–0.37)
- Net Energy 350.675 (355–367 over ep 30–85) · CO2 97,463 (range 77.7k–100.5k) · Water 5,171,083
- Tasks in Queue 298,364 (150k–320k) · Dropped 0
- Evals (queue = running sum over the episode):

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | v1 at same ep: Energy / CO2 / Queue-sum |
|---|---|---|---|---|---|---|
| 25 | -78.8 | 385.0 | 96.1k | **80k** | 0 | 342.3 / 86.6k / 1.80M |
| 50 | **478.5** | **344.1** | **85.9k** | **97k** | 0 | 374.6 / 94.4k / 1.81M |
| 75 | -65.5 | 382.2 | 95.9k | **317k** | 0 | 364.6 / 97.2k / 2.66M |

- **Saved checkpoint = ep 50** (478.5).
- Interpretation: **The load-shifting fix is clearly working.** The eval queue-sum is 80–317k against v1's 1.8–2.7M at the same points (**~10× less waiting work**), with nothing dropped. Paying only when deferred work is actually run has removed the urge to hoard. **The cooling agent hasn't found the efficient setpoint yet:** eval energy is still 344–385 and training energy 350–367, the same as v1 at this stage. v1 needed until ep 225, so this isn't a failure yet. The ep 100–150 evals will show whether the battery-free cooling reward makes it learn sooner. Ep 50 (energy 344, CO2 85.9k) was already better than any v1 eval before ep 225.
- Chart-data note: in `results/run_metrics/*/train.csv` the training-reward column is now named `train_avg_episode_reward`. HARL logs the episode reward under the `train/average_step_rewards` tag, so the old name was misleading. All runs were re-exported.

## HAPPO shaped-v2 — 06:10 (Report #2)
- Progress: updates 150/488, timesteps 614,400 / 2,000,000 (31%), FPS ~300, ETA ~07:27
- Train avg episode reward: -23.0 at ep 150. The last 12 readings (ep 95–150) range from -36 to 275 and average **~117** (was ~200), so it is falling
- Net Energy 365.9 (**361–378, not falling**) · CO2 85,092 (range 79.7k–102.0k) · Tasks in Queue 151,273 (150k–335k) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | v1 at same ep: Energy / CO2 / Queue-sum |
|---|---|---|---|---|---|---|
| 100 | 257.4 | 366.3 | 90.8k | 185k | 0 | 375.5 / 95.8k / 4.32M |
| 125 | -330.4 | **393.6** | 102.1k | 361k | 0 | 366.0 / 90.3k / 2.67M |
| 150 | -260.5 | **394.7** | 100.2k | 422k | 0 | 382.1 / 98.1k / 3.66M |

- **Saved checkpoint = still ep 50** (478.5; Energy 344.1, CO2 85.9k).
- Interpretation: **Warning: the cooling agent is moving the wrong way.** Eval energy rose to ~394 kWh/step. That is ~12% above doing nothing (~353) and about what "always DC action 2" (the wasteful setpoint) produces, which the v2 cooling reward scores at −0.87 per step, its worst possible value. Eval CO2 (100–102k) is now worse than do-nothing (89.6k). That should not be what the reward teaches, so the most likely explanation is that the cooling agent's stochastic policy is still exploring heavily and the deterministic eval happens to land on the wasteful action. v1 showed the same high-energy phase until ep 225 before snapping to the efficient setpoint. **Load shifting stays healthy:** the queue-sum is 185–422k against v1's 2.7–4.3M (still ~10× less), with nothing ever dropped. The formal check is the **ep 200 eval (~06:25)**: if eval energy is still above 345 there, v2 is failing on the same cooling problem as v1, and the imitation warm-start becomes the recommendation.

## HAPPO shaped-v2 — 06:25 (Report #3): ep 200 check FAILED
- Progress: updates 215/488, timesteps 880,640 / 2,000,000 (44%), FPS ~300, ETA ~07:25
- Train avg episode reward: 267.5 at ep 215. The last 12 readings (ep 155–215) range from 21 to 312 and average **~174** (was ~117), recovering
- Avg step reward: 0.421
- Net Energy 362.7 (361–376, still not falling) · CO2 80,700 · Tasks in Queue 203,924 · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | v1 at same ep: Energy / CO2 / Queue-sum |
|---|---|---|---|---|---|---|
| 175 | 12.2 | 381.7 | 95.9k | 762k | 0 | 365.7 / 90.7k / 3.44M |
| 200 | 100.9 | **365.8** | 93.9k | 428k | 0 | 354.5 / 89.6k / 3.44M |

- **Saved checkpoint = still ep 50.**

**ep 200 check (from the run header):**

| Criterion | Limit | ep 200 | Result |
|---|---|---|---|
| Eval energy | ≤ 345 | 365.8 | ❌ |
| Eval queue-sum | not > 3M and rising | 428k | ✅ |

- Interpretation: **v2 is failing on the same cooling problem as v1.** At ep 200 the cooling agent still hasn't found the efficient setpoint: eval energy 366 is still above doing nothing (~353), and eval CO2 (94k) is still worse than do-nothing. Giving the cooling agent a battery-free reward did **not** make it learn faster. If anything it's a little behind v1, which was at 354.5 at ep 200 and snapped to ~323 at ep 225. Two things *are* better than v1: load shifting never hoards (queue-sum ~0.4–0.8M vs v1's 3.4M) and training reward is recovering. So the run is **not stopped**. It may still find the setpoint late, as v1 did. But on the evidence of four runs, cooling is learned slowly and unreliably whenever the battery and load-shifting agents are also learning.
- **Recommendation: imitation warm-start.** Initialise the cooling agent at the setpoint every run converges to (DC action 0) and the battery agent at the carbon rule's charge/discharge pattern (by behaviour-cloning the rule for a short while), then fine-tune all three with the v2 rewards. That skips the slow setpoint search and starts the battery where the 2.2% is, so RL only has to improve on the rule instead of rediscovering it.

## HAPPO shaped-v2 — 06:40 (Report #4)
- Progress: updates 275/488, timesteps 1,126,400 / 2,000,000 (56%), FPS ~300, ETA ~07:30
- Train avg episode reward: 283.3 at ep 275. The last 12 readings (ep 220–275) range from 143 to 389 and average **~264** (was ~174), still recovering
- Net Energy 357.9 (350–372) · CO2 95,589 (80.6k–101.1k) · Tasks in Queue 235,269 (129k–245k) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | v1 at same ep: Energy / CO2 |
|---|---|---|---|---|---|---|
| 225 | 244.2 | 349.9 | 92.0k | 612k | 0 | 323.8 / 77.8k |
| 250 | 297.5 | 353.9 | 91.0k | 439k | 0 | 322.9 / 83.6k |

- **Saved checkpoint = still ep 50** (478.5; Energy 344.1, CO2 85.9k).
- Interpretation: Eval energy is creeping down (395 → 366 → 350 → 354) and is now about level with doing nothing (~353), but nowhere near the ~320 the efficient setpoint gives. At the same point v1 had already snapped to ~323. Eval CO2 (91–92k) is still slightly worse than doing nothing (89.6k). Load shifting stays clean (queue-sum 0.4–0.6M, 0 dropped). **v2 is now clearly behind v1 on the part that matters most (cooling), and still ahead on queue discipline.** Nothing has beaten the ep 50 checkpoint, and that checkpoint isn't good either (energy 344). Unless cooling clicks in the remaining ~44%, v2's final number will probably land *below* v1's −9.9%. The imitation warm-start remains the recommended next step.

## HAPPO shaped-v2 — 06:55 (Report #5)
- Progress: updates 330/488, timesteps 1,351,680 / 2,000,000 (68%), FPS ~300, ETA ~07:31
- Train avg episode reward: 432.1 at ep 330. The last 11 readings (ep 280–330) range from 157 to 520 and average **~332** (was ~264), the best window of the run
- Net Energy 357.1 (355–367) · CO2 75,735 (75.7k–96.3k) · Tasks in Queue 438,802 (rose to 590k at ep 320) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | v1 at same ep: Energy / CO2 |
|---|---|---|---|---|---|---|
| 275 | 297.6 | 358.4 | 91.1k | 715k | 0 | 322.9 / 81.2k |
| 300 | 409.2 | 353.6 | 88.6k | 956k | 0 | 322.8 / 81.7k |
| 325 | **498.6** | 357.5 | **87.7k** | **3.38M** | 0 | 321.1 / 83.8k |

- **Saved checkpoint = ep 325** (498.6), replacing ep 50.
- Interpretation: Eval reward is improving steadily (298 → 409 → 499), and eval CO2 is finally below do-nothing (87.7k vs 89.6k). But eval energy is stuck at ~354–358, about the do-nothing level, so **the cooling agent still hasn't found the efficient setpoint** that v1 and every earlier run reached (~321–323). The CO2 that is being saved comes from timing: load shifting and possibly the battery. That's the part v2 was built for, but without the ~9% cooling saving underneath it the total will be small. A new concern: the eval queue-sum jumped from ~0.96M to **3.38M** at ep 325, the first sign of v1-style deferral in this run (still 0 dropped). The new saved checkpoint comes from that eval. **Expectation for the final 10-day test:** v2 will probably land well short of v1's −9.9%, possibly even short of the old agents' −9.1%, unless cooling clicks in the last ~32%.

## HAPPO shaped-v2 — 07:10 (Report #6)
- Progress: updates 400/488, timesteps 1,638,400 / 2,000,000 (82%), FPS ~300, ETA ~07:32
- Train avg episode reward: 299.9 at ep 400. The last 14 readings (ep 335–400) range from 202 to 492 and average **~346** (was ~332), flat at the run's best level
- Net Energy 358.7 (346–365) · CO2 82,750 (79.3k–98.1k) · Tasks in Queue 295,353 (290k–580k) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | v1 at same ep: Energy / CO2 |
|---|---|---|---|---|---|---|
| 350 | **511.1** | 358.4 | 87.4k | 1.15M | 0 | 323.0 / 79.3k |
| 375 | -130.3 | **385.2** | 98.1k | 0.93M | 0 | 322.7 / 80.4k |

- **Saved checkpoint = ep 350** (511.1; Energy 358.4, CO2 87.4k).
- Interpretation: v2 has plateaued without ever learning the efficient cooling setpoint. Eval energy has stayed at ~354–358 for six evals and spiked to 385 at ep 375, while v1 has held ~321–323 since ep 225. The ep 325 queue-sum spike (3.38M) didn't last (1.15M, 0.93M), and nothing has ever been dropped, so load shifting stays well behaved. The best checkpoint (ep 350) has eval CO2 of 87.4k, only ~2.5% below do-nothing on those 5 random days. **The final 10-day test is very likely to put v2 below v1 (−9.9%) and below the old agents (−9.1%)**, because the cooling saving that every earlier run banked is missing here. The 10-day evaluation starts at the next report, after training ends.

## HAPPO shaped-v2 — 07:25 (Report #7): cooling finally learned
- Progress: updates 460/488, timesteps 1,884,160 / 2,000,000 (94%), FPS ~282, ETA ~07:33
- Train avg episode reward: 365.0 at ep 460. The readings from ep 405 to 450 range from 196 to 530 and average **~374**, the best of the run
- Net Energy 356.1 (348–362) · CO2 83,586 · Tasks in Queue 479,520 (283k–574k) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped |
|---|---|---|---|---|---|
| 400 | 397.8 | 360.3 | 89.5k | 0.84M | 0 |
| 425 | **769.0** | **324.0** | **82.7k** | 1.32M | 0 |
| 450 | 758.5 | **320.5** | 83.0k | 1.99M | 0 |

- **Saved checkpoint = ep 425** (769.0), replacing ep 350.
- Interpretation: **The cooling agent found the efficient setpoint at last.** Eval energy dropped from ~358 to 324 at ep 425 and to 320.5 at ep 450, the level every earlier run settled at. Eval reward jumped to ~760, by far the run's best. This is the same late "snap" v1 showed, but at ep 425 instead of ep 225. With only ~60 episodes left, the timing agents have little time to adapt to it. Eval CO2 is 82.7–83.0k, comparable to v1's evals after its snap (79–84k). One thing to watch: the eval queue-sum has grown with each eval (0.84M → 1.32M → 1.99M, still 0 dropped), the deferral creep seen in v1. The decisive test is the 10-day fixed evaluation of the ep 425 checkpoint, which starts after training ends in ~8 minutes. With the setpoint learned, v2 now has a real chance of matching or beating v1's −9.9%.

## HAPPO shaped-v2 — training finished (Report #8)
- **Finished at ~07:35** (488/488, 2,000,000 steps, ~2h at ~295 FPS)
- Final eval: ep 475 = 314.0 (Energy **362.2**, CO2 91.4k, Queue-sum 2.55M, Dropped 0). Cooling slipped back off the efficient setpoint after ep 450
- Last training readings: ep 480 = 223.1, ep 485 = 420.7 · Net Energy 358.6 · CO2 83,094 · Queue 524,772 · Dropped 0

### Training summary (v2 vs v1)
| Metric | v1 | v2 |
|---|---|---|
| Best checkpoint | ep 225 (eval 1,637; energy 323.8; CO2 77.8k) | **ep 425** (eval 769; energy 324.0; CO2 82.7k) |
| Efficient cooling setpoint found | ep 225 and held to the end | ep 425; lost again by ep 475 |
| Peak eval queue-sum | 4.32M | 2.55M (≤1M for most of the run) |
| Tasks dropped, whole run | 0 | 0 |
| Final eval energy | 328.6 | 362.2 |

- Interpretation: v2's fixes did what they were meant to for load shifting: the queue stayed much smaller for most of the run, and nothing was ever dropped. But they **made cooling worse, not better**. The efficient setpoint came 200 episodes later than in v1 and didn't hold. The saved ep 425 checkpoint is from the short window when cooling was right. Chart data for all runs was refreshed (`results/run_metrics/`). The **10-day fixed evaluation started at 07:40**, comparing the carbon rule, v2, v1, CO2-reward HAPPO and old HAPPO.

---

## Final result: 10-day fixed evaluation (California, July)

`eval_fixed_days.py --rule`: 10 identical start days, fresh env per episode, deterministic best checkpoints. Raw data: `results/fixed_day_eval_ca_happo_shaped_v2.txt` / `.csv`.

| Policy | CO2 vs do-nothing | Per-day range | Energy (MWh) | Queue left (mean) / Dropped |
|---|---|---|---|---|
| Do-nothing | — | — | 1,016.3 | 0 / 0 |
| **Carbon rule** (hand-written) | **−12.1%** | −11.6% to −12.4% | 925.7 | 171 / 0 |
| HAPPO shaped **v1** (ep 225) | **−9.9%** | −9.8% to −10.0% | 925.0 | 224 / 0 |
| HAPPO CO2 reward (ep 275) | −9.1% | −9.0% to −9.2% | 923.9 | 0 / 0 |
| Old HAPPO, default reward (ep 200) | −9.1% | −9.0% to −9.2% | 923.9 | 0 / 0 |
| **HAPPO shaped v2 (ep 425)** | **−8.9%** | −8.8% to −9.0% | 933.4 | 93 / 0 |

**v2's deterministic action mix (2 fixed days):**

| Agent | v2 | v1 |
|---|---|---|
| Load shifting | 33% defer · 31% do nothing · 36% run queue | 46% defer · 54% run queue |
| Cooling | **88% action 0** · 9% hold · 3% action 2 | 99% action 0 |
| Battery | **100% idle** | 99% idle |

### Success criteria
| # | Criterion | Result | Verdict |
|---|---|---|---|
| 1 | CO2 ≤ −11.1% vs do-nothing | −8.9% | **NOT MET** |
| 2 | 0 dropped, small queue left | 0 dropped, 93 tasks left | **MET** |
| 3 | Match or beat the carbon rule | 3.2 points short | **NOT MET** |

### Conclusions
1. **v2 is the weakest RL agent of the four.** −8.9% is slightly *below* the old agents' −9.1% and a full point below v1's −9.9%, consistently on all 10 days (its range doesn't overlap v1's).
2. **Why:** the cooling agent is less committed. It picks the efficient action 88% of the time instead of ~99%, so energy is 933 MWh against v1's 925. Load shifting is active but less decisive (a third of steps do nothing). The battery is still **completely idle**, so the change aimed at the battery (its own reward plus a loss cost) didn't get it to act at all.
3. **What v2 did improve:** queue discipline. Its peak eval queue-sum was 2.55M vs v1's 4.32M, and only 93 tasks are left at the end vs 224. Nothing was dropped in any run.
4. **The overall picture after four reward designs:** (a) every RL agent reliably learns the cooling setpoint, which is worth ~9% and is what the old agents already had; (b) a shaped, timing-aware load-shifting reward adds ~0.8 points (v1); (c) **no reward design so far got the battery to act**, and the battery holds most of the remaining ~2 points; (d) changes that help one agent can slow another, because the three agents learn at the same time from shared state.
5. **Best result to report: shaped v1, −9.9% CO2**, beating the old agents on all 10 days with 0 tasks dropped. The carbon rule (−12.1%) marks what is reachable.

### Recommended next step
**Imitation warm-start.** Behaviour-clone all three agents on the carbon rule (DC action 0, rule load-shifting and rule battery timing), then fine-tune with the v1 rewards. That starts training at −12% instead of asking RL to discover battery arbitrage from scratch, which four runs show it doesn't do in 2M steps.
