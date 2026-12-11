# HAPPO with a shaped arbitrage reward: training progress log (California)

**Goal:** reach CO2 ≤ **−11.1%** vs do-nothing (≥2 points better than every agent so far, which all sit at −9.1%). The hand-written carbon rule reaches −12.0%, so the headroom exists.

**What changed vs the CO2-reward run (`training_progress_log_co2.md`):** that run rewarded raw CO2, but charging the battery or running deferred work costs CO2 *now* and only pays off hours later, so the agents never learned it. This run credits the battery and load-shifting agents **at the moment they move energy**:
- `shaped_bat_reward` = `−10 × (CI_now − CI_mean_±12h)/CI_mean × (battery energy / DC energy)`, plus the team CO2 signal with the battery's own charge/discharge removed
- `shaped_ls_reward` = `−10 × (CI_now − CI_mean_±12h)/CI_mean × (workload shifted)`, plus the default overdue-task and task-age penalties. There is no raw CO2 term, so deferring is no longer rewarded just for lowering CO2 right now
- The DC agent keeps `co2_dc_reward`

This is exact CO2 accounting: moving energy E from hour a to hour b saves E·(CI_a − CI_b) = E·(CI_a − mean) − E·(CI_b − mean), so each half can be credited when it happens. Battery round-trip losses are not charged in the arbitrage term.

**Reward sanity check (1 full episode, per-step reward for the battery agent):** do-nothing −0.27 · current agents' constant policy +0.21 · rule battery-only +0.45 · full carbon rule **+0.49** · the rule run backwards −0.07. The rule now clearly outscores what the agents had learned, which the old rewards did not do.

**Setup:** HAPPO, CA, 2,000,000 steps, seed 1, same hyperparameters as `happo_2M_matched` / `happo_co2_ca`, plus `--ls_reward shaped_ls_reward --dc_reward co2_dc_reward --bat_reward shaped_bat_reward` (arb_reward_scale 10).
- Run dir: `results/sustaindc/ca/happo/happo_shaped_ca/seed-00001-2026-11-26-03-14-17` (started 03:14)
- Terminal tab: "CA HAPPO shaped-reward training"

**Success criteria (`eval_fixed_days.py --rule`, 10 fixed days, at the end):**
1. CO2 ≤ −11.1% vs do-nothing
2. 0 tasks dropped and a small queue left at the end
3. Match or beat the carbon rule (−12.0%)

**Reading these reports:** rewards use the shaped scale and are **not comparable** with any earlier log. Train/eval CO2, energy and queue *are* comparable. The behaviour to look for is **eval CO2 falling below ~78k** (every earlier run stayed at 79–85k), and the battery actually cycling.

---

## HAPPO shaped — 03:24 (Report #1)
- Progress: updates 50/488, timesteps 204,800 / 2,000,000 (10%), FPS ~352 (438 before evals started), ETA ~05:05
- Train avg episode reward: 270.7 at ep 50. The readings from ep 20 to 50 range from -23 to 330 and average **~217**
- Avg step reward: 0.309 (very steady, 0.29–0.31)
- Net Energy 352.964 · CO2 93,638 (range 73.5k–99.9k) · Water 5,079,024
- Tasks in Queue 165,092 (112k–230k throughout) · Dropped 0
- Eval: ep 25 = 681.4 (Queue **1.80M**, Dropped **0**, CO2 86.6k, Energy 342.3), weights saved. **Saved checkpoint = ep 25**, an early, unfinished policy
- Interpretation: **The early phase looks very different from every earlier run, and that's expected from the new reward.**
  - *Load shifting is better behaved.* The training queue never went through the usual "defer everything" climb to 1.5–2M; it has stayed at 110–230k from the start. The first eval queued 1.8M with **0 dropped**, against 13.5M queued and ~9.5k dropped at the same point in the CO2-reward run and both old CA runs. Removing the raw CO2 term from the load-shifting reward took away the pull to defer.
  - *Energy and CO2 are higher, for now.* Training energy is ~353–362 against ~320–345 in the earlier runs at this stage, and eval energy is 342 against ~320. The likely reasons are that the battery is actively cycling, and charging adds energy with round-trip losses, and that the cooling agent hasn't yet settled on the best setpoint (DC action 0), which every earlier run found by ~ep 100.
  - The thing to watch next is whether energy comes back down to ~320 (cooling learned) while the battery keeps cycling. That combination is what would push eval CO2 below ~78k.

## HAPPO shaped — 03:39 (Report #2)
- Progress: updates 115/488, timesteps 471,040 / 2,000,000 (24%), FPS ~320, ETA ~05:00
- Train avg episode reward: -515.7 at ep 115. The last 11 readings (ep 65–115) range from -516 to 190 and average **~-3** (was ~217), so it is falling
- Avg step reward: 0.340 (0.31–0.35, flat)
- Net Energy 367.614 (**355–368, not falling**; the earlier runs were at ~320 by this point) · CO2 98,057 (range 81.2k–100.3k) · Water 5,231,009
- Tasks in Queue 416,837 (was 165k, **rising steadily**: 230k → 350k → 452k → 468k → 417k) · Dropped 0
- New evals:
  - ep 50 = -168.7 (Queue 1.81M, Dropped 0, CO2 94.4k, Energy 374.6)
  - ep 75 = -464.2 (Queue 2.66M, Dropped 0, CO2 97.2k, Energy 364.6)
  - ep 100 = -339.8 (Queue **4.32M**, Dropped 0, CO2 95.8k, Energy **375.5**)
- **Saved checkpoint = still ep 25** (681.4). No later eval has beaten it.
- Interpretation: **This run is heading the wrong way so far.** Three warning signs:
  1. **Energy is above doing nothing.** Eval energy of 365–376 kWh per step is higher than the do-nothing average of ~353, and well above the ~320 the earlier runs had settled at by ep 100. Eval CO2 (94–97k) is also worse than do-nothing (~89.6k). The cooling agent has not found the efficient setpoint (DC action 0) that every earlier run found by ep 100. A likely cause is that its CO2 reward now also carries the battery's and load shifter's noisy effects, so its own signal is drowned out. Battery round-trip losses add a little on top.
  2. **The load-shifting agent is drifting into hoarding through the arbitrage term.** It is paid immediately for deferring in high-carbon hours, but processing capacity (90% cap) limits how fast the backlog can be run off later. So the eval queue keeps growing (1.8M → 2.7M → 4.3M), even though nothing has been dropped yet.
  3. Eval reward has gone negative and no checkpoint after ep 25 has been saved.
- It is still early (24%). The earlier runs also looked poor before their turning point around ep 100–125, but none had energy *above* do-nothing at ep 100. **Decision point:** if eval energy is still above ~340 at the ep 150 eval (~03:55), this reward needs adjusting before it's worth finishing. Candidate fixes: give the cooling agent its own CO2 term without the battery/load effects, charge battery round-trip losses, and halve the load-shifting arbitrage weight or offset it with a penalty for queue growth.

## HAPPO shaped — 03:54 (Report #3)
- Progress: updates 175/488, timesteps 716,800 / 2,000,000 (36%), FPS ~320, ETA ~05:00
- Train avg episode reward: 294.5 at ep 175
- Net Energy 370.0 (**361–374 throughout this window**; earlier runs ~320) · CO2 83,931 (range 80.1k–101.9k)
- Tasks in Queue 640,336 (was 417k; **peaked at 703k at ep 160**, still climbing overall) · Dropped 0
- New evals:
  - ep 125 = 328.4 (Queue 2.67M, Dropped 0, CO2 90.3k, Energy 366.0)
  - ep 150 = -562.5 (Queue 3.66M, Dropped 0, CO2 98.1k, Energy **382.1**)
  - ep 175 = 249.0 (Queue 3.44M, Dropped 0, CO2 90.7k, Energy 365.7)
- **Saved checkpoint = still ep 25.** Nothing since has beaten it.
- Interpretation: **The ep 150 decision point has failed.** Eval energy was 382 (threshold 340), and ep 175 is no better (366). Halfway through the period in which every earlier run found the efficient cooling setpoint, this run is still **using more energy than doing nothing** (~353) and emitting more CO2 than doing nothing (eval 90–98k vs ~89.6k). The eval queue is stuck at 2.7–3.7M. Nothing is dropped, but a large share of work is perpetually deferred. The training-policy queue (~600–700k) is 4–6× the earlier runs'. The shaped reward has broken the part that already worked (cooling) and introduced a new hoarding route (arbitrage credit for deferring). **Recommendation: stop this run now** and spend the remaining ~65 minutes of GPU time on a corrected version:
  1. **Cooling agent:** give it back a clean signal, scoring CO2 *without* the battery and load-shifting effects, so it can find DC action 0 again.
  2. **Load shifting:** credit deferral only when the work is later run in a lower-carbon hour (pay on processing, not on deferring), or add an explicit cost for queue growth.
  3. **Battery:** charge round-trip losses so pointless cycling isn't free.
  4. Alternatively, skip reward redesign and **warm-start from the carbon rule** (imitation, then RL), which guarantees starting at −12%.

> **Decision (04:05): one more chance, then automatic restart.** The run continues until the **ep 225 eval (~04:10)**. It is stopped automatically and replaced if that eval is **not better than ep 175** (Energy 365.7, CO2 90.7k, Queue 3.44M) on the key signs, specifically if **any** of these holds at ep 225:
> - eval energy > 345 kWh/step (still well above the ~320 the cooling agent should reach)
> - eval CO2 > 89.6k (worse than doing nothing)
> - eval queue ≥ 3.44M (hoarding not easing)
>
> **Replacement ready (v2 rewards, checked):** `shaped2_dc_reward` scores the cooling agent on CO2 with the battery removed. `shaped2_bat_reward` gives arbitrage credit minus a round-trip-loss cost. `shaped2_ls_reward` pays only when deferred work is *run* in a low-carbon hour (3× weight), with a small queue penalty plus the overdue/age penalties. `individual_reward_weight 1.0` keeps each agent's credit its own. Per-step reward check on a full episode:
>
> | Policy | load-shift | cooling | battery |
> |---|---|---|---|
> | do-nothing | +0.300 | −0.268 | 0.000 |
> | current agents' constant policy | +0.300 | +0.209 | 0.000 |
> | inefficient cooling (DC action 2) | +0.300 | **−0.872** | 0.000 |
> | carbon rule | **+0.378** | **+0.250** | **+0.173** |
> | always defer | **−0.674** | +0.218 | 0.000 |
> | rule run backwards | +0.047 | +0.161 | **−0.300** |
>
> Every agent now scores the carbon rule highest and the harmful behaviours lowest, which neither earlier reward did. A 2-update training smoke test passed.

## HAPPO shaped — 04:17 (Report #4): the one-more-chance check PASSED
- Progress: updates 275/488, timesteps 1,126,400 / 2,000,000 (56%), FPS ~300, ETA ~05:07
- Train avg episode reward: 988.1 at ep 275. The readings from ep 250 to 275 range from 482 to 988 and average **~677** (was ~295 at ep 175)
- Avg step reward: 0.335 (0.34–0.40)
- Net Energy 340.168 (**falling: 356 → 355 → 350 → 342 → 347 → 340**) · CO2 89,799 (range 76.2k–96.0k) · Water 5,322,818
- Tasks in Queue 846,716 (628k–913k) · Dropped 0
- New evals:
  - ep 200 = 348.6 (Queue 3.44M, Dropped 0, CO2 89.6k, Energy 354.5)
  - **ep 225 = 1,637.3 (Queue 3.21M, Dropped 0, CO2 77.8k, Energy 323.8), best by far, weights saved**
  - ep 250 = 1,000.6 (Queue 3.82M, Dropped 0, CO2 83.6k, Energy 322.9)
- **Saved checkpoint = ep 225.**

**Decision rule at ep 225 (from the 04:05 note):**

| Criterion | Limit | ep 225 | Result |
|---|---|---|---|
| Eval energy | ≤ 345 | 323.8 | ✅ |
| Eval CO2 | ≤ 89.6k | 77.8k | ✅ |
| Eval queue | < 3.44M | 3.21M | ✅ (barely) |

→ **Not terminated; the run continues.** The v2 reward stays on standby.

- Interpretation: **The cooling agent found the efficient setpoint late but decisively.** Eval energy dropped from 354.5 to ~323 between ep 200 and 225 and held there at ep 250, back in line with every earlier run. With that in place, **ep 225 produced the lowest eval CO2 of any run so far (77.8k)**. That is the first time an eval has gone below the ~78k mark the earlier runs never crossed. Two cautions: (1) eval CO2 bounced back to 83.6k at ep 250, and with random start days a single eval can't separate skill from luck; (2) **the eval queue is still huge** (3.2–3.8M, the late-run size of the old runs' drifts) and rose again at ep 250. Nothing is dropped, but roughly a third of the flexible work stays deferred. That could be flattering the CO2 figure: work that isn't run doesn't emit. A 5-day fixed check of the ep 225 checkpoint is running now. It will show whether the saving is real and how much work is left in the queue at the end.

> **Interim fixed-day check (04:25): ep 225 checkpoint, 5 identical start days, fresh env**
>
> | Policy | CO2 vs do-nothing | Energy (MWh) | Queue left / Dropped |
> |---|---|---|---|
> | Do-nothing | — | 1,016.1 | 0 / 0 |
> | **Carbon rule** | **−12.0%** | 925.4 | 168 / 0 |
> | **HAPPO shaped (ep 225)** | **−9.9%** | 924.8 | 246 / 0 |
> | (all earlier agents, for reference) | −9.1% | 923.9 | 0 / 0 |
>
> **First RL agent to beat −9.1%.** It saved 9.9% on average and beat the old agents on every one of the 5 days. That is **+0.8 points**, about a third of the way to the rule's extra 2.9 points, and still short of the 2-point target (−11.1%). Energy is the same as the old agents, so the extra saving comes from **timing** (battery and load shifting), which is exactly what the shaped reward was meant to teach. **No hoarding:** the queue left at the end is only 246 tasks, about the same as the rule's 168. That means the multi-million "eval queue" numbers in these reports are a *running total of the queue summed over every step*, not work left undone. They measure how much work is waiting on average, not lost work. Training continues to 488. The saved checkpoint will only change if a later eval beats 1,637.

## HAPPO shaped — 04:32 (Report #5)
- Progress: updates 350/488, timesteps 1,433,600 / 2,000,000 (72%), FPS ~305, ETA ~05:05
- Train avg episode reward: 542.6 at ep 350. The last 10 readings (ep 305–350) range from 253 to 842 and average **~639** (was ~677), so it is flat
- Avg step reward: 0.414 (0.35–0.41)
- Net Energy 340.827 (training policy steady at 338–353) · CO2 69,239 (range 69.2k–96.8k) · Water 5,305,984
- Tasks in Queue 622,753 (590k–829k) · Dropped 0
- New evals (the queue figure is a running sum over the episode, see the 04:25 note):
  - ep 275 = 1,281.9 (Queue-sum 3.82M, CO2 81.2k, Energy 322.9)
  - ep 300 = 1,208.3 (Queue-sum 3.42M, CO2 81.7k, Energy 322.8)
  - ep 325 = 971.2 (Queue-sum 3.43M, CO2 83.8k, Energy 321.1)
  - Dropped 0 in all of them
- **Saved checkpoint = still ep 225** (1,637.3; the one that scored −9.9% on the 5-day fixed check).
- Interpretation: The cooling agent is holding the efficient setpoint (eval energy 321–323 in every eval since ep 225), and nothing is ever dropped. Since ep 225, though, eval reward and CO2 have drifted the wrong way (CO2 81–84k vs 77.8k at ep 225). It is a plateau with noise, not a collapse, and because evals draw random start days part of that gap is just which days came up. So the ep 225 checkpoint remains the run's best candidate. Its −9.9% (+0.8 points over the old agents) is the number to beat in the final 10-day evaluation. About 30 minutes of training remain.

## HAPPO shaped — 04:47 (Report #6)
- Progress: updates 415/488, timesteps 1,699,840 / 2,000,000 (85%), FPS ~306, ETA ~05:05
- Train avg episode reward: 840.1 at ep 415. The last 10 readings (ep 370–415) range from 647 to 1,086 and average **~836** (was ~639), the best window of the run
- Avg step reward: 0.387 (0.35–0.41)
- Net Energy 342.687 (334–348) · CO2 85,213 (range 74.4k–93.3k) · Water 5,290,168
- Tasks in Queue 725,572 (658k–850k) · Dropped 0
- New evals (queue = running sum over the episode):
  - ep 350 = 1,468.4 (Queue-sum 3.26M, CO2 79.3k, Energy 323.0)
  - ep 375 = 1,353.1 (Queue-sum 3.37M, CO2 80.4k, Energy 322.7)
  - ep 400 = 1,388.6 (Queue-sum 3.12M, CO2 80.6k, Energy 320.4)
  - Dropped 0 in all of them
- **Saved checkpoint = still ep 225** (1,637.3).
- Interpretation: The run has settled at a steady, healthy level. Eval energy is 320–323 in every eval since ep 225, nothing is dropped, and eval CO2 is 79–81k, a little better than the 81–84k of Report #5 and at the low end of what the earlier runs reached. Training reward is at its best window of the run. There is still no clear sign of improving beyond the ep 225 checkpoint, which stays the one to be tested. Unlike every earlier run, there is no late over-deferral drift: the eval queue-sum is flat at ~3.1–3.4M, not climbing. Training ends in ~18 minutes, then the 10-day fixed evaluation runs automatically and decides the 2% question.

## HAPPO shaped — 05:02 (Report #7)
- Progress: updates 475/488, timesteps 1,945,600 / 2,000,000 (97%), final eval done, ending in ~2 min
- Train avg episode reward: 471.5 at ep 475. Readings from ep 460 to 475 were 713, 780, 295 and 471, a dip after the ~836 window of Report #6
- Net Energy 347.593 · CO2 93,662 · Tasks in Queue 780,898 · Dropped 0
- New evals: ep 425 = 1,186.8 · ep 450 = 1,154.1 · ep 475 = 1,099.9 (Queue-sum 3.27M, Dropped 0, CO2 82.8k, Energy **328.6**)
- **Saved checkpoint = ep 225** (1,637.3). No eval after it came close.
- Interpretation: The last three evals slid gently (1,187 → 1,154 → 1,100), and the final one has slightly higher energy (328.6 vs ~321). It's a mild late softening rather than a collapse: still nothing dropped and no queue blow-up. As expected, the best checkpoint is from the middle of training (ep 225). The 10-day fixed evaluation of that checkpoint starts at the next report, once training reaches 488/488.

## HAPPO shaped — training finished (Report #8)
- **Finished at ~05:05** (488/488, 2,000,000 steps, ~1h51m at ~300 FPS)
- Last training readings: ep 480 = 730.1, ep 485 = 614.7 · Net Energy 349.0 · CO2 73,076 · Queue 721,141 · Dropped 0

### Training summary
| Metric | Value |
|---|---|
| Best eval (saved checkpoint) | **1,637.3 at ep 225** (922k steps): CO2 77.8k (lowest eval of any run), Energy 323.8, Dropped 0 |
| Interim 5-day fixed check of that checkpoint | **−9.9% CO2** vs do-nothing (old agents −9.1%, rule −12.0%), queue left 246, 0 dropped |
| Final eval (ep 475) | 1,099.9: CO2 82.8k, Energy 328.6, Dropped 0 |
| Cooling setpoint found | ep 225 (~2× later than earlier runs; eval energy 365–382 before, 320–329 after) |
| Tasks dropped, whole run | **0** (no "defer everything" phase at all) |
| Late over-deferral drift | none (eval queue-sum flat at 3.1–3.8M from ep 225 on) |

- Interpretation: The shaped reward did what the plain CO2 reward couldn't. The agents started using the battery and load-shifting timing, and the 5-day check showed the first gain over the constant policy (+0.8 points). The cost was a slow, messy first half: the cooling agent, whose reward shared the battery's noise, took until ep 225 to find the efficient setpoint. **10-day fixed evaluation started**, comparing do-nothing, carbon rule, shaped HAPPO (ep 225), CO2-reward HAPPO and old HAPPO.

---

## Final result: 10-day fixed evaluation (California, July)

`eval_fixed_days.py --rule`: 10 identical start days, fresh env per episode, deterministic best checkpoints. Raw data: `results/fixed_day_eval_ca_happo_shaped.txt` / `.csv`.

| Policy | CO2 vs do-nothing | Per-day range | Energy (MWh) | Queue left (mean) / Dropped |
|---|---|---|---|---|
| Do-nothing | — | — | 1,016.3 | 0 / 0 |
| **Carbon rule** (hand-written) | **−12.0%** | −11.6% to −12.4% | 925.7 | 171 / 0 |
| **HAPPO shaped reward (ep 225)** | **−9.9%** | **−9.8% to −10.0%** | 925.0 | 224 / 0 |
| HAPPO CO2 reward (ep 275) | −9.1% | −9.0% to −9.2% | 923.9 | 0 / 0 |
| Old HAPPO, default reward (ep 200) | −9.1% | −9.0% to −9.2% | 923.9 | 0 / 0 |

**Deterministic action mix of the shaped agent (2 fixed days):**

| Agent | Action shares | vs all earlier agents |
|---|---|---|
| Load shifting | **46% defer · 54% run queue** · 0.1% do nothing | earlier: 100% do nothing |
| Cooling | 98.9% action 0 · 1.1% hold | same efficient setpoint |
| Battery | 99.4% idle · 0.5% charge | still effectively unused |

### Success criteria
| # | Criterion | Result | Verdict |
|---|---|---|---|
| 1 | CO2 ≤ −11.1% vs do-nothing | −9.9% (+0.8 points vs old HAPPO) | **NOT MET** |
| 2 | 0 dropped, small queue left | 0 dropped, 224 tasks left on average (rule: 171) | **MET** |
| 3 | Match or beat the carbon rule | 2.1 points short of −12.0% | **NOT MET** |

### Conclusions
1. **First real improvement from RL, but not the full 2%.** The shaped agent beat the old agents on **all 10 days** (−9.8% to −10.0% vs −9.0% to −9.2%) at the same energy, so the gain comes purely from *when* work runs. It recovers **0.8 of the 2.9 points** the rule shows are available.
2. **The load-shifting agent finally learned its job.** It now defers in high-carbon hours and runs the queue in low-carbon hours almost every step, where every earlier agent never shifted anything. Its 0.8-point gain matches what load-shifting alone achieved in the hand-written rule test (0.9%), so **load shifting is now essentially solved.**
3. **The battery is the missing 2 points.** The battery agent sits idle 99% of the time, yet battery timing alone was worth 2.2% in the rule test. Its shaped reward ranked the rule correctly on paper, but in training the battery's credit shared the team's noise, and the cooling agent's slow start (ep 225) left little stable training time to learn charge/discharge timing.
4. **No harm:** 0 tasks dropped over the whole run and in all 10 test days. The work left in the queue at the end is about the same as the rule's.

### What would most likely close the remaining gap
1. **v2 reward (already implemented and checked):** gives the battery its own credit (`individual_reward_weight 1.0`) plus a loss cost, and gives the cooling agent a battery-free signal so it learns the setpoint early. That addresses both causes found here. It's a ~2 h run.
2. **Warm-start the battery agent from the rule's battery policy** (imitation), keeping this run's load-shifting and cooling agents, then fine-tune. That would start at about the rule's −12%.
3. More training steps or seeds to confirm the +0.8 points (one seed so far).

**For the report:** RL with a timing-aware (shaped) reward lifts CO2 savings from 9.1% to **9.9%** on every test day by learning carbon-aware load shifting. A rule shows 12.0% is reachable, and the remaining gap is the battery agent, which still needs its own credit signal.
