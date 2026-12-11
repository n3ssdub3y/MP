# HAPPO with a CO2-based reward: training progress log (California)

**Goal:** cut CO2 by at least 2 percentage points more than the current agents. All current MAPPO/HAPPO agents save ~9% CO2 compared with doing nothing, which is exactly what the fixed rule "always DC action 0" saves. Their load-shifting and battery agents learned nothing useful.

**Why a new reward:** the default rewards score `norm_CI × (energy z-scored against its own recent history)`. That never directly rewards emitting less CO2, so shifting load or battery energy into low-carbon hours earns almost nothing. The new rewards (`utils/reward_creator.py`: `co2_ls_reward`, `co2_dc_reward`, `co2_bat_reward`) score
`-5 × (CO2_this_step / co2_ref - 1)` against a **fixed** per-location reference (`co2_ref`, the do-nothing CO2 per step: CA 89,605 / AZ 198,483). The load-shifting reward keeps the default overdue-task and task-age penalties so the agent can't "save" CO2 by never running deferred work.

**Evidence there is headroom (hand-written rule, 3 fixed days, fresh env):** adding a carbon-aware rule (defer + discharge when CI is in the top 40% of ±12 h, run queue + charge in the bottom 40%) on top of DC action 0 saved a further **3.1% CO2 in CA** and 1.4% in AZ, with 0 tasks dropped. Battery timing is the bigger lever (2.2% CA); load shifting adds 0.9%.

**Setup:** HAPPO, location CA, 2,000,000 steps, seed 1, 4 rollout / 2 eval threads, same hyperparameters as `happo_2M_matched` (lr 3e-4, clip 0.25, entropy 0.01, 1 mini-batch, `[16,16,16]`, orthogonal init, 5-episode evals every 25 episodes), plus `--ls_reward co2_ls_reward --dc_reward co2_dc_reward --bat_reward co2_bat_reward`.
- Run dir: `results/sustaindc/ca/happo/happo_co2_ca/seed-00001-2026-11-26-00-49-36` (started 00:49)
- Terminal tab: "CA HAPPO CO2-reward training"

**Success criteria (checked after training with `eval_fixed_days.py --rule`, 10 fixed days):**
1. CO2 ≤ **−11.1%** vs do-nothing (≥2 points better than the current CA HAPPO's −9.1%)
2. 0 tasks dropped and a small queue left at the end
3. Match or beat the carbon-aware rule (≈ −11.9% expected)

**Reading these reports:** the eval and train *rewards* use the new reward, so they are **not comparable** with the earlier CA/AZ logs. On this scale, do-nothing scores about −0.27 per step for the cooling/battery agents, "always DC 0" about +0.21, and the rule about +0.36. Episode rewards sum per-step means over 2,880 steps. Train CO2/energy/queue numbers are directly comparable with `training_progress_log.md`.

---

## HAPPO CO2 — 00:50 (baseline)
- Progress: updates 5/488, timesteps 20,480 / 2,000,000 (1%), FPS ~455
- Train avg episode reward: 256.8 · Avg step reward: -0.044
- Net Energy 349.477 · CO2 94,339 · Water 5,263,715
- Tasks in Queue 670,371 · Dropped 0
- No eval yet (first at ep 25)

## HAPPO CO2 — 01:09 (Report #1)
- Progress: updates 85/488, timesteps 348,160 / 2,000,000 (17%), FPS ~302 (down from 455 once evals began), ETA ~02:40
- Train avg episode reward: 1,612.8 at ep 85. The last 12 readings (ep 30–85) range from 705 to 1,613 and average **~1,109**, trending up (first half ~877, second half ~1,341)
- Avg step reward: 0.844 (range -0.16 to 1.10)
- Net Energy 317.772 (was 349.477 at baseline, **-9%**) · CO2 76,412 (was 94,339, **-19%**; range 70.6k–91.8k) · Water 5,438,012
- Tasks in Queue 1,237,398 (peaked 1.82M at ep 70, now falling) · Dropped 0
- Evals: ep 25 = 797.3 (Queue 13.47M, Dropped 9,587), weights saved · ep 50 = 749.5 (Queue 13.51M, Dropped 9,316) · ep 75 = 605.1 (Queue 13.43M, Dropped 9,367). Eval Energy ~320, CO2 ~81–82k
- Interpretation: The early phase looks like the old runs. The load-shifting agent first learns to defer work, the training queue climbs (to 1.82M, similar to the ~2M peaks in the old CA runs) and then starts falling. The greedy eval policy is still in "defer everything" mode (13.4M queued, ~9.4k dropped). Its *reward* is positive only because, on the new scale, the CO2 avoided by not running work outweighs the overdue penalties at this stage. **This is the hoarding risk the new reward carries, and it is why the dropped count matters more than the eval reward right now.** Compared with the old CA runs at the same steps, this one is about one eval behind: old CA MAPPO had already reached 0 dropped at ep 75, and the old HAPPO reached it at ep 100. The training policy, though, is already emitting less: training CO2 is 70–76k in recent episodes vs ~80–90k for old CA MAPPO at this stage. The key checkpoint is the ep 100 eval (~01:13): dropped tasks need to fall to 0 there, as they did in every earlier run.

> **Risk flagged (01:10): checkpoint selection.** HARL saves weights only when eval reward reaches a new best. Under the new reward, the "defer everything" policy at ep 25 already scored 797, because it avoids CO2 by not running work. If a healthy, task-clearing policy never scores above that, the saved "best" checkpoint will be the hoarding one from ep 25, and the final fixed-day evaluation would test the wrong model. Fix: restart with a small patch that also saves weights at every eval (`models/ep<N>/`), so the checkpoint can be chosen afterwards by CO2 and 0 dropped. That costs ~20 min of training progress.
> **Decision (01:15):** continue the current run without restarting. Each report will note which eval the saved weights come from. If the best checkpoint is still a task-dropping eval at the end, the fixed-day result for `happo_co2` will be flagged as testing the wrong model, not as a failure of the reward.

## HAPPO CO2 — 01:24 (Report #2)
- Progress: updates 165/488, timesteps 675,840 / 2,000,000 (34%), FPS ~321, ETA ~02:33
- Train avg episode reward: 1,067.3 at ep 165. The last 13 readings (ep 105–165) range from 1,067 to 1,827 and average **~1,345** (was ~1,109)
- Avg step reward: 0.230 (range 0.02–1.11)
- Net Energy 326.873 · CO2 88,284 (range 72.1k–92.0k in this window) · Water 5,497,030
- Tasks in Queue 636,581 (was 1,237,398, **-49%**) · Dropped 0
- New evals:
  - ep 100 = 816.3 (Queue 12.94M, Dropped 7,541), weights saved
  - ep 125 = 680.4 (Queue 7.34M, Dropped **0**)
  - ep 150 = **1,542.1 (Queue 31.8k, Dropped 0), best so far, weights saved**
  - Eval Energy ~320–321, CO2 81.8–84.6k
- **Saved checkpoint = ep 150, a healthy policy (0 dropped, nearly empty queue).** The checkpoint risk flagged at 01:10 has resolved itself: the task-clearing policy scores nearly double the hoarding ones (1,542 vs ≤816), so a hoarding checkpoint is unlikely to win from here.
- Interpretation: The turning point came one eval later than in the old CA runs: 0 dropped at ep 125 (512k steps), against ep 100 (409.6k) for old CA HAPPO and MAPPO. By ep 150 the eval policy cleared almost the whole backlog (13.5M → 32k), and the new reward rewards that strongly, so it is not favouring hoarding once the policy is competent. **No CO2 advantage in the eval policy yet:** eval CO2 at ep 150 (81.8k) is in the same ~80–83k band the old CA runs had at this stage. What the new reward should add (battery and load timing) would show up as eval CO2 drifting below ~80k over the next reports. The fixed-day evaluation at the end is the real test, because these 5-episode evals use random start days.

## HAPPO CO2 — 01:39 (Report #3)
- Progress: updates 230/488, timesteps 942,080 / 2,000,000 (47%), FPS ~325, ETA ~02:33
- Train avg episode reward: 1,252.9 at ep 230. The last 11 readings (ep 180–230) range from 1,115 to 1,790 and average **~1,446** (was ~1,345)
- Avg step reward: 0.286 (range 0.12–1.39)
- Net Energy 328.331 · CO2 87,847 (range 68.5k–90.8k; low of 68.5k at ep 195, the lowest training value so far) · Water 5,482,893
- Tasks in Queue 165,902 (was 636,581; it bottomed at ~98k at ep 200 and has stayed at 98k–166k, similar to the old CA runs at this stage) · Dropped 0
- New evals:
  - ep 175 = **1,910.1 (Queue 0, Dropped 0), best so far, weights saved**. Eval CO2 79.5k, Energy 320.4
  - ep 200 = 1,643.0 (Queue 0), CO2 81.2k
  - ep 225 = 1,095.3 (Queue 0), CO2 84.6k
- **Saved checkpoint = ep 175, a healthy policy (queue 0, 0 dropped).**
- Interpretation: The eval policy has cleared the full backlog in three evals in a row with nothing dropped, so the new reward is **not** encouraging hoarding. The training queue sits at the same ~100–160k as the old runs. Eval CO2 moved below the old runs' ~80–83k band once (79.5k at ep 175) but then went back up (81.2k, 84.6k), and eval reward follows eval CO2 closely. Since each eval uses 5 random start days, CO2 swings of ±3k between evals are mostly about *which* days were drawn. So there is no clear sign yet of the battery/load-timing gain, and the fixed-day evaluation will settle it. Training is otherwise steady: no collapses and no dropped tasks since ep 125.

## HAPPO CO2 — 01:54 (Report #4)
- Progress: updates 295/488, timesteps 1,208,320 / 2,000,000 (60%), FPS ~308, ETA ~02:37
- Train avg episode reward: 1,318.1 at ep 295. The last 11 readings (ep 245–295) range from 831 to 1,774 and average **~1,319** (was ~1,446), a slight dip
- Avg step reward: 0.243 (range -0.02 to 1.32)
- Net Energy 325.350 · CO2 88,604 (range 69.1k–92.2k) · Water 5,480,762
- Tasks in Queue 233,633. It rose to **549k at ep 255**, more than double the 98k–166k of Report #3, and has since eased back · Dropped 0
- New evals: ep 250 = 1,529.0 (Queue 679, Dropped 0, CO2 81.9k) · ep 275 = **2,039.3 (Queue 0, Dropped 0, CO2 78.7k, Energy 320.4), best so far, weights saved**
- **Saved checkpoint = ep 275, a healthy policy (queue 0, 0 dropped).**
- Interpretation: The eval policy keeps clearing everything. Its new best (ep 275) has the lowest eval CO2 yet (78.7k), the second time an eval has come in below the old runs' ~80–83k band. The training policy went through a deferral bump (queue 549k at ep 255), the same kind of mid/late drift seen in the old CA runs, but it is already coming back down and the greedy policy was unaffected. Because evals draw random start days, a quick **fixed-day check of the ep 275 checkpoint** is running now on CPU, with 5 days against do-nothing and the carbon rule, to see early whether the CO2 gain is real. Its result will be appended below.

> **Interim fixed-day check (02:00): ep 275 checkpoint, 5 identical start days, fresh env**
>
> | Policy | CO2 vs do-nothing | Energy (MWh) | Queue / Dropped |
> |---|---|---|---|
> | Do-nothing | — | 1,016.1 | 0 / 0 |
> | **Carbon rule** | **−12.0%** | 925.4 | 168 / 0 |
> | HAPPO CO2 (ep 275) | −9.1% | 923.7 | 0 / 0 |
> | Old HAPPO (default reward) | −9.1% | 923.7 | 0 / 0 |
>
> **So far the new reward has not changed the learned behaviour.** The ep 275 checkpoint emits the same CO2 as the old HAPPO to within 0.003%. Its deterministic actions are identical too: 100% DC action 0, battery 100% action 1 (discharge, which does nothing once the battery is empty), and the load-shifting agent never defers. The hand-written rule is still ~3 points better. The most likely reason is **credit assignment**. Charging the battery or running deferred work costs CO2 *now* and only pays off hours later, while the per-step CO2 reward swings by far more than that gain as grid carbon moves. A small network (`[16,16,16]`) trained for 2M steps doesn't find the pattern, so it settles on "never charge, never defer". The remaining 40% of training may still change this, and the final 10-day evaluation will be the official result. If it doesn't, the realistic fixes are: (1) a **shaped arbitrage reward** for the battery and load-shifting agents that pays off immediately, e.g. `−(CI_now − CI_mean_±12h) × energy shifted`, rather than raw CO2; (2) a larger network or longer training; (3) initialising the agents by imitating the carbon rule, then fine-tuning with RL.

## HAPPO CO2 — 02:09 (Report #5)
- Progress: updates 360/488, timesteps 1,474,560 / 2,000,000 (74%), FPS ~310, ETA ~02:37
- Train avg episode reward: 1,212.7 at ep 360. The last 11 readings (ep 310–360) range from 1,105 to 1,639 and average **~1,393** (was ~1,319), so it is flat
- Avg step reward: 0.354 (range 0.22–1.41)
- Net Energy 315.258 · CO2 86,409 (range 67.7k–89.2k; low of 67.7k at ep 330) · Water 5,352,742
- Tasks in Queue 249,775 (range 121k–250k; it has crept up in the last two readings) · Dropped 0
- New evals:
  - ep 300 = 1,470.7 (Queue 22.7k, Dropped 0, CO2 82.2k)
  - ep 325 = 1,793.8 (Queue 0, CO2 80.2k)
  - ep 350 = 1,293.4 (Queue 31.0k, Dropped 0, CO2 83.3k)
  - Eval Energy 320–323
- **Saved checkpoint is still ep 275** (2,039.3; queue 0, 0 dropped). It is the one the 02:00 interim check found to behave identically to the old HAPPO.
- Interpretation: Training has plateaued. The eval policy still clears all or nearly all of the work (small 23–31k leftovers at ep 300 and 350, nothing dropped), and eval CO2 stays in the old runs' 80–83k band. So **there is still no sign of the battery or load-timing behaviour the new reward was meant to teach.** The small eval-queue leftovers and the training queue creeping up to 250k look like the same mild late drift seen in every earlier run, not hoarding. About 28 minutes remain, then the 10-day fixed evaluation runs automatically. Given the interim check, expect HAPPO CO2 to land near −9% unless the policy changes in the last quarter.

## HAPPO CO2 — 02:24 (Report #6)
- Progress: updates 415/488, timesteps 1,699,840 / 2,000,000 (85%), FPS ~300, ETA ~02:43
- Train avg episode reward: 1,497.5 at ep 415. The last 10 readings (ep 370–415) range from 1,101 to 1,775 and average **~1,449** (was ~1,393), so it is flat
- Avg step reward: 0.620 (range 0.22–1.52)
- Net Energy 319.778 · CO2 82,306 (range 66.0k–89.3k; 66.0k at ep 375 is the lowest training value of the run) · Water 5,383,007
- Tasks in Queue 161,882 (peaked at 373k at ep 375, now falling) · Dropped 0
- New evals: ep 375 = 1,265.8 (Queue **1.33M**, Dropped 0, CO2 82.8k) · ep 400 = 1,447.3 (Queue **352k**, Dropped 0, CO2 82.1k). Eval Energy ~320–321
- **Saved checkpoint is still ep 275** (queue 0, 0 dropped), so the late drift below doesn't affect the model that will be evaluated.
- Interpretation: **The late over-deferral drift is back, and it is bigger than in the old CA HAPPO run.** The eval queue jumped from ~31k to 1.33M at ep 375, then fell to 352k at ep 400. Nothing has been dropped, so the work is delayed, not lost. For comparison, the old CA HAPPO ended training with 194k queued. The likely cause is the CO2 reward itself: deferring work genuinely lowers CO2 right now, so the greedy policy is pulled toward it, and the overdue/age penalties only partly hold it back. This is mild hoarding, but it is happening in the late checkpoints, not the saved one. Eval CO2 is unchanged at ~82k, so the drift isn't buying any carbon saving either. Training ends in ~19 minutes, and then the 10-day fixed evaluation (do-nothing, carbon rule, new HAPPO ep 275, old HAPPO) runs automatically.

## HAPPO CO2 — 02:39 (Report #7)
- Progress: updates 470/488, timesteps 1,925,120 / 2,000,000 (96%), FPS ~292, ETA ~02:46 (after the final eval)
- Train avg episode reward: 1,659.3 at ep 470. The last 9 readings (ep 430–470) range from 1,025 to 1,659 and average **~1,362** (was ~1,449)
- Avg step reward: 0.731 (range 0.20–1.30)
- Net Energy 321.061 · CO2 80,453 (range 70.3k–89.9k) · Water 5,434,557
- Tasks in Queue 119,427 (back to 90k–157k after the 373k peak at ep 375) · Dropped 0
- New evals: ep 425 = 1,648.7 (Queue 190k, Dropped 0, CO2 80.8k) · ep 450 = 1,420.4 (Queue 232k, Dropped 0, CO2 82.2k). Eval Energy ~322–324
- **Saved checkpoint is still ep 275** (2,039.3; queue 0, 0 dropped).
- Interpretation: The drift has eased. The eval queue settled at 190–232k (down from the 1.33M spike), about the same as the old CA HAPPO's final 194k, and nothing has been dropped since ep 125. Eval CO2 stayed in the same ~79–85k band for the whole run, with no downward trend after the policy learned to clear work at ep 150. That matches the interim check: the learned behaviour is the same as the old HAPPO's. The final summary and the 10-day fixed evaluation follow in the next report.

## HAPPO CO2 — 02:54 (Report #8, training finished)
- **Finished at ~02:47** (updates 488/488, 2,000,000 timesteps). Wall-clock time was ~1h58m at an average of ~305 FPS
- Last training readings (ep 475–485): 1,651.8, 1,419.9, 1,391.2 · Net Energy 327.983 · CO2 83,269 · Tasks in Queue 89,306 · Dropped 0
- Final eval: ep 475 = 1,749.5 (Queue **431k**, Dropped 0, CO2 80.1k, Energy 323.2)

### Training summary
| Metric | Value |
|---|---|
| Best eval (saved checkpoint) | **2,039.3 at ep 275** (1.13M steps): Queue 0, Dropped 0, CO2 78.7k, Energy 320.4 |
| Final eval (ep 475) | 1,749.5: Queue 431k, Dropped 0, CO2 80.1k |
| First eval with 0 dropped | ep 125 (512k steps), one eval later than the old CA runs (ep 100) |
| Eval queue = 0 or near-0 | ep 150–350 (with 23–31k leftovers at ep 300/350) |
| Late drift | ep 375 spike to 1.33M, then 190k–431k; nothing dropped |
| Eval CO2 range after ep 150 | 78.7k–84.6k, with no downward trend (same band as the old runs) |
| Tasks dropped after ep 100 | 0 |

- Interpretation: The CO2 reward did not cause hoarding in the saved policy. Every eval from ep 125 on dropped nothing, and the best checkpoint clears the full queue. But it did not visibly change carbon behaviour either: eval CO2 stayed in the old runs' band, and the 02:00 interim check found the ep 275 checkpoint acting exactly like the old HAPPO. The late drift (1.33M at ep 375, 431k at the end) was larger than the old HAPPO's, consistent with a reward that pays off immediately for deferring work. **10-day fixed evaluation started at 02:54.** Results and the verdict on the 2% target follow.

---

## Final result: 10-day fixed evaluation (California, July)

`eval_fixed_days.py --rule`: 10 identical start days per policy, fresh env per episode, deterministic best checkpoints. Raw data: `results/fixed_day_eval_ca_co2.txt` / `.csv`.

| Policy | CO2 vs do-nothing | Per-day range | Energy (MWh) | Queue left / Dropped |
|---|---|---|---|---|
| Do-nothing | — | — | 1,016.3 | 0 / 0 |
| **Carbon rule** (hand-written) | **−12.0%** | −11.6% to −12.4% | 925.7 | 171 / 0 |
| HAPPO CO2 reward (ep 275) | −9.1% | −9.0% to −9.2% | 923.9 | 0 / 0 |
| Old HAPPO, default reward (ep 200) | −9.1% | −9.0% to −9.2% | 923.9 | 0 / 0 |

### Success criteria
| # | Criterion | Result | Verdict |
|---|---|---|---|
| 1 | CO2 ≤ −11.1% vs do-nothing (≥2 points better than old HAPPO) | −9.1% (+0.00 points vs old HAPPO) | **NOT MET** |
| 2 | 0 dropped, small queue left | 0 dropped, queue 0 | **MET** |
| 3 | Match or beat the carbon rule | 2.9 points worse than the rule | **NOT MET** |

### Conclusions
1. **The 2% target was not reached by the RL agent.** The CO2-reward HAPPO saves exactly what the old HAPPO saves: −9.1% on every one of the 10 days, with CO2 within 0.002% of the old agent. Its deterministic policy is the same constant one: DC action 0, battery "discharge" (which does nothing with an empty battery), and load shifting that never defers.
2. **The 2% is achievable in this environment.** The simple carbon-aware rule reaches **−12.0%** (a further 2.9 points), consistently on all 10 days (−11.6% to −12.4%), with 0 tasks dropped and only 171 tasks left at the end. The headroom is real. The RL agents just don't find it.
3. **Why the reward change alone didn't work:** changing *what* is rewarded (absolute CO2 instead of z-scored energy) didn't fix *when* the reward arrives. Charging the battery or running deferred work costs CO2 immediately and only pays off hours later, while grid carbon makes the per-step reward swing far more than that gain. With a small network (`[16,16,16]`) and 2M steps, both agents settle on "never charge, never defer".
4. **No harm done:** the new reward didn't cause hoarding in the saved policy (0 dropped, queue 0). Its late-training drift (up to 1.33M queued at ep 375) was bigger than with the default reward, so the immediate pay-off for deferring is a real pressure to watch.

### Options to actually close the gap (most promising first)
1. **Shaped arbitrage reward for the battery and load-shifting agents:** pay them immediately for shifting energy, e.g. `−(CI_now − CI_mean_±12h) × energy_shifted`, so charging at low carbon is rewarded at the moment it happens instead of hours later.
2. **Warm start from the rule (imitation, then RL):** pre-train the battery and load-shifting actors to copy the carbon rule, then fine-tune with the CO2 reward. RL then starts at −12% and can only try to improve on it.
3. **Bigger network and longer training** (e.g. `[64,64]`, 5M+ steps). This is the cheapest change to try, but the least likely to fix a credit-assignment problem by itself.
4. **For the report/presentation now:** state it honestly. MARL learns the best cooling setpoint (−9%). A carbon-aware battery and load-shifting rule shows a further ~3% is available. Teaching RL to capture that needs reward shaping or imitation, which is future work.
