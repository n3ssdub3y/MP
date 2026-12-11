# MAPPO vs HAPPO training progress log — Arizona

Setup: SustainDC, location AZ (`az-discrete`: AZ carbon intensity + Phoenix Sky Harbor weather), 2,000,000 env steps, seed 1, 4 rollout threads, 2 eval threads, both trained from scratch. Hyperparameters match the CA comparison (`happo_2M_matched` / `mappo_2M`): lr 3e-4, critic lr 3e-4, clip 0.25, entropy 0.01, 1 mini-batch, `[16,16,16]` network, orthogonal init, 5-episode evals every 25 episodes.

- MAPPO run: `results/sustaindc/az/mappo/mappo_2M_az/seed-00001-2026-11-19-21-20-31` (started 21:20)
- HAPPO run: starts automatically after MAPPO finishes (`results/sustaindc/az/happo/happo_2M_az/`)

Reports every 15 minutes. "Train" numbers are averages over recent training episodes (stochastic policy); "Eval" numbers come from the periodic deterministic evaluation.

Note: Arizona's grid has much higher carbon intensity than California's, so absolute CO2 (and therefore reward) is not directly comparable with the CA log. Compare algorithms within a location.

---

## MAPPO — 21:23 (baseline)
- Progress: updates 5/488, timesteps 20,480 / 2,000,000 (1%), FPS ~315
- Train avg episode reward: 335.5
- Avg step reward: 0.288
- Net Energy 337.845 · CO2 195,043 · Water 5,634,487
- Tasks in Queue 743,896 · Dropped 0
- No eval yet (first at ep 25)

## MAPPO — 21:44 (Report #1)
- Progress: updates 90/488, timesteps 368,640 / 2,000,000 (18%), FPS ~268 (down from 315; each eval pass costs time), ETA ~23:25
- Train avg episode reward: 231.0 at ep 90. The readings from ep 30 to 90 trace a dip and a recovery: 327 → 186 → **-73 (low, ep 45)** → -61 → 73 → 109 → 143 → 242 → 202 → 231, averaging **~107**. Positive and rising since ep 55
- Avg step reward: 0.125 (range -0.13 to 0.35 in this window)
- Net Energy 308.449 (was 337.845 at baseline, -9%) · CO2 192,337 (was 195,043; range 175k–193k) · Water 5,710,766 (flat)
- Tasks in Queue 1,266,457 (peaked 1.87M at ep 45; low of 912k at ep 85) · Dropped 0
- Evals: ep 25 = -516.3 · ep 50 = **-479.0 (best so far, weights saved)** · ep 75 = -490.5. All three have Queue ~13.4M and Dropped 8.8k–9.7k; eval Energy ~306.6, CO2 ~179–180k
- Interpretation: Arizona is following the same early pattern as California. The load-shifting agent first learns to defer work to dodge carbon, the training queue climbs (to 1.87M at ep 45) and reward drops, and then the queue starts coming down as the agents learn to run the backlog. Energy has fallen ~9% since the start. The deterministic eval policy, however, is still stuck in the "defer everything" mode: 13.4M queued and ~9k dropped tasks, with no improvement across three evals. **Compared with CA at the same point:** CA's ep 75 eval had already jumped to -261 with 0 dropped tasks, and its training queue had begun its 76% drop. Arizona is running about one eval behind. That is plausible because Arizona's carbon intensity is higher and swings more, so deferring looks more attractive. The ep 100 eval (next report) is the one to watch; CA turned positive there.

## MAPPO — 21:59 (Report #2)
- Progress: updates 150/488, timesteps 614,400 / 2,000,000 (31%), FPS ~275, ETA ~23:24
- Train avg episode reward: 280.2 at ep 150 (was 231.0). The last 12 readings (ep 95–150) range from 82 to 436 and average **~263** (was ~107). No negative readings in this window
- Avg step reward: 0.260 (was 0.125; range 0.02–0.39)
- Net Energy 309.553 (was 308.449) · CO2 182,100 (was 192,337; range 172k–194k) · Water 5,739,490 (flat). All within their normal ranges
- Tasks in Queue 56,312 (was 1,266,457, **-96%**; low of 55.9k at ep 140) · Dropped 0
- New evals: ep 100 = +115.1 (Queue 2.54M, Dropped **0**) · ep 125 = **+489.4 (Queue 0, Dropped 0), best so far, weights saved** · ep 150 = +192.9 (Queue 0, Dropped 0). Eval Energy ~306–310, CO2 ~179–181k
- Interpretation: **The turning point flagged in Report #1 arrived on schedule at ep 100.** The eval policy jumped from -490 to +115 and stopped dropping tasks, and by ep 125 it cleared the whole backlog (13.4M → 0) and scored +489. The training policy followed: its queue fell 96% and average reward more than doubled. So Arizona caught up with California rather than lagging. Both turned positive at exactly 409,600 steps, and Arizona's best eval (+489 at ep 125) is well above CA's best at the same stage (+290.7 at ep 100). Absolute rewards are not strictly comparable across locations, but the shape matches closely. As in CA, eval reward swings a lot between consecutive evals (489 → 193) while queue stays at 0. That is the greedy policy's sensitivity to small weight changes, not a regression. Eval CO2 has not moved much (~180k), so the gains so far come from clearing work, not from cutting carbon. Further improvement, if any, should show up as lower CO2.

## MAPPO — 22:14 (Report #3)
- Progress: updates 200/488, timesteps 819,200 / 2,000,000 (41%), FPS ~261 (was ~275), ETA ~23:30
- Train avg episode reward: 236.3 at ep 200 (was 280.2). The last 10 readings (ep 155–200) range from 190 to 438 and average **~289** (was ~263). Still no negative readings, so it is flat to slightly up
- Avg step reward: 0.179 (was 0.260; range 0.10–0.40)
- Net Energy 308.796 (was 309.553) · CO2 192,502 (was 182,100; range 173k–193k) · Water 5,750,404 (flat). All within their normal ranges
- Tasks in Queue 169,440 (was 56,312). It has risen steadily since ep 165 (60k → 83k → 127k → 142k → 161k → 169k) · Dropped 0
- New evals: ep 175 = +396.3 · ep 200 = +407.9. Both with Queue **0** and Dropped 0; eval Energy ~308–309, CO2 ~181k. Best is still +489.4 (ep 125)
- Interpretation: MAPPO has reached a plateau in Arizona, and a higher one than in California. Evals have stayed in a +390 to +490 band for three of the last four, all clearing the full queue, while CA's evals at ep 175/200 were +168 and +255. Eval CO2 and energy are essentially unchanged since ep 125, so, as in CA, the remaining training is refining the policy rather than learning something new. One thing to watch: the training-policy queue has roughly tripled since ep 155. CA showed the same creep (from ep 275) a few reports before its eval queue started rising, which then pulled eval reward down. Here eval still clears everything, so for now it is exploration deferring a few more tasks, not a regression. If the eval queue rises above 0, that is the over-deferral drift returning.

## MAPPO — 22:29 (Report #4)
- Progress: updates 255/488, timesteps 1,044,480 / 2,000,000 (52%), FPS ~258, ETA ~23:31
- Train avg episode reward: 326.1 at ep 255 (was 236.3). The last 11 readings (ep 205–255) range from 181 to 506 and average **~278** (was ~289), so it is flat. Still no negative readings since ep 55
- Avg step reward: 0.169 (was 0.179; range 0.13–0.34)
- Net Energy 311.268 (was 308.796) · CO2 178,704 (was 192,502; low of 167.8k at ep 235, the lowest training value so far) · Water 5,858,256 (flat). All within their normal ranges
- Tasks in Queue 111,616 (was 169,440). It peaked at 176k at ep 205 and has eased back to 112k–153k · Dropped 0
- New evals: ep 225 = +327.7 · ep 250 = +450.0. Both with Queue **0** and Dropped 0; eval Energy ~309, CO2 ~181k. Best is still +489.4 (ep 125)
- Interpretation: MAPPO's Arizona plateau is holding. The six evals since ep 125 range from +193 to +489 and average ~377, all with a clear queue and no drops. CA's matching evals (ep 225 +267, ep 250 +120) were lower and swung more. The training-queue creep flagged in Report #3 stopped at ep 205 and has partly reversed, so it now looks like ordinary exploration noise rather than the start of over-deferral. Eval CO2 and energy have barely changed since ep 125 (~181k, ~309). The policy learned "clear the work at sensible times" early and is not finding further carbon savings. MAPPO is past the halfway mark, and HAPPO should start at about 23:31.

## MAPPO — 22:44 (Report #5)
- Progress: updates 325/488, timesteps 1,331,200 / 2,000,000 (67%), FPS ~264, ETA ~23:27
- Train avg episode reward: 226.1 at ep 325 (was 326.1). The last 13 readings (ep 265–325) range from 166 to 327 and average **~252** (was ~278). That is a slight dip but still a narrow, all-positive band
- Avg step reward: 0.192 (was 0.169; range 0.09–0.39)
- Net Energy 309.290 (was 311.268) · CO2 176,388 (was 178,704) · Water 5,830,036 (flat). All within their normal ranges
- Tasks in Queue 269,824 (was 111,616). It is now at its post-ep-125 high and has risen in each of the last five readings (126k → 196k → 218k → 250k → 263k → 270k) · Dropped 0
- New evals: ep 275 = +356.7 (Queue **12.6k**) · ep 300 = +441.8 (Queue **19.7k**). Dropped 0; eval Energy ~307–309, CO2 ~181k. Best is still +489.4 (ep 125)
- Interpretation: Eval reward is still healthy, with ep 300 the third-best so far. **But the drift flagged in Report #3 has come back, and this time it reaches the eval policy.** The eval queue was 0 for six evals in a row (ep 125–250) and is now 12.6k and then 19.7k, while the training queue has more than doubled. This is the same sequence CA's MAPPO showed: training queue creeps up, eval queue leaves 0 (CA ep 300, 4.5k), and a few evals later eval reward drops (CA ep 350, +163 with 271k queued). Arizona is at roughly the same step count and the same stage, with a somewhat larger eval queue. It is still small (0.1% of the 13.4M peak) and nothing is dropped, but it suggests that, as in CA, the final MAPPO weights will be worse than the ep 125 best. The next two evals (ep 325, 350) will show whether the queue keeps growing.

> **Note (22:55): why Arizona rewards look larger than California's.** I checked three things. (1) The AZ and CA MAPPO configs differ only in `location`, and the AZ CO2 figures (~180k vs ~80k) confirm the Arizona data is really loaded. (2) Reward is not measured in CO2. Each step's reward is roughly `-(CI scaled 0–1 over the month) × (energy as a z-score against recent history) / 0.5`, plus a +0.3-per-step bonus for having no overdue tasks. It is unitless and relative to each location's own data, so Arizona's higher absolute carbon intensity does not inflate it. (3) A **do-nothing baseline** (ls=1, dc=1, bat=2) over 5 episodes with the same random start-day/hour as the evals scored CA `[791, 564, 461, -44, 74]` (mean **+369**) and AZ `[422, 489, 20, 786, 118]` (mean **+367**). The two locations are **the same on average**, but a single episode swings by about 800 points depending on which day and hour it starts. **Implications:** the gap between AZ evals (~+400) and CA evals (~+250) is within what 5 random episodes can produce, so it should not be read as "Arizona is easier" or "MAPPO did better here". Neither location's trained policy clearly beats doing nothing on this reward. A fair comparison needs every policy, plus the do-nothing baseline, evaluated on the same fixed set of start days.

## MAPPO — 22:59 (Report #6)
- Progress: updates 385/488, timesteps 1,576,960 / 2,000,000 (79%), FPS ~267, ETA ~23:25
- Train avg episode reward: 178.2 at ep 385 (was 226.1). The last 12 readings (ep 330–385) range from 138 to 303 and average **~210** (was ~252). That is a gentle decline, but still all-positive
- Avg step reward: 0.118 (was 0.192; range 0.04–0.46)
- Net Energy 312.162 (was 309.290; low of 299.7 at ep 355) · CO2 182,559 (was 176,388; low of 168.1k at ep 365) · Water 5,808,107 (flat). All within their normal ranges
- Tasks in Queue 272,181 (was 269,824). It peaked at **453k at ep 375**, the highest since ep 120, and has come back down since · Dropped 0
- New evals: ep 325 = +431.7 (Queue 3.2k) · ep 350 = +344.9 (Queue 2.3k) · ep 375 = +379.6 (Queue **67.3k**). Dropped 0; eval Energy ~307, CO2 ~179–181k. Best is still +489.4 (ep 125)
- Interpretation: The late over-deferral drift is continuing, slowly. The eval queue fell back to ~2–3k at ep 325/350 and then rose to 67k at ep 375, while the training queue reached its highest level since early training. Training reward is drifting down with it (~278 → ~252 → ~210 across the last three reports). This is milder than CA at the same stage, where the ep 350 eval had 271k queued and scored +163, and Arizona's eval reward has held at +345 to +432. **Per the 22:55 note, though, eval rewards here sit around the do-nothing baseline (~+367 mean, ±400 across start days), so a 50–100 point move between evals is not meaningful.** The queue and dropped-task figures are the more reliable signals of the drift. As in CA, the ep 125 best checkpoint, not the final weights, should be used for the final comparison. MAPPO should finish around 23:25, and HAPPO will then start automatically.

## MAPPO — 23:14 (Report #7)
- Progress: updates 450/488, timesteps 1,843,200 / 2,000,000 (92%), FPS ~272, ETA ~23:24
- Train avg episode reward: 247.8 at ep 450 (was 178.2). The last 11 readings (ep 400–450) range from 94 to 403 and average **~270** (was ~210), so it has recovered to the earlier plateau level
- Avg step reward: 0.238 (was 0.118; range 0.04–0.36)
- Net Energy 305.822 (was 312.162) · CO2 185,323 (was 182,559) · Water 5,700,217 (flat). All within their normal ranges
- Tasks in Queue 274,993 (was 272,181). It dipped to 99k at ep 415 and has risen again since · Dropped 0
- New evals: ep 400 = +321.9 (Queue **326.3k**) · ep 425 = +278.4 (Queue **395.1k**). Dropped 0; eval Energy ~308, CO2 ~181k. Best is still +489.4 (ep 125)
- Interpretation: **The drift has now clearly reached the eval policy.** The eval queue went 2.3k (ep 350) → 67k → 326k → 395k in three evals, and eval reward fell in step to the two lowest values since ep 150. Oddly, the training policy is not getting worse: its queue is stable at 100k–275k and its reward is back to ~270. So, as in CA, it is specifically the greedy (deterministic) policy that is tipping toward "defer". The two policies now behave differently. Arizona's eval queue (395k) has passed CA's at ep 350 (271k), though it is still under CA's final 670k. Nothing is being dropped, so the work is delayed, not lost. With two evals left (ep 450, 475), MAPPO's final weights are likely to be worse than the ep 125 best, again matching CA. MAPPO finishes in ~10 minutes, and the next report should cover the MAPPO summary and the HAPPO start.

## MAPPO — 23:29 (Report #8, final)
- **Finished at ~23:22** (updates 488/488, 2,000,000 timesteps). Wall-clock time was ~2h02m at an average of ~270 FPS
- Last training readings (ep 455–485): range 120 to 357, average **~236**. Final reading 262.6 at ep 485 · Avg step reward 0.068
- Net Energy 314.451 · CO2 183,359 · Water 5,805,514 · Tasks in Queue 273,767 · Dropped 0
- New evals: ep 450 = +346.6 (Queue **428.5k**) · ep 475 = **+286.1 (final eval, Queue 543.6k)**. Dropped 0; eval Energy ~308.4–308.8, CO2 ~181k

### MAPPO Arizona summary
| Metric | Value |
|---|---|
| Best eval (saved checkpoint) | **+489.4 at ep 125** (512k steps): Queue 0, Dropped 0, Energy 306.4, CO2 178.9k |
| Final eval (ep 475) | +286.1: Queue 543.6k, Dropped 0, Energy 308.8, CO2 181.1k |
| First positive eval | ep 100 (409,600 steps), the same step count as CA |
| Mean of all evals after turning positive (16) | +347.9 |
| Mean of second-half evals (1.0M–2M, 10) | +363.8 |
| Last-5 eval mean (range) | +322.5 (278–380) |
| Eval queue = 0 streak | ep 125–250 (6 evals); left 0 at ep 275 and peaked at 543.6k at the final eval |
| Tasks dropped after ep 75 | 0 |
| Do-nothing baseline (5 random episodes, 22:55 note) | +367 mean, per-episode range -44 to 791 |

- Interpretation: Arizona MAPPO followed almost exactly the arc of CA MAPPO. It started with a "defer everything" phase (eval queue 13.4M, ~9k dropped), turned positive at 409,600 steps, spent a mid-training stretch fully clearing the queue, and drifted back toward over-deferral late in training. The late drift started at about the same point (ep 275 here, ep 300 in CA) and ended at a similar size (544k vs 670k queued). In both locations the final weights are worse than the best checkpoint, so **use the ep 125 checkpoint** for evaluation. On raw numbers, Arizona's evals sit ~150 points above CA's (second-half mean +364 vs +182). However, the do-nothing baseline scores about the same in both locations (~+368), and it varies by ±400 depending on the start day. So that gap is not evidence that MAPPO did better in Arizona, and none of these evals clearly beats doing nothing. Eval CO2 barely moved after ep 100 (~179–181k). The policy learned to clear work, not to cut carbon.

> **23:22: HAPPO started automatically** with identical settings (`happo_2M_az`). Run dir: `results/sustaindc/az/happo/happo_2M_az/seed-00001-2026-11-19-23-22-57`.

## HAPPO — 23:29 (Report #9)
- Progress: updates 25/488, timesteps 102,400 / 2,000,000 (5%), FPS ~374 (MAPPO ran at ~270; CA HAPPO was likewise faster at ~405), ETA ~00:50
- Train avg episode reward: 297.9 at ep 25. Readings ep 5–25: 256 → 433 → **639** → 481 → 298
- Avg step reward: 0.166 (range 0.12–0.43)
- Net Energy 310.306 (was 329.242 at ep 5) · CO2 184,538 · Water 5,695,822
- Tasks in Queue 1,466,286 (rising from 666k at ep 5) · Dropped 0
- First eval: ep 25 = **-261.5** (Queue 13.55M, Dropped 9,964), weights saved. Eval Energy 307.4, CO2 180.8k
- Interpretation: HAPPO is starting the same way MAPPO did. The training queue is climbing as the load-shifting agent learns to defer, and the greedy eval policy is in the "defer everything" mode (13.5M queued, ~10k dropped). Its first eval is better than MAPPO's at the same point (-261.5 vs -516.3), but the queue and drop counts are almost identical, so that difference is mostly start-day noise. MAPPO turned positive at ep 100, and the next two evals will show whether HAPPO matches that.

## HAPPO — 23:44 (Report #10)
- Progress: updates 90/488, timesteps 368,640 / 2,000,000 (18%), FPS ~297 (was ~374 before evals started; MAPPO was ~268 at this point), ETA ~01:16
- Train avg episode reward: 197.1 at ep 90 (was 297.9). The readings from ep 30 to 90 trace the same dip and recovery as MAPPO: 204 → 28 → 4 → **-68 (low, ep 55)** → -5 → 44 → 87 → 65 → 90 → 171 → 197, averaging **~61**. MAPPO averaged ~107 over the same window, and its low came at ep 45
- Avg step reward: 0.162 (range -0.20 to 0.19)
- Net Energy 308.303 (was 310.306) · CO2 176,261 (was 184,538) · Water 5,749,044 (flat). All within their normal ranges
- Tasks in Queue 1,223,857 (peaked at 1.99M at ep 55; MAPPO's peak was 1.87M at ep 45) · Dropped 0
- New evals: ep 50 = -552.4 (Queue 13.53M, Dropped 9,504) · ep 75 = **-220.4 (Queue 11.47M, Dropped 2,925), best so far, weights saved**. Eval Energy ~308, CO2 ~181k
- Interpretation: HAPPO is roughly 5–10 episodes behind MAPPO in the early phase. Its training-queue peak and reward low both came about 10 episodes later, and its training reward is still recovering (~61 average vs MAPPO's ~107 over the same window). On the eval side, HAPPO's ep 75 eval is the first in either Arizona run to cut into the backlog: 11.5M queued (down from 13.5M) and dropped tasks down by 70% (2.9k vs ~9.5k). MAPPO's ep 75 eval was still fully stuck (13.4M, 8.8k dropped). So the greedy policy may be pulling out of "defer everything" slightly earlier, even though the stochastic training policy is a bit behind. In CA, both algorithms turned positive at exactly 409,600 steps (ep 100). The ep 100 eval, due in about 3 minutes, will show whether Arizona HAPPO matches that.

> **[SUPERSEDED — see "Fixed-day evaluation (corrected)" at the end. This run reused one env across policies, so each policy inherited the previous one's CRAC setpoint.]** **Note (00:05): California fixed-day evaluation done** (`eval_fixed_days.py`, 10 identical start days per policy, best checkpoints; results in `results/fixed_day_eval_ca.txt` / `.csv`).
>
> | CA policy | Reward (mean ± sd) | vs do-nothing (wins /10) | CO2 vs do-nothing | Energy | Queue / Dropped |
> |---|---|---|---|---|---|
> | Do-nothing | 240.7 ± 210.7 | — | — | 1,016.3 MWh | 0 / 0 |
> | MAPPO (ep 100) | 234.1 ± 202.9 | -6.6 (1/10) | **-9.1%** | 923.9 MWh | ~0 / 0 |
> | HAPPO (ep 200) | 238.0 ± 208.9 | -2.7 (3/10) | **-9.1%** | 923.9 MWh | 0 / 0 |
>
> Both trained policies cut energy and CO2 by **9.1%** on every one of the 10 days, with no backlog and nothing dropped, yet their reward matches doing nothing. The most likely reason, from `utils/reward_creator.py`, is that the reward scores energy as a z-score against its own recent history, so a policy that lowers energy uniformly also lowers the baseline it is measured against, and the saving does not register. **Reward is therefore the wrong yardstick for this comparison; CO2 and energy on fixed days are the meaningful results.** On those, MAPPO and HAPPO are indistinguishable in CA (CO2 differs by <0.01%). The start-day effect is also clear here: the same policy scores anywhere from -96 to +557 depending only on the day.

## HAPPO — 00:14 (Report #11)
- Progress: updates 200/488, timesteps 819,200 / 2,000,000 (41%), FPS ~276 (was ~297), ETA ~01:25
- Train avg episode reward: 300.0 at ep 200 (was 197.1). The last 20 readings (ep 105–200) range from 131 to 411 and average **~278** (was ~61). No negative readings since ep 60. Over the same window MAPPO averaged ~263–289, so the two are level
- Avg step reward: 0.192 (range 0.11–0.41)
- Net Energy 310.105 (was 308.303) · CO2 186,564 (was 176,261; range 171k–192k) · Water 5,790,908 (flat). All within their normal ranges
- Tasks in Queue 175,752 (was 1,223,857, **-86%**; low of 54.7k at ep 155). It has crept up again since ep 165 (59k → 176k) · Dropped 0
- New evals:
  - ep 100 = -37.1 (Queue 7.21M, Dropped **0**), saved
  - ep 125 = +346.8 (Queue **0**), saved
  - ep 150 = +408.0 (Queue 0), saved
  - ep 175 = +343.6 (Queue 0)
  - ep 200 = **+409.7 (Queue 10.6k, Dropped 0), best so far, weights saved**
  - Eval Energy ~306.8–307.9, CO2 ~179–181.5k throughout
- Interpretation: HAPPO turned the corner on the same schedule as MAPPO. Dropped tasks hit 0 at ep 100 (409,600 steps, the same step count as Arizona MAPPO and both CA runs), and the queue was fully cleared by ep 125. MAPPO's ep 100 eval was positive (+115) while HAPPO's was just below zero (-37), but HAPPO's evals since then have been steadier: +344 to +410 across four evals, against MAPPO's +193 to +489 over the same span. Given the ±400 start-day noise in eval reward, the two are effectively tied so far. Their eval energy and CO2 are the same (~307, ~180k). The fixed-day evaluation after training will decide this properly. As with MAPPO at this stage (Report #3), the training queue has begun to creep up, and the ep 200 eval queue (10.6k) is the first non-zero reading since ep 100. This is worth watching as the possible start of the late over-deferral drift, which began around ep 275 for MAPPO.

## HAPPO — 00:29 (Report #12)
- Progress: updates 260/488, timesteps 1,064,960 / 2,000,000 (53%), FPS ~269, ETA ~01:27
- Train avg episode reward: 302.8 at ep 260 (was 300.0). The last 12 readings (ep 205–260) range from 162 to 315 and average **~236** (was ~278). MAPPO averaged ~278 over the same window
- Avg step reward: 0.179 (range 0.04–0.34)
- Net Energy 309.767 (was 310.105) · CO2 179,020 (was 186,564) · Water 5,761,925 (flat). All within their normal ranges
- Tasks in Queue 181,120 (was 175,752). It jumped to **436k at ep 215**, more than double MAPPO's peak in this window (176k), and has eased back since · Dropped 0
- New evals: ep 225 = +284.8 (Queue 12.0k) · ep 250 = +391.5 (Queue **0**). Dropped 0; eval Energy ~309, CO2 ~180.5–180.9k. Best is still +409.7 (ep 200)
- Interpretation: HAPPO's training policy went through a sharper bout of over-deferral than MAPPO's at this stage. Its queue more than doubled in two readings (176k → 349k → 436k) and training reward dipped. But it corrected on its own: the queue was back to ~180k by ep 255, and the eval policy, after a small 10–12k queue at ep 200/225, was fully clear again by ep 250. MAPPO's eval queue stayed at 0 through ep 250 and only started drifting at ep 275. So HAPPO showed the first warning sign earlier but has recovered from it, which fits the CA finding that HAPPO's late drift was milder. Eval rewards (+285, +391) are level with MAPPO's at the same steps (+328, +450) once the ±400 start-day noise is considered. Eval CO2 and energy are identical for the two algorithms (~180.5k, ~309).

## HAPPO — 00:44 (Report #13)
- Progress: updates 315/488, timesteps 1,290,240 / 2,000,000 (65%), FPS ~267, ETA ~01:28
- Train avg episode reward: 131.7 at ep 315 (one low reading; was 302.8). The last 11 readings (ep 265–315) range from 132 to 349 and average **~268** (was ~236). MAPPO averaged ~252 over the same window
- Avg step reward: 0.209 (range 0.10–0.41)
- Net Energy 308.751 (was 309.767) · CO2 188,561 (was 179,020; range 177k–191k) · Water 5,839,050 (flat). All within their normal ranges
- Tasks in Queue 178,918 (was 181,120). Steady at 119k–179k. MAPPO's was climbing to 270k over the same steps · Dropped 0
- New evals: ep 275 = **+467.6 (Queue 0, Dropped 0), best so far, weights saved** · ep 300 = +459.5 (Queue 0). Eval Energy ~306.3–306.9, CO2 ~179.3–179.6k
- Interpretation: This is where the two Arizona runs start to separate. At ep 275–300, MAPPO's eval queue had just left 0 (12.6k, then 19.7k) and its training queue was rising steadily. **This was the start of its late over-deferral drift.** At the same steps HAPPO's eval policy clears everything, and its training queue is flat at about two-thirds of MAPPO's. HAPPO's two latest evals are its best and are above MAPPO's at the same steps (+468/+460 vs +357/+442), though by less than the ±400 start-day noise, so the queue is the more trustworthy signal. Eval CO2 has edged down slightly (179.3k vs ~180.5k in Report #12), the first small move in CO2 in either Arizona run. This matches CA, where HAPPO's drift started later (ep 375 vs ep 300) and was smaller. The remaining 35% will show whether HAPPO avoids the drift or only delays it.

## HAPPO — 00:59 (Report #14)
- Progress: updates 365/488, timesteps 1,495,040 / 2,000,000 (75%), FPS ~262, ETA ~01:31
- Train avg episode reward: 230.2 at ep 365 (was 131.7). The last 10 readings (ep 320–365) range from 163 to 361 and average **~264** (was ~268), so it is flat. MAPPO averaged ~210 over the matching window
- Avg step reward: 0.331 (range 0.06–0.40)
- Net Energy 304.868 (was 308.751) · CO2 177,515 (was 188,561) · Water 5,754,789 (flat). All within their normal ranges
- Tasks in Queue 177,142 (was 178,918). It reached 293k at ep 355 and has eased back. MAPPO's peaked at 453k over the same steps · Dropped 0
- New evals: ep 325 = +248.9 (Queue **0**) · ep 350 = **+470.7 (Queue 0, Dropped 0), best so far, weights saved**. Eval Energy ~307–309, CO2 ~180.9k
- Interpretation: HAPPO is still free of the late drift that hit MAPPO. Its eval queue has been **0 for six evals in a row** (ep 250–350), while MAPPO's was non-zero from ep 275 on (3.2k and 2.3k at ep 325/350, rising to 67k by ep 375). HAPPO's training queue has risen too, to ~180–290k, but it keeps coming back down and has stayed well below MAPPO's 453k peak. Eval reward keeps swinging (249 → 471), which is what start-day noise looks like. The ep 350 new best is a fourth checkpoint save since ep 200, so HAPPO's best weights are being updated late in training, unlike MAPPO's, which stopped improving at ep 125. The eval CO2 dip seen in Report #13 has not held (back to ~180.9k), so neither algorithm is cutting carbon further on this measure. About 30 minutes remain, and the fixed-day evaluation will run right after.

## HAPPO — 01:14 (Report #15)
- Progress: updates 425/488, timesteps 1,740,800 / 2,000,000 (87%), FPS ~261, ETA ~01:31
- Train avg episode reward: 417.8 at ep 425 (was 230.2). The last 12 readings (ep 370–425) range from 84 to 418 and average **~274** (was ~264), so it is flat to slightly up. MAPPO averaged ~270 over the matching window
- Avg step reward: 0.155 (range 0.08–0.35)
- Net Energy 311.428 (was 304.868) · CO2 192,469 (was 177,515; range 170k–192k) · Water 5,709,029 (flat). All within their normal ranges
- Tasks in Queue 136,858 (was 177,142). It has **fallen** over this window and is steady at 102k–153k. MAPPO's was 100k–275k at these steps · Dropped 0
- New evals: ep 375 = +409.5 (Queue **0**) · ep 400 = +438.2 (Queue **0**). Dropped 0; eval Energy ~306–307, CO2 ~179.9–180.8k. Best is still +470.7 (ep 350)
- Interpretation: **This is the clearest difference between the two Arizona runs.** At ep 375 and 400, MAPPO's eval queue had grown to 67k and then 326k, and its eval reward was sliding (380 → 322). At the same steps HAPPO's eval queue is still 0, now **eight evals in a row** (ep 250–400), and its eval reward is holding at +410 to +440. HAPPO's training queue is actually lower now than in Report #14, so there is no sign of the late drift returning. This is a stronger version of the CA result, where HAPPO's drift came later and was smaller. In Arizona, so far, it has not appeared at all. Eval CO2 and energy are still essentially identical for the two algorithms, so HAPPO's advantage is that it keeps clearing the work, not that it cuts more carbon. Three evals remain (ep 425, 450, 475), and training ends in ~17 minutes.

## HAPPO — 01:29 (Report #16)
- Progress: updates 475/488, timesteps 1,945,600 / 2,000,000 (97%), FPS ~258, ETA ~01:34 (after the final eval)
- Train avg episode reward: 118.3 at ep 475 (was 417.8). The last 10 readings (ep 430–475) range from 118 to 302 and average **~197** (was ~274). This is the lowest window since ep 100, and MAPPO averaged ~236 over its final window
- Avg step reward: 0.260 (range -0.01 to 0.30; two near-zero readings at ep 450/455)
- Net Energy 305.462 (was 311.428) · CO2 179,015 (was 192,469) · Water 5,784,397 (flat). All within their normal ranges
- Tasks in Queue **620,512** (was 136,858). It has risen in every reading since ep 435: 140k → 187k → 392k → 410k → 464k → 536k → 590k → 621k. This is the highest since ep 115, and above MAPPO's late peak (453k) · Dropped 0
- New evals: ep 425 = +355.2 (Queue 0) · ep 450 = +281.0 (Queue **2.0k**). Dropped 0; eval Energy ~308–309, CO2 ~180.4–181.8k. Best is still **+470.7 (ep 350)**; the saved `models/` files date from 00:54, confirming that checkpoint
- Interpretation: **HAPPO's late drift has arrived after all, just later than MAPPO's.** For ~175 episodes HAPPO's training queue stayed at 100k–290k. Over the last 40 episodes it quadrupled to 621k, and training reward fell to its lowest level since the early phase. The eval policy is only starting to show it (2.0k queued at ep 450, the first non-zero since ep 225), whereas MAPPO's eval queue was 326k–544k over its last four evals. So Arizona repeats the CA pattern: HAPPO's drift starts later and has less effect on the deterministic policy, but neither algorithm fully avoids it. This again shows why the best checkpoint (ep 350), not the final weights, should be used. The final eval at ep 475 and the end of training are due in ~5 minutes. The HAPPO summary, the fixed-day evaluation and the final comparison will follow in the next report.

## HAPPO — 01:44 (Report #17, final)
- **Finished at ~01:34** (updates 488/488, 2,000,000 timesteps). Wall-clock time was ~2h11m at an average of ~265 FPS (MAPPO: ~2h02m)
- Last training readings (ep 480–485): 236.0, 257.2 · Avg step reward 0.235
- Net Energy 309.501 · CO2 183,374 · Water 5,735,078 · Tasks in Queue 395,958 (down from the 621k peak at ep 475) · Dropped 0
- Final eval: ep 475 = **+400.9 (Queue 42.9k, Dropped 0)**, Energy 308.3, CO2 179.9k

### HAPPO Arizona summary
| Metric | Value |
|---|---|
| Best eval (saved checkpoint) | **+470.7 at ep 350** (1.43M steps): Queue 0, Dropped 0, Energy 307.4, CO2 180.9k |
| Final eval (ep 475) | +400.9: Queue 42.9k, Dropped 0, Energy 308.3, CO2 179.9k |
| First eval with 0 dropped | ep 100 (409,600 steps); first positive eval at ep 125 (512k) |
| Mean of evals from ep 125 on (15) | +381.1 |
| Mean of second-half evals (1.0M–2M, 10) | +392.3 |
| Last-5 eval mean (range) | +377.0 (281–438) |
| Eval queue = 0 streak | ep 250–425 (8 evals). Non-zero only at ep 200/225 (10–12k) and ep 450/475 (2k, 43k) |
| Tasks dropped after ep 75 | 0 |

- Interpretation: HAPPO's learning curve in Arizona matched MAPPO's for the first ~250 episodes: the same "defer everything" start and the same 409,600-step point at which drops reached 0. HAPPO then held its fully-clearing eval policy far longer. The late over-deferral drift showed up in its training queue only in the last ~40 episodes and barely reached the eval policy (43k queued at the end vs MAPPO's 544k). Its best checkpoint came late (ep 350) and kept being updated (saves at ep 200, 275 and 350), while MAPPO's best was at ep 125.

---

## Final comparison: MAPPO vs HAPPO, Arizona (training-time evals)

| Metric | MAPPO | HAPPO | Better |
|---|---|---|---|
| **Best eval reward (saved checkpoint)** | **+489.4** (ep 125) | +470.7 (ep 350) | MAPPO, within noise |
| Best-checkpoint Queue / Dropped | 0 / 0 | 0 / 0 | tie |
| **Final eval reward** (ep 475) | +286.1 | **+400.9** | HAPPO |
| Final Energy / CO2 | 308.8 / 181.1k | 308.3 / 179.9k | ≈ tie |
| Final Queue / Dropped | 543.6k / 0 | **42.9k** / 0 | HAPPO |
| Last-5 eval mean (range) | +322.5 (278–380) | **+377.0** (281–438) | HAPPO |
| Mean of evals from ep 125 on (15 each) | +363.5 | **+381.1** | HAPPO, +5% |
| Mean of second-half evals (1.0M–2M, 10 each) | +363.8 | **+392.3** | HAPPO, +8% |
| Head-to-head wins at matching steps (19 evals) | 8 | **11** | HAPPO, narrowly |
| First eval with 0 dropped | 409,600 | 409,600 | tie |
| First positive eval | **409,600** | 512,000 | MAPPO |
| Late eval-queue drift | starts ep 275, peaks 544k | **starts ep 450, peaks 43k** | HAPPO |
| Tasks dropped (after ep 75) | 0 | 0 | tie |
| Wall-clock for 2M steps | 2h02m | 2h11m | ≈ tie |

**Eval reward at matching step counts**

| Steps | 102k | 205k | 307k | 410k | 512k | 614k | 717k | 819k | 922k | 1.02M | 1.13M | 1.23M | 1.33M | 1.43M | 1.54M | 1.64M | 1.74M | 1.84M | 1.95M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAPPO | -516 | **-479** | -490 | **115** | **489** | 193 | **396** | 408 | **328** | **450** | 357 | 442 | **432** | 345 | 380 | 322 | 278 | **347** | 286 |
| HAPPO | **-262** | -552 | **-220** | -37 | 347 | **408** | 344 | **410** | 285 | 391 | **468** | **460** | 249 | **471** | **410** | **438** | **355** | 281 | **401** |

## Fixed-day evaluation (corrected), both states

`eval_fixed_days.py` runs each policy's best checkpoint (deterministic) and a do-nothing baseline (ls=1, dc=1, bat=2) on the **same 10 start (day, hour) pairs**. It builds a **fresh env for every episode**. That matters because the DC env sets its CRAC setpoint (`raw_curr_stpt`) only in `__init__` and never in `reset()`, so a reused env carries the setpoint from one episode (and one policy) into the next. The first run of this evaluation fell into that trap (00:05 note, now superseded). Raw results are in `results/fixed_day_eval_{ca,az}.txt` / `.csv`.

| State | Policy | Reward (mean ± sd) | vs do-nothing (wins /10) | CO2 vs do-nothing | Energy (MWh) | Queue / Dropped |
|---|---|---|---|---|---|---|
| CA | Do-nothing | 240.7 ± 210.7 | — | — | 1,016.2 | 0 / 0 |
| CA | MAPPO (ep 100) | **406.0** ± 258.7 | **+165.2 (9/10)** | -8.8% | 926.8 | ~0 / 0 |
| CA | HAPPO (ep 200) | 250.6 ± 210.5 | +9.9 (9/10) | **-9.1%** | 923.9 | 0 / 0 |
| AZ | Do-nothing | 358.8 ± 173.1 | — | — | 972.0 | 0 / 0 |
| AZ | MAPPO (ep 125) | 356.5 ± 176.1 | -2.3 (3/10) | **-8.9%** | 885.4 | 0 / 0 |
| AZ | HAPPO (ep 350) | 356.5 ± 176.1 | -2.3 (3/10) | **-8.9%** | 885.4 | 0 / 0 |

What the trained policies actually do (action shares from 2 fixed days, deterministic; measured before the fresh-env fix, so treat them as indicative):

| | Load shifting | DC cooling | Battery |
|---|---|---|---|
| CA MAPPO | 99.9% do-nothing | 98.4% hold, 1.6% move | 100% action 1 |
| CA HAPPO | 100% do-nothing | 100% action 0 | 100% idle (2) |
| AZ MAPPO | 100% do-nothing | 100% action 0 | 100% action 1 |
| AZ HAPPO | 100% do-nothing | 100% action 0 | 98.6% action 1 |

### Conclusions (one seed per algorithm and state, so treat them as indicative)
1. **Every trained policy cuts CO2 by ~9% against doing nothing, on every one of the 10 days in both states, with no backlog and no dropped tasks.** This is the real, robust result of the project.
2. **The saving comes almost entirely from the DC cooling agent moving the CRAC setpoint to a better fixed value and holding it there.** The deterministic policies are close to constant: the load-shifting agent never shifts load, and the battery agent repeats one action. The "learning to defer tasks" seen during training lives in the stochastic training policy and in the over-deferral phases. The final greedy policies have learned not to defer.
3. **MAPPO vs HAPPO is a tie on carbon** in both states: -8.8% vs -9.1% in CA, and -8.9% for both in AZ. In Arizona the two best checkpoints behave identically, with the same reward to 0.1 on every day and CO2 within 0.02%.
4. **The reward differences come from the battery, not from carbon.** CA MAPPO's battery choice earns +165 reward over do-nothing (9/10 days) for the same CO2 as HAPPO. This shows again that the episode reward is a poor proxy for the project's goal: a policy can gain 165 reward points without cutting more carbon. Report CO2 and energy, not reward.
5. **During training, HAPPO was more stable than MAPPO in both states.** Its late drift toward over-deferral started later and was much smaller (AZ: 43k vs 544k queued at the end; CA: 194k vs 670k), so HAPPO's final weights are usable while MAPPO's are not. That is a genuine practical advantage of sequential updates. It does not, however, give HAPPO a better best policy.
6. **Location doesn't change the picture.** Arizona's absolute CO2 is ~2.2× California's because of its dirtier grid, but the relative saving (~9%) and the algorithm ranking are the same. The higher Arizona eval rewards seen during training were start-day noise plus the setpoint carry-over, not better learning.
7. **Caveats.** These results use one seed each and one month (July). The in-training eval rewards were also produced in long-lived envs, so they carry the same setpoint effect and should not be compared with the fixed-day numbers. The action shares come from 2 days. A stronger claim would need 2–3 seeds, and a reward that measures absolute energy (not energy z-scored against its own history) would probably give the load-shifting and battery agents something real to learn.
