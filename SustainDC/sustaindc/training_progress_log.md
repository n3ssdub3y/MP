# MAPPO vs HAPPO training progress log

Setup: SustainDC, location CA (`ca-discrete`), 2,000,000 env steps, seed 1, 4 rollout threads, 2 eval threads, both trained from scratch.
- MAPPO run: `results/sustaindc/ca/mappo/mappo_2M/seed-00001-2026-11-18-23-34-09` (started 23:34)
- HAPPO run: starts automatically after MAPPO finishes (`results/sustaindc/ca/happo/happo_2M/`)

Reports every 15 minutes. "Train" numbers are averages over recent training episodes (stochastic policy); "Eval" numbers come from the periodic deterministic evaluation.

---

## MAPPO — 23:42 (baseline)
- Progress: updates 35/488, timesteps 143,360 / 2,000,000, FPS ~310
- Train avg episode reward: -0.53 (peak so far 546.8 at ep 15)
- Avg step reward: -0.183
- Net Energy 332.885 · CO2 80,558 · Water 5,470,254
- Tasks in Queue 1,703,851 · Dropped 0
- Last eval (ep 25): reward -784.4 · Energy 319.1 · CO2 82,952 · Water 23,279,146 · Queue 13,422,582 · Dropped 9,244

## MAPPO — 23:44 (Report #1)
- Progress: updates 45/488, timesteps 184,320 / 2,000,000 (9%), FPS ~317, ETA ~01:20
- Train avg episode reward: -257.2 (was -0.53; trajectory 187 → 547 → -257)
- Avg step reward: -0.275
- Net Energy 328.482 (↓ from 356 at start) · CO2 89,774 · Water 5,440,646
- Tasks in Queue 1,970,895 (↑ from 0.77M at start) · Dropped 0
- No new eval since ep 25 (-784.4)
- Interpretation: the load-shifting agent is learning to defer work to save energy/CO2, but the growing queue is penalised, so reward falls. Eval (greedy policy) defers far more, hence -784 and 9,244 dropped tasks. Typical early PPO behaviour; watch whether the queue stops growing.

## MAPPO — 23:58 (Report #2)
- Progress: updates 100/488, timesteps 409,600 / 2,000,000 (20%), FPS ~287, ETA ~01:30
- Train avg episode reward: 114.3 (was -257.2 at Report #1; low point was ep 45, positive again since ep 75)
- Avg step reward: 0.184 (was -0.275)
- Net Energy 323.621 (was 328.482, -1.5%) · CO2 82,320 (was 89,774, -8%) · Water 5,434,491 (flat)
- Tasks in Queue 475,059 (was 1,970,895, -76%; peaked ~1.99M at ep 50) · Dropped 0
- New evals: ep 50 = -834.6 (Queue 13.5M, Dropped 9,692); ep 75 = **-261.0** (Queue 6.7M, Dropped **0**), new best, weights saved
- Interpretation: The turning point came around ep 50. The agent stopped only deferring work and started running the backlog at good times: the queue fell 76% while energy and CO2 also went down, so reward and the work getting done are now moving together. The deterministic eval policy improved by about 570 points and no longer drops tasks, although its queue is still large, so the greedy policy still defers too much. Episode-to-episode noise remains (CO2 ranges 70k–89k) but the trend is up. FPS fell slightly (317 → 287) because each eval pass costs time.

## MAPPO — 00:13 (Report #3)
- Progress: updates 160/488, timesteps 655,360 / 2,000,000 (33%), FPS ~284, ETA ~01:32
- Train avg episode reward: -11.7 at ep 160 (was 114.3), but this is one noisy point. The last 12 readings (ep 105–160) range from -46 to 257 and average **~125**, so training reward is flat, not falling
- Avg step reward: 0.084 (was 0.184; ranged 0.08–0.40 in this window)
- Net Energy 326.901 (was 323.621) · CO2 89,234 (was 82,320) · Water 5,486,522 (was 5,434,491). All within their normal episode-to-episode range (Energy 314–331, CO2 70k–91k)
- Tasks in Queue 107,429 (was 475,059, -77%; low of 48k at ep 140) · Dropped 0
- New evals: ep 100 = **+290.7** (Queue 20.6k, Dropped 0), **best so far, weights saved**; ep 125 = +114.9 (Queue **0**); ep 150 = +251.6 (Queue **0**)
- Interpretation: The evaluation policy has turned positive and now clears the whole backlog (queue 13.5M at ep 50 → 0 at ep 125/150), so the deferral problem is solved. Eval CO2 is ~80–83k and energy ~320. Training reward has plateaued around +125: the agents have learned the basic strategy and are now refining it. Further gains will be smaller and slower and should show up as lower CO2 and energy rather than as a shorter queue. The swings between episodes are normal PPO exploration noise.

## MAPPO — 00:28 (Report #4)
- Progress: updates 225/488, timesteps 921,600 / 2,000,000 (46%), FPS ~291, ETA ~01:30
- Train avg episode reward: 76.0 at ep 225. The last 13 readings (ep 165–225) range from -18 to 307 and average **~129** (was ~125), so it is flat
- Avg step reward: 0.093 (was 0.084; range 0.05–0.36)
- Net Energy 323.818 (was 326.901) · CO2 87,021 (was 89,234) · Water 5,462,675 (was 5,486,522). All within their normal ranges
- Tasks in Queue 133,983 (was 107,429; steady at 90k–160k for the training policy) · Dropped 0
- New evals: ep 175 = +168.3 · ep 200 = +254.8 · ep 225 = **+267.3**. All with Queue **0** and Dropped 0; eval Energy ~320–322, CO2 ~80.8–81.8k. Best is still +290.7 (ep 100)
- Interpretation: MAPPO has plateaued. Eval rewards sit in a steady +250 to +270 band, with the ep 175 dip as the only exception, and none has beaten ep 100 yet. The policy reliably clears all tasks, and its eval CO2 and energy have hardly changed since ep 100, so the second half of training is fine-tuning rather than new learning. The training-policy queue (~100k) stays above eval (0) because exploration randomly defers some tasks, which is expected. Training remains stable: there are no collapses, no dropped tasks and FPS is steady.

## MAPPO — 00:43 (Report #5)
- Progress: updates 290/488, timesteps 1,187,840 / 2,000,000 (59%), FPS ~289, ETA ~01:30
- Train avg episode reward: 15.0 at ep 290. The last 13 readings (ep 230–290) range from 15 to 252 and average **~129** (unchanged), so it is flat
- Avg step reward: 0.198 (was 0.093; range -0.002 to 0.46)
- Net Energy 318.403 (was 323.818) · CO2 81,199 (was 87,021) · Water 5,396,469 (was 5,462,675). All within their normal ranges
- Tasks in Queue 231,194 (was 133,983). It has crept up since ep 275 (171k → 210k → 180k → 231k) · Dropped 0
- New evals: ep 250 = +120.0 · ep 275 = +243.5. Both with Queue 0 and Dropped 0; eval Energy ~322, CO2 ~81–82k. Best is still +290.7 (ep 100)
- Interpretation: MAPPO is still on its plateau. Eval reward alternates between ~120 and ~270 with no upward trend, and eval CO2 and energy are the same as at ep 100. The ep 250 dip, like ep 175, shows that the greedy policy is a little sensitive to small weight changes. One thing to watch: the training-policy queue has roughly doubled in the last 15 episodes. Eval still clears everything, so this is exploration deferring a few more tasks, not a regression. If the eval queue starts rising above 0, that would mean the policy is drifting back toward over-deferral.

## MAPPO — 00:58 (Report #6)
- Progress: updates 355/488, timesteps 1,454,080 / 2,000,000 (73%), FPS ~288, ETA ~01:30
- Train avg episode reward: 175.0 at ep 355. The last 13 readings (ep 295–355) range from 80 to 290 and average **~145** (was ~129). That is a small gain, and there have been no negative readings in this window
- Avg step reward: 0.428 (was 0.198; range 0.04–0.43)
- Net Energy 314.082 (was 318.403, lowest training value so far) · CO2 71,252 (was 81,199) · Water 5,392,878 (was 5,396,469). Energy and CO2 are at the good end of their range
- Tasks in Queue 179,262 (was 231,194). Training queue is steady at 125k–260k · Dropped 0
- New evals: ep 300 = +278.6 (Queue 4.5k) · ep 325 = +234.8 (Queue 57.6k) · ep 350 = +163.4 (Queue **270.6k**). Dropped 0 throughout; eval Energy ~322, CO2 80–83k. Best is still +290.7 (ep 100)
- Interpretation: **The warning sign flagged in Report #5 has appeared.** The eval queue had been 0 since ep 125, but it has risen in each of the last three evals (4.5k → 57.6k → 270.6k), and eval reward has fallen with it (279 → 235 → 163). The greedy policy is drifting back toward deferring too many tasks, because the load-shifting agent is again favouring "defer to save carbon" over "finish the work". It is mild: nothing is dropped, and it is far from the 13.5M queue at ep 50. The training policy meanwhile looks slightly better (higher average reward, lower energy and CO2). This kind of policy drift late in training is typical of MAPPO's simultaneous updates. The final checkpoint may score lower than the ep 100 best, so the best-saved model (ep 100, +290.7) should be the one used in the final comparison.

> **Plan change (01:13):** HASAC is queued after HAPPO with the same settings (2M steps, seed 1, 4 rollout / 2 eval threads, `--cuda True` because hasac.yaml defaults to CPU). HATRPO will be added later if time allows. Run order: MAPPO → HAPPO → HASAC.

## MAPPO — 01:13 (Report #7)
- Progress: updates 425/488, timesteps 1,740,800 / 2,000,000 (87%), FPS ~291, ETA ~01:28
- Train avg episode reward: 190.6 at ep 425. Readings from ep 380 to 425 range from -96 to 261 (one dip to -95.7 at ep 420), so it is still flat at ~130–145
- Avg step reward: 0.286 (was 0.428)
- Net Energy 321.379 (was 314.082) · CO2 85,993 (was 71,252) · Water 5,437,527. All within their normal ranges
- Tasks in Queue 222,332 (was 179,262; 109k–265k in this window) · Dropped 0
- New evals: ep 375 = +167.9 · ep 400 = **+259.5** (eval Queue **473.5k**, the highest since ep 75; Dropped 0; Energy 320.2; CO2 81,969). Best is still +290.7 (ep 100)
- Interpretation: Eval reward bounced back to +259.5, but the eval queue kept growing (4.5k → 58k → 271k → 474k over the last evals). The policy is now trading a larger backlog for carbon savings and still scores reasonably, because the deferred tasks aren't being dropped yet. The late-training drift toward over-deferral is confirmed as a trend, not noise. MAPPO's final checkpoint will almost certainly be worse than the ep 100 best on task completion, so the ep 100 model is the fair "best MAPPO" for comparison.

## MAPPO summary (finished 01:29, wall-clock 1h55m)
- Run: `results/sustaindc/ca/mappo/mappo_2M/seed-00001-2026-11-18-23-34-09`, 2,000,000 steps, exited cleanly
- **Best eval: +290.7 at 409,600 steps (ep 100)**: Queue 20.6k, Dropped 0, Energy 320.2, CO2 83,069, Water 23.1M. **This is the only checkpoint saved in `models/`** (HARL saves weights only when eval reaches a new best, and nothing later beat ep 100)
- Final eval (ep 475, 1,945,600 steps): **+39.2**: Queue 669.8k, Dropped 0, Energy 321.2, CO2 82,140, Water 23.0M
- Last 5 evals (ep 375–475): 167.9, 259.5, 24.7, 284.2, 39.2 → mean **+155**, range 24.7–284.2 (very unstable)
- First positive eval: 409,600 steps
- Final training-policy numbers (ep 485): reward 143.3, Energy 320.1, CO2 76,261, Queue 195.9k, Dropped 0
- Takeaway: MAPPO learned fast (positive by 410k steps, best result at 20% of training) and then plateaued. In the last ~40% of training the deterministic policy drifted toward over-deferring tasks: the eval queue went from 0 to 670k and the late evals swung by about 260 points. It never dropped a task. Eval energy (~320–322) and CO2 (~80–83k) hardly changed after ep 100, so the extra 1.6M steps brought no measurable improvement.

> **01:29: HAPPO started** in a new terminal tab ("HAPPO training") with identical settings: `python train_sustaindc.py --algo happo --exp_name happo_2M --num_env_steps 2000000 --seed 1 --n_rollout_threads 4 --n_eval_rollout_threads 2`

> **Config mismatch found (01:40):** The 01:29 HAPPO run (`happo_2M`) was using `happo.yaml` defaults, which differ from MAPPO's settings in almost every hyperparameter:

| Setting | MAPPO run (and the SustainDC authors' shipped HAPPO + MAPPO) | `happo.yaml` default |
|---|---|---|
| actor lr / critic lr | 3e-4 / 3e-4 | 3e-5 / 3e-5 |
| network | [16,16,16], orthogonal init | [64,64], xavier init |
| entropy_coef | 0.01 | 0.1 |
| clip_param | 0.25 | 0.5 |
| actor/critic minibatches | 1 / 1 | 8 / 8 |
| eval | 5 episodes every 25 updates | 1 episode every 5 updates |

> The user chose to restart HAPPO with MAPPO's settings. Their answer arrived at 06:41, by which point the default-config run had already completed, so it is kept as an extra data point (summary below) and nothing was lost.

## HAPPO (happo.yaml defaults) summary: extra data point, NOT a like-for-like comparison
- Run: `results/sustaindc/ca/happo/happo_2M/seed-00001-2026-11-19-01-29-32`, 01:29 → 03:38 (2h09m), 2M steps, completed
- Best eval: **+556.2 at 880,640 steps** (saved checkpoint) · Final eval: +505.2 at 1,986,560 steps (Queue 760, Dropped 0, Energy 317.2, CO2 78,775)
- Last 5 evals: 150, 177, 229, -94, 505 → mean +193 · last 20 evals: mean +201, range -145 to +505
- First positive eval: 163,840 steps (MAPPO: 409,600)
- Caveat: each eval here is 1 episode (MAPPO's are averages of 5), and there were 97 evals vs MAPPO's 19. The best/final values are therefore noisier and the maximum is biased upward. The scores cannot be compared directly with MAPPO.

> **06:43: HAPPO restarted with matched settings** in terminal tab "HAPPO matched training" (`happo_2M_matched`): `python train_sustaindc.py --algo happo --exp_name happo_2M_matched --num_env_steps 2000000 --seed 1 --n_rollout_threads 4 --n_eval_rollout_threads 2 --lr 0.0003 --critic_lr 0.0003 --clip_param 0.25 --entropy_coef 0.01 --actor_num_mini_batch 1 --critic_num_mini_batch 1 --hidden_sizes '[16,16,16]' --initialization_method orthogonal_ --eval_episodes 5 --eval_interval 25`. A config diff against the MAPPO run now shows only `fixed_order` (HAPPO's random sequential update order, which is the algorithmic difference) and unused render options. Started at 405 FPS; ETA ~08:40.

> **Plan change (06:46):** HASAC skipped for now at the user's request. The comparison is now **MAPPO vs HAPPO (matched)** only. When HAPPO finishes, the report job writes the HAPPO summary and the final comparison, then stops. Matched HAPPO: 61,440 steps at 06:46, ~375 FPS, ETA ~08:15–08:30. The bottleneck is CPU environment simulation (CPU ~29%, GPU ~26%). The 4-thread setting is kept so the run stays comparable with MAPPO.

## HAPPO (matched) — 06:54 (Report #8)
- Progress: updates 50/488, timesteps 204,800 / 2,000,000 (10%), FPS ~324 (dips to ~305 during evals), ETA ~08:25
- Train avg episode reward: -74.0 at ep 50 (trajectory 179 → 474 at ep 15 → -121 at ep 35 → -74)
- Avg step reward: -0.165
- Net Energy 324.818 (from 350.3 at ep 5) · CO2 87,611 · Water 5,427,799
- Tasks in Queue 1,889,372 (from 0.74M at ep 5, still rising) · Dropped 0
- Evals: ep 25 = -1011.3 (Queue 13.45M, Dropped 9,222) · ep 50 = -743.6 (Queue 13.49M, Dropped 9,768); eval Energy ~319–321, CO2 ~82k
- **vs MAPPO at the same step:**

| Step | MAPPO eval | HAPPO eval | MAPPO train reward | HAPPO train reward | MAPPO queue | HAPPO queue |
|---|---|---|---|---|---|---|
| 102,400 (ep 25) | -784.4 | -1011.3 | 307.0 | 296.4 | 1.43M | 1.52M |
| 204,800 (ep 50) | -834.6 | -743.6 | -10.8 | -74.0 | 1.99M | 1.89M |

- Interpretation: HAPPO is following almost exactly the same early path as MAPPO. Training reward peaks early, then falls as the load-shifting agent learns to defer tasks to save energy and CO2 and the backlog builds up (1.9M). The deterministic eval policy is in the same over-deferral phase (13.5M queue, ~9.5k dropped). This is expected: same seed, same environments and same hyperparameters mean that at this stage the two differ only in update order, which matters little while all agents are still near-random. In MAPPO the turning point (queue starts falling, eval turns positive) came between ep 50 and ep 100 (205k–410k steps). The next two reports will show whether HAPPO reaches it earlier, at the same time, or later.

## HAPPO (matched) — 07:09 (Report #9)
- Progress: updates 120/488, timesteps 491,520 / 2,000,000 (25%), FPS ~300, ETA ~08:35
- Train avg episode reward: 85.1 at ep 120 (was -74.0). Readings from ep 75 to 120 range from 55 to 271 and have all been positive since ep 75
- Avg step reward: 0.296 (was -0.165)
- Net Energy 318.083 (was 324.818) · CO2 84,019 (was 87,611) · Water 5,379,203 (was 5,427,799)
- Tasks in Queue **138,365** (was 1,889,372, -93%; peaked ~1.89M at ep 50) · Dropped 0
- New evals: ep 75 = -258.6 (Queue 10.1M, Dropped 2,721) · ep 100 = **+142.5** (Queue 16.8k, Dropped 0, Energy 321.7, CO2 81,690), first positive eval and new best, weights saved
- **vs MAPPO at the same step:**

| Step | MAPPO eval | HAPPO eval | MAPPO eval queue | HAPPO eval queue | MAPPO train queue | HAPPO train queue |
|---|---|---|---|---|---|---|
| 307,200 (ep 75) | -261.0 | -258.6 | 6.7M (0 dropped) | 10.1M (2,721 dropped) | 1.13M | 1.41M |
| 409,600 (ep 100) | **+290.7** | +142.5 | 20.6k | 16.8k | 475k | 672k |
| ep 120 (train) | — | — | — | — | 119k | 138k |

- Interpretation: HAPPO hit the same turning point as MAPPO, at the same moment (between ep 50 and ep 100). The agents stopped only deferring work and started running the backlog at good times, so the queue fell 93% while energy and CO2 also fell. Both algorithms reached their first positive eval at exactly 409,600 steps. HAPPO's first positive score (+142.5) is about 150 below MAPPO's (+290.7), even though its eval queue was slightly smaller, so the gap comes from energy and carbon rather than task completion. HAPPO also cleared its backlog a little more slowly (the training queue trails MAPPO's by ~20–40%). That fits the theory that sequential, corrected updates are more cautious. So far there is no sign that HAPPO learns faster. The meaningful comparison is the second half: MAPPO's eval queue drifted from 0 back up to 670k after ~1.2M steps, and the question is whether HAPPO stays stable there.

## HAPPO (matched) — 07:24 (Report #10)
- Progress: updates 180/488, timesteps 737,280 / 2,000,000 (37%), FPS ~294, ETA ~08:36
- Train avg episode reward: 247.4 at ep 180 (was 85.1). The 11 readings from ep 130 to 180 range from 96 to 298 and average **~183**. MAPPO's average over the same window was ~125, and MAPPO dipped to -11.7 at ep 160
- Avg step reward: 0.237 (was 0.296; range 0.04–0.25)
- Net Energy 320.373 (was 318.083) · CO2 86,129 (was 84,019) · Water 5,448,919 (flat). All within their normal ranges
- Tasks in Queue 122,241 (was 138,365; low of 41k at ep 140; steady at 65k–122k) · Dropped 0
- New evals: ep 125 = +221.7 (new best) · ep 150 = +205.2 (Queue **0**) · ep 175 = **+238.5** (Queue **0**, Dropped 0, Energy 322.0, CO2 79,995), new best, weights saved
- **vs MAPPO at the same step:**

| Step | MAPPO eval | HAPPO eval |
|---|---|---|
| 409,600 | **+290.7** | +142.5 |
| 512,000 | +114.9 | **+221.7** |
| 614,400 | **+251.6** | +205.2 |
| 716,800 | +168.3 | **+238.5** |
| Mean (these 4) | +206.4 | +202.0 |
| Range (these 4) | 115 – 291 (spread 176) | 143 – 239 (spread 96) |
| Mean / spread excluding first | +178.3 / 137 | +221.8 / 33 |

- Interpretation: **The first stability difference has appeared.** HAPPO's eval reward has risen steadily at each check since turning positive (143 → 222 → 205 → 239), staying within about a 33-point band. Over the same steps MAPPO jumped around (291 → 115 → 252 → 168). Mean eval reward is about the same, but HAPPO's is much more consistent, and its training reward is ~45% higher on average with no negative readings. Both now clear the eval queue to 0. Eval energy (~322) and CO2 (~80–83k) are nearly identical between the two, so neither algorithm has found a fundamentally better operating strategy; HAPPO is simply executing the same strategy more reliably. This is what the theory predicts: sequential, corrected updates mean the three agents stop overshooting each other. It is still one seed, and the decisive test is the 1.2M–2M range where MAPPO drifted.

## HAPPO (matched) — 07:39 (Report #11)
- Progress: updates 250/488, timesteps 1,024,000 / 2,000,000 (51%), FPS ~297, ETA ~08:34
- Train avg episode reward: 73.9 at ep 250 (was 247.4). The 11 readings from ep 200 to 250 range from -0.05 to 175 and average **~112** (was ~183). MAPPO's average over the same window was ~129
- Avg step reward: 0.215 (was 0.237; dipped to -0.110 at ep 225)
- Net Energy 321.496 (was 320.373) · CO2 87,058 (was 86,129) · Water 5,436,087. All within their normal ranges
- Tasks in Queue 120,722 (was 122,241; steady at 88k–132k) · Dropped 0
- New evals: ep 200 = **+319.1** (Queue 0, Dropped 0, Energy 319.6, CO2 80,201), **new best and higher than MAPPO's best of +290.7**, weights saved · ep 225 = **+60.6** (Queue 0, Dropped 0, Energy 321.6, CO2 83,905)
- **vs MAPPO at the same step:**

| Step | MAPPO eval | HAPPO eval |
|---|---|---|
| 512,000 | +114.9 | +221.7 |
| 614,400 | +251.6 | +205.2 |
| 716,800 | +168.3 | +238.5 |
| 819,200 | +254.8 | **+319.1** |
| 921,600 | **+267.3** | +60.6 |
| **Mean of these 5** | **+211.4** | **+209.0** |
| **Range of these 5** | 115 – 267 (spread 152) | 61 – 319 (spread 258) |

- Interpretation: **Report #10's stability edge for HAPPO did not hold.** HAPPO set a new overall high of +319.1, the best eval of either algorithm so far, then dropped to +60.6 one eval later. Over the same five checkpoints both algorithms average almost exactly the same (~+210), and HAPPO's spread is now larger. The ep 225 drop is a different kind of failure from MAPPO's late drift: the eval queue stayed at 0 and nothing was dropped. The loss comes from somewhat higher energy (+2) and CO2 (+3.7k) across the five eval days, which the reward penalises sharply, so this looks like the cooling/battery side of the policy wobbling rather than the load-shifter over-deferring. Training reward also fell back to MAPPO's level (~112 vs ~129). Current evidence: HAPPO's best score is ~10% higher than MAPPO's, but the claim that HAPPO is more stable is not supported so far. The 1.2M–2M range is still the key test.

> **Note:** No 15-minute reports were written between 07:39 and the end of the run. The scheduled checks queued up but did not run. The summary below was reconstructed at 10:22 from the full terminal log and `progress.txt`, so no data is missing.

## HAPPO (matched) summary (finished 08:32, wall-clock 1h50m)
- Run: `results/sustaindc/ca/happo/happo_2M_matched/seed-00001-2026-11-19-06-42-14`, 2,000,000 steps, exited cleanly
- **Best eval: +319.1 at 819,200 steps (ep 200)**: Queue 0, Dropped 0, Energy 319.6, CO2 80,201, Water 23.24M. This is the saved checkpoint in `models/`
- Final eval (ep 475, 1,945,600 steps): **+81.3**: Queue 193.6k, Dropped 0, Energy 321.8, CO2 83,108, Water 23.08M
- Last 5 evals (ep 375–475): 282.4, 251.5, 67.1, 267.7, 81.3 → mean **+190**, range 67–282
- First positive eval: 409,600 steps
- Eval queue: 0 from ep 125 to ep 350, then it drifted up (59k → 98k → 220k → 463k → 194k). This is the same late over-deferral MAPPO showed, but it started later (ep 375 vs ep 300) and peaked lower (463k vs 670k)
- Final training-policy numbers (ep 485): reward 277.5, Energy 332.0, CO2 81,967, Queue 117k, Dropped 0

## Final comparison: MAPPO vs HAPPO
Same environment (CA), seed, 2M steps, 4/2 threads, network, learning rates, PPO settings and eval protocol (5 episodes every 25 updates). The only difference is the update scheme: MAPPO updates all agents simultaneously; HAPPO updates them sequentially in a random order with a correction factor.

| Metric | MAPPO | HAPPO (matched) | Better |
|---|---|---|---|
| **Best eval reward** | +290.7 (410k steps) | **+319.1** (819k steps) | HAPPO, +9.8% |
| Best-checkpoint Energy / CO2 / Water | 320.2 / 83,069 / 23.10M | **319.6 / 80,201** / 23.24M | HAPPO (CO2 -3.5%) |
| Best-checkpoint Queue / Dropped | 20.6k / 0 | **0** / 0 | HAPPO |
| **Final eval reward** | +39.2 | **+81.3** | HAPPO |
| Final Energy / CO2 / Water | 321.2 / 82,140 / 23.04M | 321.8 / 83,108 / 23.08M | ≈ tie |
| Final Queue / Dropped | 669.8k / 0 | **193.6k** / 0 | HAPPO |
| Last-5 eval mean | +155.1 | **+190.0** | HAPPO |
| Last-5 eval range (spread) | 25–284 (260) | 67–282 (**215**) | HAPPO, slightly |
| Mean of all evals after turning positive (16 each) | +197.7 | +197.8 | **tie** |
| Mean of second-half evals (1.0M–2M, 10 each) | +181.6 | **+197.7** | HAPPO, +9% |
| Head-to-head wins at matching steps (16 evals) | 7 | **9** | HAPPO, narrowly |
| First positive eval | 409,600 | 409,600 | tie |
| Late eval-queue drift | starts ep 300, peaks 670k | starts ep 375, peaks 463k | HAPPO |
| Tasks dropped (after ep 75) | 0 | 0 | tie |
| Wall-clock for 2M steps | 1h55m | 1h50m | ≈ tie |

**Eval reward at matching step counts**

| Steps | 102k | 205k | 307k | 410k | 512k | 614k | 717k | 819k | 922k | 1.02M | 1.13M | 1.23M | 1.33M | 1.43M | 1.54M | 1.64M | 1.74M | 1.84M | 1.95M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAPPO | -784 | -835 | -261 | **291** | 115 | **252** | 168 | 255 | **267** | 120 | **244** | 279 | **235** | 163 | 168 | **260** | 25 | **284** | 39 |
| HAPPO | -1011 | **-744** | **-259** | 143 | **222** | 205 | **239** | **319** | 61 | **144** | 187 | **305** | 203 | **189** | **282** | 252 | **67** | 268 | **81** |

**Conclusions (one seed each, so treat as indicative, not proven):**
1. **Learning speed is identical.** Both turned positive at exactly 409,600 steps, and their early curves almost overlap. Sequential updates did not slow HAPPO down and did not speed it up.
2. **HAPPO found a slightly better policy.** Its best checkpoint scores ~10% higher, fully clears the queue, and emits ~3.5% less CO2 than MAPPO's best.
3. **HAPPO held up better late in training.** Over the second half it averaged ~9% higher. Its late drift toward over-deferring tasks started later and was about 30% smaller, so its final policy left 194k tasks queued against MAPPO's 670k.
4. **HAPPO was not clearly more stable eval-to-eval.** Both swing by 200+ points between consecutive evals, and their overall post-turning-point means are identical (+197.7 vs +197.8). The stability advantage the theory predicts appears only as the later, milder drift, not as smoother eval curves.
5. **Practical recommendation:** for deployment use each algorithm's **best saved checkpoint**, not the final weights: HAPPO ep 200 (+319.1) and MAPPO ep 100 (+290.7). Both runs' final policies are worse than their best.
6. **Caveat:** differences of 10–40 eval points are within the range a different seed could produce. A defensible claim needs 2–3 seeds per algorithm, plus a common re-evaluation of both best checkpoints on identical days.

*Footnote: HAPPO with `happo.yaml` defaults (`happo_2M`: lr 3e-5, [64,64] network, entropy 0.1, 1-episode evals) reached a best of +556.2 and a final of +505.2, and turned positive at 164k steps. Its scores are single-episode and therefore not comparable with the 5-episode averages above. It does suggest that the default HAPPO hyperparameters (smaller learning rate, larger network, more exploration) may suit this task better than the shared PPO settings, which is worth testing properly (5-episode evals, both algorithms) in a follow-up.*
