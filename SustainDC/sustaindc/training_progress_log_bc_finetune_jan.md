# HAPPO warm-started from the carbon rule, fine-tuned on JANUARY (California)

**Question:** does the method that reached −12.2% CO2 in July (`training_progress_log_bc_finetune.md`) also work in a very different month, and can RL beat the rule there?

## Why January
| California | January | July |
|---|---|---|
| Grid carbon intensity, mean | 263 | 247 |
| Mean daily swing of carbon intensity | **181 (69% of mean)** | 124 (50% of mean) |
| Outdoor temperature, mean / max | **9.5 °C / 19.4 °C** | 20.1 °C / 34.4 °C |

Bigger daily carbon swings give more room for timing (battery and load shifting). Cooler weather should make cooling matter differently.

## Before training: do the JULY models work in January? (10 fixed January days, fresh env)
Raw data: `results/fixed_day_eval_ca_jan_julmodels.txt` / `.csv`

| Policy (trained on July) | CO2 vs do-nothing (January) | Per-day range | Days beating the rule | Queue left / Dropped |
|---|---|---|---|---|
| Do-nothing | — | — | — | 0 / 0 |
| **Carbon rule** | **−13.3%** | −12.9% to −13.6% | — | 172 / 0 |
| BC + RL fine-tune (July) | −13.2% | −12.7% to −13.6% | 0 / 10 | 211 / 0 |
| BC clone (July) | −13.2% | −12.7% to −13.4% | 0 / 10 | 214 / 0 |
| HAPPO shaped v1 (July) | −10.2% | −10.0% to −10.3% | 0 / 10 | 234 / 0 |
| Original HAPPO (July) | −9.0% | −9.0% to −9.1% | 0 / 10 | 0 / 0 |

- **The July-trained models transfer well.** The ranking and the size of the cooling saving (~9%) are almost unchanged in winter.
- **Timing is worth more in January.** The rule beats the cooling-only policy by 4.3 points (13.3 − 9.0) against 3.0 points in July, as the larger daily carbon swings predicted.
- The July fine-tune is 0.1 points behind the rule in January. Its small July-specific gain didn't carry over, which is what January training is meant to test.
- January do-nothing CO2 per step = **93,808.6** (used as `co2_ref` for January training; July's was 89,605).

## Behaviour cloning on January
`bc_pretrain.py --month 0` (30 January episodes, 86,400 samples per agent, start-day seeds 5000+). Held-out accuracy: **load shifting 92.2% · cooling 100% · battery 89.8%**. Model: `results/sustaindc/ca/happo/bc_rule_jan/` · log: `results/bc_pretrain_ca_jan.log`

## Fine-tune setup (same as the July run, only the month and co2_ref differ)
- HAPPO, CA, **`--month 0`**, **`--co2_ref 93808.6`**, 2,000,000 steps, seed 1, 4 rollout / 2 eval threads, `[16,16,16]`
- `--model_dir results/sustaindc/ca/happo/bc_rule_jan/models`
- v2 rewards with team reward `--individual_reward_weight 0.3333333`
- Gentle RL: actor lr 3e-5, critic lr 3e-4, clip 0.1, entropy 0.001
- Run dir: `results/sustaindc/ca/happo/happo_bc_finetune_ca_jan/seed-00001-2026-11-26-22-48-08` (started 22:48)
- Terminal tab: c6, "CA HAPPO BC fine-tune January"
- Chart data: `results/run_metrics/ca_happo_bc_finetune_jan/`

## Success criteria (10 fixed **January** days at the end)
1. CO2 ≤ −11.0% vs do-nothing (≥2 points better than original HAPPO's −9.0% in January)
2. 0 dropped, small queue left
3. Match or beat the carbon rule (−13.3% in January)

Note: training-time evals in January use January start days, so their CO2 numbers aren't comparable with the July logs. Compare percentages only.

---

## HAPPO BC fine-tune January — 22:57 (Report #1)
- Progress: updates 35/488, timesteps 143,360 / 2,000,000 (7%), FPS ~290, ETA ~00:45
- Train avg episode reward: 1,169.5 at ep 35. The 7 readings so far (ep 5–35) range from 1,120 to 1,199 and average **~1,168**, flat from the start
- Net Energy 326.5 (324–336) · CO2 84,997 (78.8k–85.0k) · Tasks in Queue 950,155 (811k–950k) · Dropped 0
- First eval: ep 25 = **1,200.9** (Energy 328.8, CO2 81.5k, Queue-sum 3.48M, Dropped **0**), weights saved
- **Saved checkpoint = ep 25.**
- Interpretation: Same healthy start as the July fine-tune. The cloned January policy runs at efficient energy from the first episode, with nothing dropped and a queue-sum (~3.5M) in line with the rule's normal deferral. July's first eval looked the same (energy 322.9, 0 dropped). January energy is a few kWh higher (~327–329 vs ~323 in July), most likely because of winter weather and a different workload start rather than a weaker policy. No drift so far.

## HAPPO BC fine-tune January — 23:12 (Report #2)
- Progress: updates 100/488, timesteps 409,600 / 2,000,000 (20%), FPS ~285, ETA ~00:45
- Train avg episode reward: 1,108.2 at ep 100. The last 13 readings (ep 40–100) range from 1,097 to 1,184 and average **~1,143** (was ~1,168), flat with a slight dip
- Net Energy 333.8 (319–337) · CO2 86,069 (76.8k–87.3k) · Tasks in Queue 1,053,138 (800k–1.08M) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | July fine-tune at same ep: Reward / Energy / CO2 / Queue-sum |
|---|---|---|---|---|---|---|
| 50 | 1,166.7 | 329.6 | 82.0k | 3.79M | 0 | 1,160.7 / 322.7 / 77.2k / 3.28M |
| 75 | 1,145.1 | 329.5 | 82.0k | 3.97M | 0 | 1,234.1 / 323.2 / 76.2k / 3.33M |
| 100 | 1,163.4 | 328.6 | 81.6k | 4.09M | 0 | 1,196.3 / 323.8 / 76.6k / 3.71M |

- **Saved checkpoint = still ep 25** (1,200.9).
- Interpretation: Stable but not improving. Eval energy (328.6–329.6) and eval CO2 (81.5–82.0k) have been essentially flat for four evals, with nothing dropped. The difference from July: there, eval CO2 *fell* over the first 75 episodes (79.2k → 76.2k) and gave the checkpoint that later beat the rule, while January shows no such early improvement yet. The eval queue-sum is creeping up (3.48M → 4.09M), the same mild deferral creep July showed around this stage. So far RL is holding the cloned rule in January rather than refining it. The 40–60% fixed-day check will show whether the policy is at, above or below the rule's −13.3%.

## HAPPO BC fine-tune January — 23:27 (Report #3)
- Progress: updates 165/488, timesteps 675,840 / 2,000,000 (34%), FPS ~289, ETA ~00:43
- Train avg episode reward: 1,121.3 at ep 165. The last 13 readings (ep 105–165) range from 1,091 to 1,182 and average **~1,142** (unchanged)
- Net Energy 332.6 (325–337) · CO2 82,304 (78.5k–86.8k) · Tasks in Queue 912,982 (852k–978k) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | July at same ep: Energy / CO2 / Queue-sum |
|---|---|---|---|---|---|---|
| 125 | 1,142.3 | 329.4 | 82.1k | 3.93M | 0 | 323.3 / 76.9k / 3.88M |
| 150 | 1,164.9 | 328.9 | 81.8k | 3.77M | 0 | 322.1 / 78.4k / 4.11M |

- **Saved checkpoint = still ep 25** (1,200.9).
- Interpretation: Very steady. Six evals in a row are within ±0.5% on energy (328.6–329.6) and CO2 (81.5–82.1k), with 0 dropped. The queue-sum creep has **reversed** (4.09M → 3.93M → 3.77M), unlike July, where it kept rising to ~4.4M. In January, RL is a near-perfect *keeper* of the cloned rule but hasn't found a better policy yet, whereas July found its best checkpoint by ep 75. The fixed-day check at ~40–60% (next report) will show where the policy stands against the rule's −13.3%.

## HAPPO BC fine-tune January — 23:42 (Report #4)
- Progress: updates 230/488, timesteps 942,080 / 2,000,000 (47%), FPS ~289, ETA ~00:43
- Train avg episode reward: 1,129.3 at ep 230. The last 13 readings (ep 170–230) range from 1,096 to 1,193 and average **~1,133** (was ~1,142)
- Net Energy 338.9 (324–339) · CO2 80,375 (78.8k–87.2k) · Tasks in Queue 1,028,450 (896k–1.15M) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped |
|---|---|---|---|---|---|
| 175 | 1,160.0 | 329.4 | 81.7k | 3.96M | 0 |
| 200 | 1,134.5 | 330.0 | 81.8k | 4.40M | 0 |
| 225 | 1,083.5 | 330.6 | 82.7k | 4.39M | 0 |

- **Saved checkpoint = still ep 25** (1,200.9). No eval has beaten it in 200 episodes.
- Interpretation: Still holding, with a faint downward drift. Eval reward eased from ~1,160 to 1,084, eval energy crept from ~329 to 330.6, eval CO2 rose slightly to 82.7k, and the queue-sum rose back to ~4.4M. These moves are small (under 1.5%), nothing is dropped, and the saved checkpoint is from ep 25, so the drift can't hurt the model being tested. Unlike July, RL in January hasn't found anything better than its starting clone. **A 5-day fixed January check of the ep 25 checkpoint against the clone and the rule is running now.**

> **Interim fixed-day check (23:50): ep 25 checkpoint, 5 identical January start days, fresh env**
>
> | Policy | CO2 vs do-nothing | CO2 total | Energy (MWh) | Queue left / Dropped |
> |---|---|---|---|---|
> | Do-nothing | — | 268.67M | 1,035.4 | 0 / 0 |
> | Carbon rule | −13.4% | 232.66M | 941.5 | 153 / 0 |
> | BC clone (January) | −13.4% | 232.65M | 942.0 | 175 / 0 |
> | **BC + RL fine-tune (ep 25)** | **−13.4%** | 232.73M | 942.2 | 135 / 0 |
>
> **January target 1 (≤ −11.0%) is met with a wide margin, but RL hasn't improved on the rule here.** All three policies are tied to within 0.03% of CO2. The fine-tuned checkpoint is 0.03% *behind* the rule and the clone. Its one small difference is a slightly shorter queue at the end (135 vs 153). So in January, RL fine-tuning *kept* the rule's performance but, unlike in July, didn't edge past it. The final 10-day evaluation will confirm.

## HAPPO BC fine-tune January — 23:57 (Report #5)
- Progress: updates 300/488, timesteps 1,228,800 / 2,000,000 (61%), FPS ~297, ETA ~00:40
- Train avg episode reward: 1,039.1 at ep 300. The last 14 readings (ep 235–300) range from 1,039 to 1,134 and average **~1,088** (was ~1,133), a slow decline
- Net Energy 334.1 (325–337) · CO2 81,793 (78.8k–87.0k) · Tasks in Queue 1,247,198 (**1.04M–1.25M, rising**; it was ~0.85–1.0M earlier) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped |
|---|---|---|---|---|---|
| 250 | 1,116.2 | 328.2 | 81.6k | 4.67M | 0 |
| 275 | 1,107.5 | 327.6 | 81.5k | **4.91M** | 0 |

- **Saved checkpoint = still ep 25** (1,200.9; tied with the rule at −13.4% in the 5-day check).
- Interpretation: Cooling and CO2 are steady (energy 327.6–328.2, CO2 81.5k), but the **deferral creep is growing**. The eval queue-sum has climbed for three evals (4.39M → 4.67M → 4.91M), and the training queue is up ~25% from earlier in the run, while training reward slowly declines. Nothing is dropped, and the model that will be tested is still the ep 25 checkpoint, so this doesn't affect the final result. It does show that in January, extra RL training is slowly pushing the load shifter to defer *more* without lowering CO2. July's run showed the same creep at a smaller size (to ~4.4M).

## HAPPO BC fine-tune January — 00:12 (Report #6)
- Progress: updates 365/488, timesteps 1,495,040 / 2,000,000 (75%), FPS ~297, ETA ~00:41
- Train avg episode reward: 1,099.7 at ep 365. The last 13 readings (ep 305–365) range from 1,018 to 1,139 and average **~1,068** (was ~1,088), still easing
- Net Energy 327.4 (322–338) · CO2 78,191 (78.2k–87.0k) · Tasks in Queue 1,202,754 (1.11M–1.31M) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped |
|---|---|---|---|---|---|
| 300 | 1,079.7 | 328.4 | 81.9k | 5.05M | 0 |
| 325 | 1,062.4 | 330.2 | 82.2k | 5.06M | 0 |
| 350 | 1,036.7 | 329.7 | 82.3k | **5.35M** | 0 |

- **Saved checkpoint = still ep 25** (1,200.9).
- Interpretation: The slow drift continues. Eval reward has eased for six evals (1,165 at ep 150 → 1,037), eval CO2 is up slightly (81.5k → 82.3k, +1%), and the eval queue-sum keeps growing (now 5.35M, against ~3.5M at the start and July's peak of ~4.45M). Nothing is dropped and cooling is steady (328–330), so it's a mild over-deferral, not a collapse. The tested model (ep 25) predates all of it. **For the paper, this is a useful observation:** with these gentle settings, longer RL training in January gradually moves the policy *away* from the rule rather than improving on it, so early stopping or best-checkpoint selection matters.

## HAPPO BC fine-tune January — 00:27 (Report #7)
- Progress: updates 425/488, timesteps 1,740,800 / 2,000,000 (87%), FPS ~297, ETA ~00:42
- Train avg episode reward: 1,007.6 at ep 425. The last 12 readings (ep 370–425) range from 1,008 to 1,070 and average **~1,038** (was ~1,068)
- Net Energy 332.1 (324–335) · CO2 82,200 (77.8k–87.0k) · Tasks in Queue 1,315,698 (1.25M–1.42M) · Dropped 0
- New evals: ep 375 = 1,076.0 (Energy 328.6, CO2 81.5k, Queue-sum 5.41M) · ep 400 = 1,009.2 (Energy 330.2, CO2 82.5k, Queue-sum **5.67M**). Dropped 0
- **Saved checkpoint = still ep 25** (1,200.9).
- Interpretation: Same picture as Report #6. Cooling is steady and nothing is dropped, but training reward keeps easing (~1,168 early → ~1,038 now) and the eval queue-sum keeps climbing (now 5.67M, ~60% above the start). The ep 400 eval reward (1,009) is the run's lowest, while eval CO2 stays within 1% of the start. This is gradual over-deferral that RL in January drifts into without any carbon benefit. The final 10-day evaluation uses the ep 25 checkpoint and starts after training ends in ~15 minutes.

## HAPPO BC fine-tune January — training finished (Report #8)
- **Finished at ~00:41** (488/488, 2,000,000 steps, ~1h53m at ~295 FPS)
- Final evals: ep 425 = 1,047.7 · ep 450 = 986.2 · ep 475 = **954.8** (Energy 329.8, CO2 82.3k, Queue-sum **6.57M**, Dropped 0)
- Last training readings: ep 475–485 = 950.8 / 976.8 / 923.2 · Tasks in Queue 1.71M (up from ~0.85M early) · Dropped 0

### Training summary (January vs July fine-tune)
| Metric | January | July |
|---|---|---|
| Best checkpoint | **ep 25** (first eval; 1,200.9) | ep 75 (1,234.1) |
| Eval energy, whole run | 327.6–330.6 (steady) | 321–324 (steady) |
| Eval CO2 trend | flat → slightly up (81.5k → 82.3k) | down early (79.2k → 76.2k), then flat |
| Eval queue-sum | **3.48M → 6.57M, rising all second half** | 3.3M → 4.45M, flat after ep 150 |
| Train reward trend | ~1,168 → ~950 (steady decline) | flat (~1,000–1,080) |
| Tasks dropped | 0 | 0 |
| 5-day fixed check of best checkpoint | −13.4% = rule −13.4% (tie) | −12.1% vs rule −12.0% (slightly better) |

- Interpretation: In January, RL fine-tuning never improved on the cloned rule. Its best checkpoint is the very first eval, and the rest of the run slowly drifted toward deferring more work (queue-sum nearly doubled) with no carbon benefit, while cooling stayed correct and nothing was dropped. In July the same settings produced a small early gain and then held steady. **10-day January fixed evaluation started at 00:42.**

---

## Final result: 10-day fixed evaluation (California, JANUARY)

`eval_fixed_days.py --month 0 --rule`: 10 identical January start days, fresh env per episode, deterministic best checkpoints. Raw data: `results/fixed_day_eval_ca_jan_bc_finetune.txt` / `.csv`.

| Policy | CO2 vs do-nothing | Per-day range | CO2 vs rule (mean) | Days beating the rule | Energy (MWh) | Queue left / Dropped |
|---|---|---|---|---|---|---|
| Do-nothing | — | — | — | — | 1,038.5 | 0 / 0 |
| **Carbon rule** | **−13.3%** | −12.9% to −13.6% | — | — | 944.7 | 172 / 0 |
| **BC + RL fine-tune (January, ep 25)** | **−13.3%** | −12.9% to −13.4% | +0.04% (tie) | 6 / 10 | 945.4 | 146 / 0 |
| BC clone (January, no RL) | −13.3% | −12.9% to −13.5% | +0.03% (tie) | 7 / 10 | 945.3 | 167 / 0 |
| BC + RL fine-tune (**July**-trained) | −13.2% | −12.7% to −13.6% | +0.10% | 0 / 10 | 944.8 | 211 / 0 |
| Original HAPPO (July-trained) | −9.0% | −9.0% to −9.1% | +4.95% | 0 / 10 | 944.5 | 0 / 0 |

**Deterministic action mix (2 fixed January days)**

| Agent | January fine-tune | Rule |
|---|---|---|
| Load shifting (defer / nothing / run queue) | 40.9% / 19.1% / 39.9% | 40.4% / 19.9% / 39.7% |
| Cooling (action 0) | 100% | 100% |
| Battery (charge / discharge / idle) | 40.6% / 34.3% / 25.1% | 39.7% / 40.4% / 19.9% |

### January success criteria
| # | Criterion | Result | Verdict |
|---|---|---|---|
| 1 | CO2 ≤ −11.0% vs do-nothing (≥2 points better than original HAPPO) | **−13.3%** (4.3 points better than original HAPPO's −9.0%) | **MET** ✅ |
| 2 | 0 dropped, small queue left | 0 dropped, 146 tasks left (rule 172) | **MET** ✅ |
| 3 | Match or beat the carbon rule (−13.3%) | −13.3%; 0.04% more CO2 on average, but better on 6/10 days | **MATCHED** (tie, not a clear win) |

### July vs January
| | July | January |
|---|---|---|
| Original HAPPO (cooling-only behaviour) | −9.1% | −9.0% |
| Carbon rule | −12.1% | −13.3% |
| **BC + RL fine-tune (trained on that month)** | **−12.2%** (beats rule 10/10 days) | **−13.3%** (ties rule; 6/10 days) |
| Gain over original HAPPO | **+3.1 points** | **+4.3 points** |
| What RL fine-tuning added over the clone | small, consistent gain | none (clone ≈ fine-tune ≈ rule) |
| Best checkpoint | ep 75 | ep 25 (first eval) |
| Late training behaviour | held steady | slow over-deferral drift (no carbon benefit) |

### Conclusions
1. **The method generalises across seasons.** The 2-point target is met in both months, by a wider margin in January (+4.3 points) than in July (+3.1). Grid carbon swings more within a January day, so timing (battery and load shifting) is worth more in winter.
2. **The gain comes from the rule-like behaviour, not from RL.** In January, the clone, the fine-tune and the rule are tied (all −13.3%, within 0.04%). RL fine-tuning didn't improve on the clone, and longer training slowly drifted toward deferring more work without a carbon benefit. In July it added a small but consistent edge. So for the paper, RL fine-tuning should be described as **preserving (July: slightly refining) an expert policy**, not as reliably beating it.
3. **One battery difference:** January RL discharges a little less (34% vs the rule's 40%) and idles more. That's harmless here, but it shows RL starting to move away from the rule.
4. **Transfer works:** the July-trained fine-tune scores −13.2% on January without retraining, almost as good as training on January itself. The original July HAPPO stays at −9.0%, so its cooling-only behaviour transfers unchanged too.
5. **Practical lessons:** pick the best checkpoint early (here ep 25), or use early stopping. With these gentle settings, longer training didn't help in either month. To get RL to *beat* the rule more clearly, the next step would be a slightly stronger fine-tune (actor lr ~1e-4) with **several seeds**, because the margins involved (≤0.15%) are too small to trust from one run.
