# HAPPO warm start + RL fine-tune, JULY, seed 2 (California)

**Purpose:** a second independent run (seed) of the July method, to measure how much the result depends on luck. Seed 1 (`training_progress_log_bc_finetune.md`) reached **−12.2% CO2** vs do-nothing on the 10 fixed July days, beating the rule (−12.1%) on 10/10 days. The paper averages 5 runs per setting; this is run 2 of at least 3.

**What differs from seed 1** (everything else is identical):
- Behaviour cloning: `bc_pretrain.py --seed 2 --seed0 7000`, which uses different random weights and **30 different July demonstration episodes** (start-day seeds 7000+, vs 5000+ for seed 1; the eval days are 1000–1009). Held-out accuracy: load shifting 94.3% · cooling 100% · battery 93.6% (seed 1: 94.2 / 100 / 93.1). Model: `results/sustaindc/ca/happo/bc_rule_s2/`, log `results/bc_pretrain_ca_s2.log`
- RL fine-tune: `--seed 2` (different rollouts and training start days)

**Fine-tune setup (same as seed 1):** HAPPO, CA, July (`month 6`), 2,000,000 steps, 4 rollout / 2 eval threads, `[16,16,16]`, v2 rewards (`shaped2_*`) with team reward `--individual_reward_weight 0.3333333`, actor lr 3e-5, critic lr 3e-4, clip 0.1, entropy 0.001, `--model_dir results/sustaindc/ca/happo/bc_rule_s2/models`
- Run dir: `results/sustaindc/ca/happo/happo_bc_finetune_ca_s2/seed-00002-2026-11-27-01-58-54` (started 01:58)
- Terminal tab: c7, "CA HAPPO BC fine-tune July seed 2"
- Chart data: `results/run_metrics/ca_happo_bc_finetune_s2/`

**At the end:** the 10-day fixed July evaluation (same days as seed 1) of seed 2's best checkpoint, alongside seed 1, the rule and the original HAPPO. Then a seed-1 vs seed-2 summary (mean ± spread).

---

## HAPPO BC fine-tune July seed 2 — 02:15 (Report #1)
- Progress: updates 75/488, timesteps 307,200 / 2,000,000 (15%), FPS ~310, ETA ~03:50
- Train avg episode reward: 1,168.3 at ep 75. The 15 readings so far (ep 5–75) range from 884 to 1,300 and average **~1,069**
- Net Energy 319.8 (314–329) · CO2 78,061 (71.7k–87.2k) · Tasks in Queue 708,816 (660k–786k) · Dropped 0
- Evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | Seed 1 at same ep: Reward / Energy / CO2 |
|---|---|---|---|---|---|---|
| 25 | 1,113.3 | 321.4 | **77.9k** | 2.84M | 0 | 1,031.4 / 322.9 / 79.2k |
| 50 | 1,127.0 | 321.6 | **77.7k** | 3.03M | 0 | 1,160.7 / 322.7 / 77.2k |

- **Saved checkpoint = ep 50** (1,127.0).
- Interpretation: **Same pattern as seed 1.** The cloned policy starts at efficient energy (~321), drops nothing and has a low eval CO2 from the first eval (77.7–77.9k, within ~1% of seed 1's 77.2–79.2k). The training queue (~0.7M) and eval queue-sum (2.8–3.0M) are a little *lower* than seed 1's at the same point. So far the result looks reproducible: a different seed and different demonstration days give the same behaviour. Seed 1's best checkpoint came at ep 75, and the next evals will show whether seed 2 improves similarly early on.

## HAPPO BC fine-tune July seed 2 — 02:30 (Report #2)
- Progress: updates 130/488, timesteps 532,480 / 2,000,000 (27%), FPS ~290, ETA ~03:55
- Train avg episode reward: 1,084.1 at ep 130. The last 11 readings (ep 80–130) range from 993 to 1,196 and average **~1,096** (was ~1,069)
- Net Energy 319.4 (317–326) · CO2 76,044 (64.9k–86.4k) · Tasks in Queue 648,870 (649k–745k, steady) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | Seed 1 at same ep: Reward / Energy / CO2 / Queue-sum |
|---|---|---|---|---|---|---|
| 75 | **1,181.0** | 322.4 | **76.8k** | 3.08M | 0 | 1,234.1 / 323.2 / 76.2k / 3.33M |
| 100 | 1,165.9 | 323.1 | 77.4k | 3.01M | 0 | 1,196.3 / 323.8 / 76.6k / 3.71M |
| 125 | 1,026.0 | 321.9 | 79.5k | 2.84M | 0 | 1,170.1 / 323.3 / 76.9k / 3.88M |

- **Saved checkpoint = ep 75** (1,181.0), the same episode as seed 1's best.
- Interpretation: **Still tracking seed 1 closely.** Both seeds hit their best eval at ep 75, with nearly the same eval CO2 (76.8k vs 76.2k) and energy (322.4 vs 323.2). Seed 2's eval CO2 is ~0.5–2.5k higher at ep 100–125. That's within the noise of 5 random eval days, but its reward dipped to 1,026 at ep 125. One small difference that may matter: seed 2 **isn't** showing seed 1's deferral creep. Its eval queue-sum is flat or falling (3.08M → 2.84M), where seed 1's was rising by now (3.33M → 3.88M). Nothing dropped in either.

## HAPPO BC fine-tune July seed 2 — 02:45 (Report #3)
- Progress: updates 205/488, timesteps 839,680 / 2,000,000 (42%), FPS ~295, ETA ~03:51
- Train avg episode reward: 1,211.3 at ep 205. The last 15 readings (ep 135–205) range from 871 to 1,211 and average **~1,033** (was ~1,096)
- Net Energy 323.8 (317–330) · CO2 86,333 (69.2k–87.1k) · Tasks in Queue 731,589 (671k–734k, steady) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | Seed 1 at same ep: Reward / Energy / CO2 / Queue-sum |
|---|---|---|---|---|---|---|
| 150 | 981.6 | 320.9 | 80.2k | 2.91M | 0 | 1,050.8 / 322.1 / 78.4k / 4.11M |
| 175 | 1,024.7 | 323.4 | 79.6k | 3.15M | 0 | 1,050.7 / 324.2 / 78.7k / 4.14M |
| 200 | 1,067.4 | 322.4 | 79.0k | 3.07M | 0 | 1,114.3 / 321.5 / 77.4k / 4.23M |

- **Saved checkpoint = still ep 75** (1,181.0; CO2 76.8k).
- Interpretation: Cooling and safety match seed 1 exactly (energy 321–323, 0 dropped). The two seeds now differ in one consistent way: **seed 2 holds a lower queue but slightly higher CO2.** Its eval queue-sum stays ~3.0M (seed 1: 4.1–4.2M) and its training queue is ~0.7M (seed 1: ~0.9–1.0M), while its eval CO2 runs ~1–2k higher (79.0–80.2k vs 77.4–78.7k). In other words, seed 2 defers less work and so captures a little less low-carbon timing. That's the same trade-off seen across all runs: more deferral gives slightly lower CO2. Both best checkpoints came at ep 75, and the 10-day fixed evaluation will decide whether seed 2 also beats the rule.

## HAPPO BC fine-tune July seed 2 — 03:00 (Report #4)
- Progress: updates 265/488, timesteps 1,085,440 / 2,000,000 (54%), FPS ~295, ETA ~03:52
- Train avg episode reward: 1,052.9 at ep 265. The last 12 readings (ep 210–265) range from 970 to 1,181 and average **~1,077** (was ~1,033)
- Net Energy 326.2 (315–329) · CO2 79,348 (69.4k–85.1k) · Tasks in Queue 748,891 (692k–776k) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | Seed 1 at same ep: Reward / Energy / CO2 |
|---|---|---|---|---|---|---|
| 225 | 1,127.8 | 323.0 | 77.9k | 3.20M | 0 | 957.7 / 321.4 / 79.8k |
| 250 | **1,271.6** | 322.8 | **75.6k** | 3.25M | 0 | 941.5 / 322.2 / 80.1k |

- **Saved checkpoint = ep 250** (1,271.6), replacing ep 75. **This is the best eval reward and the lowest eval CO2 (75.6k) of any July run so far** (seed 1's best: 1,234.1 / 76.2k at ep 75).
- Interpretation: **Seed 2 has kept improving where seed 1 had stalled.** Over ep 200–250 its eval CO2 fell 79.0k → 77.9k → 75.6k at the same efficient energy (~323), with the queue stable (~3.2M) and nothing dropped. At the same steps seed 1 was at 80k and drifting into more deferral. This is the clearest sign yet that RL fine-tuning can add something on top of the cloned rule, but it depends on the seed: seed 1 found its gain early (ep 75) and seed 2 later (ep 250). The 10-day fixed evaluation will measure the size of it.

## HAPPO BC fine-tune July seed 2 — 03:15 (Report #5)
- Progress: updates 325/488, timesteps 1,331,200 / 2,000,000 (67%), FPS ~292, ETA ~03:53
- Train avg episode reward: 1,015.8 at ep 325. The last 12 readings (ep 270–325) range from 1,016 to 1,324 and average **~1,111** (was ~1,077), the best window of the run
- Net Energy 316.3 (312–332) · CO2 66,128 (66.1k–85.3k) · Tasks in Queue 732,662 (715k–796k, steady) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | Seed 1 at same ep: Reward / Energy / CO2 / Queue-sum |
|---|---|---|---|---|---|---|
| 275 | 1,033.0 | 321.7 | 79.5k | 3.12M | 0 | 1,048.8 / 322.2 / 78.5k / 4.24M |
| 300 | 1,113.1 | 321.0 | 78.2k | 3.24M | 0 | 1,173.5 / 321.7 / 76.5k / 4.21M |

- **Saved checkpoint = still ep 250** (1,271.6; CO2 75.6k).
- Interpretation: The ep 250 peak hasn't been matched since (CO2 79.5k and 78.2k). That's normal spread for evals on 5 random start days, and seed 1 swung by a similar ±2k. The run is otherwise as steady as seed 1: energy 321–323, 0 dropped, and an eval queue-sum flat at ~3.1–3.2M (seed 1 crept up to ~4.2–4.3M). Training reward is at its best window. Both seeds now look healthy and similar in shape, differing mainly in *when* their best checkpoint appeared (ep 75 vs ep 250) and in how much work they keep deferred.

## HAPPO BC fine-tune July seed 2 — 03:30 (Report #6)
- Progress: updates 390/488, timesteps 1,597,440 / 2,000,000 (80%), FPS ~293, ETA ~03:53
- Train avg episode reward: 1,218.2 at ep 390. The last 13 readings (ep 330–390) range from 1,002 to 1,218 and average **~1,110** (unchanged)
- Net Energy 316.7 (316–331) · CO2 79,939 (69.3k–88.6k) · Tasks in Queue 706,074 (706k–806k, steady) · Dropped 0
- New evals:

| ep | Reward | Energy | CO2 | Queue-sum | Dropped | Seed 1 at same ep: Reward / Energy / CO2 / Queue-sum |
|---|---|---|---|---|---|---|
| 325 | 976.1 | 322.9 | 80.4k | 3.35M | 0 | 1,163.2 / 322.5 / 76.7k / 4.27M |
| 350 | 997.6 | 321.0 | 80.1k | 3.22M | 0 | 1,020.9 / 322.8 / 78.7k / 4.34M |
| 375 | 1,170.1 | 322.3 | 77.5k | 3.22M | 0 | 950.2 / 321.4 / 79.7k / 4.30M |

- **Saved checkpoint = still ep 250** (1,271.6; CO2 75.6k).
- Interpretation: Both seeds now sit on the same plateau. Eval CO2 is moving within ~77–80k (seed 1: 76.5–80.2k over the same steps), energy is 321–323, and nothing is dropped. The one consistent difference is deferral: seed 2's queue-sum stays ~3.2M against seed 1's ~4.3M, and seed 2 shows **no deferral creep at all**, so it's the more stable of the two. Training ends in ~23 minutes, then the 10-day fixed evaluation of seed 2's ep 250 checkpoint runs next to seed 1, seed 2's clone, the rule and the original HAPPO.

## HAPPO BC fine-tune July seed 2 — 03:45 (Report #7)
- Progress: updates 475/488, timesteps 1,945,600 / 2,000,000 (97%), FPS ~305, ending in ~5 min
- Train avg episode reward: 999 at ep 475. The last 16 readings (ep 395–470) range from 855 to 1,208 and average **~1,063** (was ~1,110)
- Net Energy 323.7 (316–330) · CO2 84,657 (67.5k–88.1k) · Tasks in Queue 767,096 (688k–805k, steady) · Dropped 0
- New evals: ep 400 = 890.5 (Energy 323.0, CO2 81.9k, Queue-sum 3.28M) · ep 425 = 926.9 (Energy 320.4, CO2 81.2k, Queue-sum 3.12M) · ep 450 = 1,054.1 (Energy 321.2, CO2 79.3k, Queue-sum 3.15M). Dropped 0
- **Saved checkpoint = still ep 250** (1,271.6; CO2 75.6k).
- Interpretation: A mild late softening in eval reward (890–1,054 vs ~1,100–1,270 mid-run) and eval CO2 (79–82k), much like seed 1's final stretch (936–1,029, CO2 78.6–80.2k). Cooling is steady, nothing is dropped and the queue-sum is flat at ~3.1–3.3M with no creep. Training finishes in a few minutes; the 10-day fixed evaluation then compares seed 2's best checkpoint (ep 250) with seed 1, the clone, the rule and the original HAPPO.

## HAPPO BC fine-tune July seed 2 — training finished (Report #8)
- **Finished at ~03:52** (488/488, 2,000,000 steps, ~1h54m at ~295 FPS)
- Final eval: ep 475 = 1,227.2 (Energy 322.2, CO2 76.5k, Queue-sum 3.19M, Dropped 0), the second-best eval of the run, but just below the ep 250 best
- Last training readings: ep 480–485 · Net Energy 323.4 · CO2 76,505 · Queue 723,893 · Dropped 0

### Training summary: seed 1 vs seed 2 (July)
| Metric | Seed 1 | Seed 2 |
|---|---|---|
| Best checkpoint | ep 75 (eval 1,234.1; CO2 76.2k) | **ep 250** (eval **1,271.6**; CO2 **75.6k**) |
| Eval energy, whole run | 321–324 | 320–323 |
| Eval CO2 range | 76.2k–80.2k | 75.6k–82.0k |
| Eval queue-sum | 3.3M → 4.45M (creep) | 2.8M → 3.4M (flat) |
| Tasks dropped | 0 | 0 |
| Late phase | flat, slight softening | dip at ep 400–425, recovered by ep 475 |

- Interpretation: The two seeds behave the same where it matters (efficient cooling throughout, 0 dropped, eval CO2 in the same band) and differ in detail: seed 2 found its best weights later and deferred less work all run. **10-day fixed evaluation started at 04:00.**

---

## Final result: 10-day fixed evaluation (California, July)

`eval_fixed_days.py --rule`: the same 10 July start days as every earlier July evaluation, fresh env per episode, deterministic best checkpoints. Raw data: `results/fixed_day_eval_ca_bc_finetune_s2.txt` / `.csv`.

| Policy | CO2 vs do-nothing | Per-day range | CO2 vs rule (mean) | Days beating the rule | Energy (MWh) | Queue left / Dropped |
|---|---|---|---|---|---|---|
| Do-nothing | — | — | — | — | 1,016.3 | 0 / 0 |
| BC + RL fine-tune, **seed 1** (ep 75) | **−12.19%** | −11.7% to −12.5% | −0.15% | **10 / 10** | 925.5 | 219 / 0 |
| BC clone, seed 2 (no RL) | −12.11% | −11.6% to −12.4% | −0.06% | 10 / 10 | 925.7 | 175 / 0 |
| **Carbon rule** | **−12.06%** | −11.6% to −12.4% | — | — | 925.6 | 171 / 0 |
| BC + RL fine-tune, **seed 2** (ep 250) | **−12.04%** | −11.6% to −12.3% | +0.02% | 2 / 10 | 925.5 | 198 / 0 |
| Original HAPPO (paper setup) | −9.08% | −9.0% to −9.1% | +3.39% | 0 / 10 | 923.9 | 0 / 0 |

### Seed 1 vs seed 2 (BC + RL fine-tune, July)
| Metric | Seed 1 | Seed 2 | **2-seed mean** | Difference between seeds |
|---|---|---|---|---|
| CO2 saved vs do-nothing | 12.19% | 12.04% | **12.12%** | 0.15 points |
| Gain over original HAPPO (−9.08%) | +3.11 points | +2.96 points | **+3.03 points** | 0.15 points |
| Margin vs rule (negative = better) | −0.15% | +0.02% | **−0.06%** | 0.17 points |
| Days beating the rule (of 10) | 10 | 2 | 6 | 8 days |
| Tasks dropped | 0 | 0 | 0 | — |

### Conclusions
1. **The main result holds across seeds.** Both seeds save about 12% CO2 (12.19% and 12.04%), a **+3.0-point improvement over the paper-style HAPPO** (−9.08%), with 0 tasks dropped and the same energy. The two seeds differ by only 0.15 points, against a 3-point gain, so the improvement over the paper's method is robust.
2. **"Beats the rule" does NOT hold up across seeds.** Seed 1 beat the rule on 10/10 days, while seed 2 was marginally *worse* than the rule (better on only 2/10 days, +0.02% CO2). The 2-seed average is a 0.06% edge, which is smaller than the gap between the two seeds. The honest claim is that **RL fine-tuning matches the carbon-aware rule** (and the cloned network), not that it beats it.
3. **Training-time evals were misleading again.** Seed 2's best checkpoint looked like the strongest July result during training (eval CO2 75.6k on 5 random days), yet on the 10 fixed days it came out slightly behind seed 1 and even behind its own starting clone (−12.11%). Random-day evals are too noisy to choose between policies that differ by ~0.1%, which is another reason the fixed-day evaluation is essential.
4. **Most of the gain comes from imitating the rule.** Seed 2's clone alone (−12.11%) beat the rule on 10/10 days, and RL fine-tuning moved it slightly backwards. Together with January (clone ≈ fine-tune ≈ rule), the evidence across 3 fine-tune runs is that RL *preserves* the rule-level policy, with run-to-run differences of ±0.1%, rather than reliably improving it.

### What to write in the paper
- **Headline:** warm-starting HAPPO from a carbon-aware heuristic with a team reward improves CO2 savings from **9.1% to 12.1%** (2-seed mean, July), and from 9.0% to 13.3% in January, with 0 dropped tasks.
- **Fair framing:** the learned policy **matches** a strong hand-written heuristic (within ±0.15%) and finally makes the battery and load-shifting agents useful. RL fine-tuning adds no reliable gain beyond the heuristic.
- **Still needed:** a 3rd seed of this method and 2 more seeds of the original HAPPO baseline, so both sides of the +3-point comparison have error bars.
