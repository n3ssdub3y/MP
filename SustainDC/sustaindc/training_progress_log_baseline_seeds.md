# Original (paper-style) HAPPO baseline, seeds 2 and 3, California July

**Purpose:** put error bars on the baseline side of the main comparison. Our method (warm start + team reward + fine-tune) saves **12.12% CO2** in July (2-seed mean: 12.19% / 12.04%). The paper-style HAPPO baseline saved **9.08%** with seed 1 only. These two runs repeat that baseline with seeds 2 and 3, so both sides of the "+3 points" claim have more than one run.

**Setup (identical to `happo_2M_matched` seed 1, only `--seed` differs):** HAPPO, CA, July (month 6), 2,000,000 steps, 4 rollout / 2 eval threads, lr 3e-4, critic lr 3e-4, clip 0.25, entropy 0.01, 1 mini-batch, `[16,16,16]`, orthogonal init, 5-episode evals every 25 episodes, **default SustainDC rewards** (`default_ls/dc/bat_reward`), `individual_reward_weight 0.8`, `state_type EP`. A config diff against seed 1 shows only the seed plus three new keys the default reward doesn't use (`co2_reward_scale`, `arb_reward_scale`, and `state_type` = EP, the original default).

| Seed | Run dir | Terminal tab |
|---|---|---|
| 2 | `results/sustaindc/ca/happo/happo_2M_matched/seed-00002-2026-11-29-01-26-18` | c8, "CA HAPPO baseline seed 2" |
| 3 | `results/sustaindc/ca/happo/happo_2M_matched/seed-00003-2026-11-29-01-26-18` | c9, "CA HAPPO baseline seed 3" |

Both started at 01:26 and run **in parallel** (16 CPU cores, 1 GPU) at single-run speed (~330 FPS each), so both should finish around 03:20.
- Chart data: `results/run_metrics/ca_happo_default_s2/` and `ca_happo_default_s3/` (seed 1: `ca_happo_default/`)

**At the end:** a 10-day fixed July evaluation (same days as every July result) of seeds 2 and 3's best checkpoints with seed 1, both fine-tune seeds and the rule. Then a 3-seed baseline vs 2-seed method summary (mean, spread, gap).

**What to expect:** seed 1 learned the efficient cooling setpoint around ep 100 and ended at −9.08% (cooling only; battery idle, no load shifting). If seeds 2–3 land within ~0.1–0.3 points of that, the +3-point gain is clearly real.

---

## Baseline seeds 2 & 3 — 01:33 (baseline)
| | Seed 2 | Seed 3 |
|---|---|---|
| Progress | 5/488 (1%), FPS ~330 | 5/488 (1%), FPS ~325 |
| Train avg episode reward | 262.6 | 142.9 |
| Net Energy / CO2 | 353.8 / 95,334 | 344.6 / 92,126 |
| Tasks in Queue / Dropped | 709,232 / 0 | 831,041 / 0 |

- Running in parallel costs no speed: both are at ~325–330 FPS, the same as single runs. **ETA ~03:20 for both.**
- Both start the way baseline seed 1 did (energy ~345–355, before the cooling agent learns the efficient setpoint).

## Training finished — 04:01
Both seeds finished 488/488 at ~03:55 with no errors. The watchdog found no problems in any check.

### Training summary: baseline seeds 1, 2, 3 (paper-style HAPPO, July)
| Metric | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| First eval with 0 dropped | ep 100 | ep 100 | ep 100 |
| Best checkpoint (saved) | ep 200 (eval 319.1; energy 319.6; CO2 80.2k) | **ep 100** (321.0; 319.7; 83.2k) | **ep 100** (458.2; 322.6; 79.5k) |
| Eval energy after learning cooling | ~320–325 | ~320–323 | ~320–323 |
| Final eval (ep 475) | 81.3; energy 321.8; CO2 83.1k; queue-sum 194k | 160.0; 322.5; 80.4k; queue-sum 0 | 186.7; 321.7; 82.4k; queue-sum 0 |
| Late over-deferral (max eval queue-sum after ep 150) | 463k | **0** | **6.31M** (spike), back to 0 at the end |
| Tasks dropped after ep 75 | 0 | 0 | 0 |

- All three seeds follow the same path: a "defer everything" phase (~6–10k dropped in evals) until ep 75, then 0 dropped from ep 100 and the efficient cooling setpoint (eval energy ~320–323) from early on. Their late phases differ: seed 2 never over-defers, seed 3 has one large spike, and seed 1 creeps up moderately. That spread is what the seeds are meant to show.
- **10-day fixed evaluation started at 04:01**: 3 baseline seeds and 2 seeds of our method, on the same July days, with the rule.

---

## Final result: 10-day fixed evaluation (California, July)

`eval_fixed_days.py --rule`: the same 10 July start days as every July result, fresh env per episode, deterministic best checkpoints. Raw data: `results/fixed_day_eval_ca_baseline_seeds.txt` / `.csv`.

| Policy | CO2 saved vs do-nothing | Per-day range | Days beating the rule | Energy (MWh) | Queue left / Dropped |
|---|---|---|---|---|---|
| **Our method, seed 1** (warm start + team reward + fine-tune) | **12.19%** | 11.7–12.5% | 10 / 10 | 925.5 | 219 / 0 |
| Carbon rule (hand-written) | 12.06% | 11.6–12.4% | — | 925.6 | 171 / 0 |
| **Our method, seed 2** | **12.04%** | 11.6–12.3% | 2 / 10 | 925.5 | 198 / 0 |
| Paper-style HAPPO, seed 3 | 9.80% | 9.7–9.9% | 0 / 10 | 924.2 | 192 / 0 |
| Paper-style HAPPO, seed 2 | 9.78% | 9.7–9.9% | 0 / 10 | 923.9 | 389 / 0 |
| Paper-style HAPPO, seed 1 | 9.08% | 9.0–9.2% | 0 / 10 | 923.9 | 0 / 0 |

**What the new baseline seeds actually do (deterministic, 1 fixed day):**

| Agent | Baseline seed 1 (from earlier) | Baseline seed 2 | Baseline seed 3 | Our method |
|---|---|---|---|---|
| Cooling (action 0) | 100% | 100% | 100% | 100% |
| Load shifting (defer / nothing / run queue) | 0% / 100% / 0% | **56% / 7% / 37%** | **40% / 0% / 60%** | ~44% / 12% / 44% |
| Battery (charge / discharge / idle) | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% | **~41% / 41% / 18%** |

### The comparison the paper needs
| | Paper-style HAPPO (3 seeds) | Our method (2 seeds) |
|---|---|---|
| CO2 saved, mean | **9.55%** | **12.12%** |
| Sample std across seeds | ±0.41 | ±0.11 |
| Range across seeds | 9.08–9.80% | 12.04–12.19% |
| Tasks dropped | 0 | 0 |

- **Gap: +2.57 percentage points** (12.12 − 9.55). That's about **6× the baseline's seed-to-seed std** and 24× ours. Even the *worst* run of our method beats the *best* baseline run by 2.24 points, so the two groups don't overlap at all.
- The 2-point target still holds against the averaged baseline.

### Conclusions (these update earlier statements)
1. **The improvement is real and robust, but smaller than the single-seed estimate.** With one baseline seed we reported +3.0 points. With three, the baseline averages 9.55% and the gain is **+2.6 points**. Seed 1 was the weakest baseline run.
2. **Correction to earlier logs:** "the paper-style HAPPO never shifts load" was true for seed 1 only. **Seeds 2 and 3 did learn load shifting** under the default reward (deferring 40–56% of steps and running the queue 37–60%), worth about +0.7 points (9.8% vs 9.1%). What **none** of the three baseline seeds learned is the **battery**: it is stuck on action 1 (discharge) 100% of the time, which does nothing once the battery is empty. The battery is where most of our method's remaining advantage comes from.
3. **Our method is also more consistent:** its spread across seeds (±0.11) is a quarter of the baseline's (±0.41), because warm-starting from the rule removes most of the luck of exploration.
4. **Versus the rule:** unchanged. Our method matches the hand-written rule (2-seed mean 12.12% vs 12.06%), winning clearly with seed 1 and tying with seed 2. Don't claim it beats the rule.

### Paper-ready summary sentence
> "On California July data (10 fixed evaluation days), warm-starting HAPPO from a carbon-aware heuristic with a team reward saves **12.1 ± 0.1%** CO2 relative to a no-control baseline (2 seeds), against **9.6 ± 0.4%** for HAPPO trained with SustainDC's default setup (3 seeds), a **+2.6-point** improvement with zero dropped tasks. The gain comes mainly from the battery agent, which the default setup never learns to use."

**Remaining for a fully balanced comparison:** one more seed of our method (3 vs 3), and the same baseline seeds for January if January results go in the paper.
