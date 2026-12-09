# Table 2 main leaderboard (with statistical tests)

Full OrthoBench-VG-lite set, 4,631 items × 7 models, non-thinking mode, parser v3.2.
95% CIs in brackets (Wilson or 5,000 bootstrap resamples). **Bold** = best in the column.

| Model | T1 Acc | Sens/Spec | T2 mF1@.5 | T3 Set-F1 | T4 Acc | T4 QWK | T5 Cnt | T5 Lvl | T6 MAE(mo) | Unparsed |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-vl-flash | 68.6 [65.4,71.5] | 73%/64% | 0.055 [0.042, 0.070] | 0.205 [0.184, 0.227] | 23.8 | 0.062 [0.014, 0.110] | 9.5 | 25.3 | 42.7 | 1 |
| qwen3-vl-plus | 53.4 [50.2,56.7] | 89%/20% | 0.034 [0.023, 0.045] | 0.209 [0.188, 0.231] | 26.8 | 0.176 [0.129, 0.222] | 10.1 | 23.7 | 47.1 | 0 |
| GLM-4.6V | 53.1 [49.8,56.4] | 89%/19% | 0.025 [0.016, 0.035] | **0.223 [0.203, 0.246]** | 30.4 | 0.217 [0.157, 0.276] | 13.9 | 30.7 | 50.3 | 0 |
| GLM-4.5V | 67.3 [64.2,70.3] | 82%/53% | 0.017 [0.013, 0.023] | 0.219 [0.196, 0.240] | 33.5 | **0.355 [0.304, 0.404]** | 24.1 | 34.8 | 52.8 | 0 |
| ERNIE-4.5-Turbo-VL | 57.4 [54.2,60.6] | 81%/35% | 0.011 [0.005, 0.018] | 0.169 [0.149, 0.190] | 25.9 | 0.192 [0.140, 0.243] | **24.8** | 36.1 | 43.8 | 5 |
| DeepSeek-V4.1-Flash | 61.4 [58.2,64.6] | 78%/45% | 0.025 [0.016, 0.035] | 0.221 [0.200, 0.243] | 22.9 | 0.263 [0.222, 0.307] | 8.9 | 31.6 | 42.3 | 0 |
| Ling-3.0-Flash-VL | **70.0 [66.9,72.9]** | 59%/80% | **0.075 [0.060, 0.091]** | 0.186 [0.166, 0.207] | 29.3 | 0.321 [0.274, 0.370] | 7.0 | 34.9 | **33.1** | 16 |

## Key paired tests (cited in the paper)

- T1 Ling vs qwen-flash (paired McNemar): b (only Ling correct)=122, c (only qwen correct)=109, p=0.429859
- T2 micro-F1@0.5 Ling−qwen-flash = 0.0198 ([0.0004, 0.0391])
- T6 MAE Ling vs deepseek (paired Wilcoxon): z=-4.293, p=1.8e-05

## T1 vs the majority-class baseline (exact binomial, one-sided) and T6 vs the constant mean (paired Wilcoxon)

| Model | T1 p (vs majority) | T6 MAE | Mean baseline | T6 p (vs mean) |
|---|---|---|---|---|
| qwen3-vl-flash | 0 | 42.7 | 43.0 | 0.231 |
| qwen3-vl-plus | 0.109 | 47.1 | 43.0 | 0.00672 |
| GLM-4.6V | 0.151 | 50.3 | 43.0 | 0.0338 |
| GLM-4.5V | 0 | 52.8 | 43.0 | 4.8e-05 |
| ERNIE-4.5-Turbo-VL | 0.000135 | 43.8 | 43.0 | 0.891 |
| DeepSeek-V4.1-Flash | 0 | 42.3 | 43.0 | 0.26 |
| Ling-3.0-Flash-VL | 0 | 33.1 | 43.0 | 0 |