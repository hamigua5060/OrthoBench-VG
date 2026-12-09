# Further statistics (companion to Table 2)

## A. T1 pairwise McNemar (p value; <0.05 = significant difference)

| Pair | p | only A correct / only B correct |
|---|---|---|
| qwen3-vl-flash vs qwen3-vl-plus | 0 | 220/84 |
| qwen3-vl-flash vs glm-4.6v | 0 | 235/96 |
| qwen3-vl-flash vs ernie-4.5-turbo-vl | 0 | 191/91 |
| qwen3-vl-plus vs glm-4.5v | 0 | 61/186 |
| qwen3-vl-plus vs ling-3.0-flash-vl | 0 | 138/283 |
| glm-4.6v vs glm-4.5v | 0 | 69/197 |
| glm-4.6v vs ling-3.0-flash-vl | 0 | 145/293 |
| glm-4.5v vs ernie-4.5-turbo-vl | 0 | 175/86 |

Significant pairs (p<0.05): 17/21.

## B. T4 QWK pairwise differences (bootstrap 2,000; significant = CI excludes 0)

| Pair | QWK difference | CI95 | Significant |
|---|---|---|---|
| qwen3-vl-flash vs glm-4.5v | -0.292 | [-0.352,-0.232] | ✓ |
| qwen3-vl-flash vs ling-3.0-flash-vl | -0.261 | [-0.314,-0.211] | ✓ |
| qwen3-vl-flash vs deepseek-flash | -0.201 | [-0.273,-0.127] | ✓ |
| qwen3-vl-plus vs glm-4.5v | -0.178 | [-0.237,-0.121] | ✓ |
| glm-4.5v vs ernie-4.5-turbo-vl | +0.162 | [0.095,0.233] | ✓ |
| qwen3-vl-flash vs glm-4.6v | -0.157 | [-0.229,-0.090] | ✓ |
| qwen3-vl-plus vs ling-3.0-flash-vl | -0.146 | [-0.190,-0.100] | ✓ |
| glm-4.6v vs glm-4.5v | -0.138 | [-0.207,-0.071] | ✓ |
| ernie-4.5-turbo-vl vs ling-3.0-flash-vl | -0.131 | [-0.202,-0.063] | ✓ |
| qwen3-vl-flash vs ernie-4.5-turbo-vl | -0.128 | [-0.203,-0.048] | ✓ |
| qwen3-vl-flash vs qwen3-vl-plus | -0.116 | [-0.164,-0.069] | ✓ |
| glm-4.6v vs ling-3.0-flash-vl | -0.105 | [-0.166,-0.044] | ✓ |
| glm-4.5v vs deepseek-flash | +0.091 | [0.028,0.153] | ✓ |
| qwen3-vl-plus vs deepseek-flash | -0.087 | [-0.151,-0.021] | ✓ |
| ernie-4.5-turbo-vl vs deepseek-flash | -0.070 | [-0.125,-0.015] | ✓ |
| deepseek-flash vs ling-3.0-flash-vl | -0.057 | [-0.116,0.004] |  |
| glm-4.6v vs deepseek-flash | -0.046 | [-0.115,0.023] |  |
| qwen3-vl-plus vs glm-4.6v | -0.041 | [-0.104,0.023] |  |
| glm-4.5v vs ling-3.0-flash-vl | +0.033 | [-0.018,0.084] |  |
| glm-4.6v vs ernie-4.5-turbo-vl | +0.024 | [-0.047,0.092] |  |
| qwen3-vl-plus vs ernie-4.5-turbo-vl | -0.015 | [-0.088,0.056] |  |

Significant pairs: 15/21.

## C. Collapse (share of the most frequent answer)

| Model | T1 | T3 | T4 | T5 | T6 |
|---|---|---|---|---|---|
| qwen3-vl-flash | abnormal(54%) | ["23r-m/2.1", "23u-e/7"](100%) | 0(67%) | L5(16%) | 90.0(5%) |
| qwen3-vl-plus | abnormal(84%) | ["23r-m/2.1", "23u-e/7"](97%) | 0(51%) | L5(18%) | 138.0(5%) |
| glm-4.6v | abnormal(85%) | ["23r-m/2.1", "23u-e/7"](58%) | 2(39%) | L5(21%) | 144.0(50%) |
| glm-4.5v | abnormal(64%) | ["23r-m/2.1", "23u-e/7"](60%) | 0(56%) | L5(16%) | 180.0(8%) |
| ernie-4.5-turbo-vl | abnormal(73%) | ["23r-e/2.1", "23u-e/7"](83%) | 2(75%) | L5(17%) | 132.0(18%) |
| deepseek-flash | abnormal(66%) | ["23r-m/2.1", "23u-e/7"](84%) | 3(56%) | L5(17%) | 156.0(32%) |
| ling-3.0-flash-vl | normal(61%) | ["23r-e/2.1", "23u-e/7"](87%) | 0(59%) | L5(16%) | 156.0(19%) |

## D/E. Prior override rate (POR) and T6 anchoring

| Model | T5 POR (pred ≥23) | T6 POR (pred in mean band) | T6 median prediction | GT mean |
|---|---|---|---|---|
| qwen3-vl-flash | 20.5% | 18.5% | 102 | 118 |
| qwen3-vl-plus | 21.8% | 14.6% | 144 | 118 |
| glm-4.6v | 1.3% | 9.9% | 144 | 118 |
| glm-4.5v | 1.9% | 8.4% | 156 | 118 |
| ernie-4.5-turbo-vl | 0.0% | 4.3% | 132 | 118 |
| deepseek-flash | 19.9% | 2.1% | 75 | 118 |
| ling-3.0-flash-vl | 26.3% | 16.4% | 132 | 118 |