# 迁移矩阵

- best = `gen3_c1`，skill_id = `gen3_c1`

| 模型 | 角色 | n | Δz | p05 | retention | 负迁移 |
|---|---|---|---|---|---|---|
| glm-4.6v | source | 1798 | +0.0083 | -0.0278 | 1.0 | 否 |
| qwen3-vl-plus | cross-family | 1800 | +0.0434 | +0.0044 | 5.229 | 否 |
| deepseek-flash | cross-family | 1800 | -0.0172 | -0.0529 | -2.072 | 是 |
| ling-3.0-flash-vl | cross-family | 1768 | -0.0081 | -0.0472 | -0.976 | 是 |
| internvl3-38b | cross-family-supplementary | 1736 | +0.0592 | +0.0253 | — | 否 |
| glm-4.5v | same-family | 1800 | +0.0302 | -0.0099 | — | 否 |
