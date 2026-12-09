# Mechanism diagnosis (pre-specified protocol)

Skill `gen3_c1`

| Model | Arm | n | Δz | p05 |
|---|---|---|---|---|
| qwen3-vl-plus | S2 | 468 | +0.0591 | -0.0003 |
| qwen3-vl-plus | S1_lesion | 73 | +0.0000 | -0.1934 |
| qwen3-vl-plus | S1_random | 73 | +0.0000 | +0.0000 |
| qwen3-vl-plus | S4_grid | 73 | -0.4674 | -0.6311 |
| glm-4.6v | S2 | 509 | +0.1266 | +0.0449 |
| glm-4.6v | S1_lesion | 73 | +0.1170 | +0.0000 |
| glm-4.6v | S1_random | 73 | +0.0000 | +0.0000 |
| glm-4.6v | T3_MCQ | 300 | -0.0583 | -0.1320 |
| glm-4.6v | S4_grid | 73 | +0.0440 | -0.1579 |

## H3 verdict

| Model | Δintact | ΔS2 | Occlusion drop | Verdict |
|---|---|---|---|---|
| qwen3-vl-plus | 0.1176 | 0.0591 | 0.0 | prior shortcut dominant (ΔS2/Δintact=0.50) |
| glm-4.6v | 0.0106 | 0.1266 | 0.117 | prior shortcut dominant (ΔS2/Δintact=11.94) |
