# DGM skill evolution: results (arm2)

- Noise floor: **0.1050** (accept threshold 0.2100)

**Branch decision:** Branch 1 (evolution ineffective): the source model did not pass the accept threshold → main conclusion: open-ended skill evolution is not better than the textbook baseline

## Table A | Evolution archive

| Candidate | Generation | parent | Mutation | z | accepted |
|---|---|---|---|---|---|
| gen0_seed | 0 | — | seed | -0.0620 | yes |
| gen1_c0 | 1 | gen0_seed | llm:add_view_step|The model fails to identify su | -0.0400 | no |
| gen1_c1 | 1 | gen1_c0 | llm:add_selfcheck_step|The model often makes err | -0.0204 | no |
| gen2_c0 | 2 | gen1_c1 | fallback | -0.0129 | no |
| gen2_c1 | 2 | gen0_seed | fallback | +0.0291 | no |
| gen3_c0 | 3 | gen1_c1 | llm:set_answer_contract|The model often provides | -0.0803 | no |
| gen3_c1 | 3 | gen0_seed | llm:add_view_step|The model struggles with preci | +0.0057 | no |
| gen4_c0 | 4 | gen3_c1 | llm:remove_step|The third step is redundant and  | -0.0332 | no |
| gen4_c1 | 4 | gen1_c0 | llm:set_abstain|Allowing abstention may reduce f | +0.0072 | no |
| gen5_c0 | 5 | gen0_seed | llm:set_gate|The model often parses correctly bu | -0.4852 | no |
| gen5_c1 | 5 | gen2_c1 | llm:add_view_step|The model makes errors in iden | -0.0221 | no |
| gen6_c0 | 6 | gen4_c0 | fallback | -0.0742 | no |
| gen6_c1 | 6 | gen1_c0 | llm:add_view_step|The model makes errors in iden | -0.0134 | no |

accepted: 1; best = `gen0_seed`

## Table B | Transfer matrix

| Model | Role | n | Δz | p05 | retention | Negative transfer |
|---|---|---|---|---|---|---|
| glm-4.6v | source | 1798 | +0.0083 | -0.0278 | 1.0 | no |
| qwen3-vl-plus | cross-family | 1800 | +0.0434 | +0.0044 | 5.229 | no |
| deepseek-flash | cross-family | 1800 | -0.0172 | -0.0529 | -2.072 | yes |
| ling-3.0-flash-vl | cross-family | 1768 | -0.0081 | -0.0472 | -0.976 | yes |

## Table C | Mechanism diagnosis (H3)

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

| Model | Δintact | ΔS2 | Occlusion drop | Verdict |
|---|---|---|---|---|
| qwen3-vl-plus | 0.1176 | 0.0591 | 0.0 | prior shortcut dominant (ΔS2/Δintact=0.50) |
| glm-4.6v | 0.0106 | 0.1266 | 0.117 | prior shortcut dominant (ΔS2/Δintact=11.94) |
