# DGM 技能进化 · 结果汇总（evolve_state）

- 噪声下限：**0.1050**（accept 门槛 0.2100）

**分支判定：** 分支 1（进化无效）：源模型未超过 accept 门槛 → 主结论写「开放式技能进化不优于教科书基线」

## 表 A｜进化归档

| 候选 | 代 | parent | 变异 | z | accepted |
|---|---|---|---|---|---|
| gen0_seed | 0 | — | seed | +0.0052 | 是 |
| gen1_c0 | 1 | gen0_seed | llm:add_view_step|The model frequently hallucina | +0.0040 | 否 |
| gen1_c1 | 1 | gen1_c0 | llm:add_selfcheck_step|The model frequently misi | -0.4464 | 否 |
| gen2_c0 | 2 | gen1_c0 | llm:add_selfcheck_step|The model hallucinates ab | +0.0076 | 否 |
| gen2_c1 | 2 | gen0_seed | llm:add_view_step|The model fails to correctly i | -0.0031 | 否 |
| gen3_c0 | 3 | gen1_c1 | llm:add_selfcheck_step|The model consistently fa | -0.3533 | 否 |
| gen3_c1 | 3 | gen0_seed | llm:add_view_step|The model frequently hallucina | +0.0135 | 否 |
| gen4_c0 | 4 | gen3_c1 | llm:set_answer_contract|The model incorrectly ha | -0.0525 | 否 |
| gen4_c1 | 4 | gen1_c0 | llm:set_abstain|The model is overconfident in it | -0.0538 | 否 |
| gen5_c0 | 5 | gen0_seed | llm:set_gate|The model often hallucinates abnorm | -0.4852 | 否 |
| gen5_c1 | 5 | gen3_c0 | llm:remove_step|The model is overconfident in it | -0.3585 | 否 |
| gen6_c0 | 6 | gen3_c1 | llm:add_view_step|The model hallucinates abnorma | -0.0199 | 否 |

accepted：1 个；best = `gen0_seed`

## 表 B｜迁移矩阵

| 模型 | 角色 | n | Δz | p05 | retention | 负迁移 |
|---|---|---|---|---|---|---|
| glm-4.6v | source | 1798 | +0.0083 | -0.0278 | 1.0 | 否 |
| qwen3-vl-plus | cross-family | 1800 | +0.0434 | +0.0044 | 5.229 | 否 |
| deepseek-flash | cross-family | 1800 | -0.0172 | -0.0529 | -2.072 | 是 |
| ling-3.0-flash-vl | cross-family | 1768 | -0.0081 | -0.0472 | -0.976 | 是 |
| internvl3-38b | cross-family-supplementary | 1736 | +0.0592 | +0.0253 | — | 否 |
| glm-4.5v | same-family | 1800 | +0.0302 | -0.0099 | — | 否 |

## 表 C｜机制诊断（H3）

| 模型 | 臂 | n | Δz | p05 |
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

| 模型 | Δintact | ΔS2 | 遮挡落差 | 判决 |
|---|---|---|---|---|
| qwen3-vl-plus | 0.1176 | 0.0591 | 0.0 | 先验捷径为主（ΔS2/Δintact=0.50） |
| glm-4.6v | 0.0106 | 0.1266 | 0.117 | 先验捷径为主（ΔS2/Δintact=11.94） |
