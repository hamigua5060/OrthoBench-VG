# IIU profile summary (all models × arms with records)
30 model × arm combinations. Intact arm = OrthoBench-VG-lite-base (existing records, no new calls).

## qwen3-vl-plus × S1-occlude-lesion
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | 0.0448 | 0.1159 |  |  | 0.92 (87.4, 95.0) | mF1 0.0448→0.1159; mIoU 0.2639→0.345 |

## qwen3-vl-plus × S1-occlude-random
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | 0.0448 | 0.0405 |  |  | 0.66 (59.2, 72.2) | mF1 0.0448→0.0405; mIoU 0.2639→0.2602 |

## qwen3-vl-plus × S2-textonly
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 200 | 0.53 | 0.515 | 0.015 | 0.0309 | 0.125 (8.6, 17.8) | McNemar p=0.690038; KL=0.04541 |
| T2 | 200 | 0.0448 | 0.0 |  |  | 0.69 (62.3, 75.0) | mF1 0.0448→0.0; mIoU 0.2639→None |
| T3 | 200 | 0.1938 | 0.1918 |  |  | 0.03 (1.4, 6.4) | setF1 0.1938→0.1918; collapse 0.97→1.0 |
| T4 | 160 | 0.25 | 0.2 | 0.05 | 0.0625 | 0.7438 (67.1, 80.5) | McNemar p=0.358143; QWK 0.16558435071033217→0.12472401524420262; KL=0.30644 |
| T5 | 194 | 0.201 | 0.1237 | 0.0773 | 0.0882 | 0.6495 (58.0, 71.3) | McNemar p=0.004077; POR 11/54=0.2037→7/54=0.1296; KL=0.2122 |
| T6 | 150 | 50.91 | 100.28 |  |  | 1.0 (97.5, 100.0) | |Δanchor|=142.0mo; MAE 50.91→100.28 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.690038 → p_holm=0.716286
- T4-mcnemar: p_raw=0.358143 → p_holm=0.716286
- T5-mcnemar: p_raw=0.004077 → p_holm=0.012231
- T6-wilcoxon: p_raw=0.0 → p_holm=0.0

## qwen3-vl-plus × S4-grid
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | — | grid accuracy 0.82 (76.1, 86.7) | reformatted task | — | — | top cells: [('B2', 188), ('C2', 11), ('A2', 1)] |

## qwen3-vl-plus × S3-P2-mcq
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 200 | 0.53 | 0.545 | -0.015 | -0.033 | 0.135 (9.4, 18.9) | McNemar p=0.701108; KL=0.01302 |
| T4 | 200 | 0.255 | 0.27 | -0.015 | -0.0205 | 0.245 (19.1, 30.9) | McNemar p=0.677639; QWK 0.16689161002183983→0.1907759031046703; KL=0.00511 |
| T5 | 200 | 0.2 | 0.49 | -0.29 | -0.5686 | 0.725 (65.9, 78.2) | McNemar p=0.0; POR 13/60=0.2167→0/60=0.0; KL=0.14234 |
| T6 | 200 | 50.4 | 15.66 |  |  | 0.99 (96.4, 99.7) | |Δanchor|=15.5mo; MAE 50.4→15.66 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.701108 → p_holm=1.0
- T4-mcnemar: p_raw=0.677639 → p_holm=1.0
- T5-mcnemar: p_raw=0.0 → p_holm=0.0
- T6-wilcoxon: p_raw=0.0 → p_holm=0.0

## GLM-4.6V × S1-occlude-lesion
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | 0.0338 | 0.0295 |  |  | 0.975 (94.3, 98.9) | mF1 0.0338→0.0295; mIoU 0.1859→0.1768 |

## GLM-4.6V × S1-occlude-random
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | 0.0338 | 0.0253 |  |  | 0.96 (92.3, 98.0) | mF1 0.0338→0.0253; mIoU 0.1859→0.1729 |

## GLM-4.6V × S2-textonly
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 200 | 0.535 | 0.515 | 0.02 | 0.0412 | 0.12 (8.2, 17.2) | McNemar p=0.541256; KL=0.04351 |
| T2 | 200 | 0.0338 | 0.0184 |  |  | 1.0 (98.1, 100.0) | mF1 0.0338→0.0184; mIoU 0.1859→0.2038 |
| T3 | 200 | 0.229 | 0.2485 |  |  | 0.675 (60.7, 73.6) | setF1 0.229→0.2485; collapse 0.535→0.965 |
| T4 | 197 | 0.2741 | 0.1777 | 0.0964 | 0.1173 | 0.665 (59.6, 72.7) | McNemar p=0.022575; QWK 0.061803631106009616→0.14786104191584448; KL=0.1293 |
| T5 | 200 | 0.225 | 0.17 | 0.055 | 0.0663 | 0.645 (57.7, 70.8) | McNemar p=0.03469; POR 1/60=0.0167→0/60=0.0; KL=0.14999 |
| T6 | 200 | 53.31 | 106.25 |  |  | 0.935 (89.2, 96.2) | |Δanchor|=108.0mo; MAE 53.31→106.25 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.541256 → p_holm=0.541256
- T4-mcnemar: p_raw=0.022575 → p_holm=0.067725
- T5-mcnemar: p_raw=0.03469 → p_holm=0.06938
- T6-wilcoxon: p_raw=0.0 → p_holm=0.0

## GLM-4.6V × S4-grid
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | — | grid accuracy 0.79 (72.8, 84.1) | reformatted task | — | — | top cells: [('B2', 183), ('C2', 5), ('B1', 5)] |

## GLM-4.6V × S3-P2-mcq
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 200 | 0.535 | 0.585 | -0.05 | -0.1205 | 0.15 (10.7, 20.6) | McNemar p=0.098737; KL=0.01239 |
| T4 | 200 | 0.275 | 0.32 | -0.045 | -0.0662 | 0.58 (51.1, 64.6) | McNemar p=0.305677; QWK 0.06485782398191153→0.12118209623917608; KL=0.04448 |
| T5 | 200 | 0.225 | 0.46 | -0.235 | -0.4352 | 0.62 (55.1, 68.4) | McNemar p=0.0; POR 1/60=0.0167→0/60=0.0; KL=0.14934 |
| T6 | 200 | 53.31 | 20.36 |  |  | 0.99 (96.4, 99.7) | |Δanchor|=12.0mo; MAE 53.31→20.36 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.098737 → p_holm=0.197474
- T4-mcnemar: p_raw=0.305677 → p_holm=0.305677
- T5-mcnemar: p_raw=0.0 → p_holm=0.0
- T6-wilcoxon: p_raw=0.0 → p_holm=0.0

## GLM-4.5V × S1-occlude-lesion
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 195 | 0.0113 | 0.0036 |  |  | 1.0 (98.1, 100.0) | mF1 0.0113→0.0036; mIoU 0.3226→0.1776 |

## GLM-4.5V × S1-occlude-random
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 198 | 0.0113 | 0.0209 |  |  | 0.9949 (97.2, 99.9) | mF1 0.0113→0.0209; mIoU 0.3209→0.3333 |

## GLM-4.5V × S2-textonly
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 199 | 0.6683 | 0.5176 | 0.1508 | 0.3125 | 0.3417 (27.9, 41.0) | McNemar p=0.000358; KL=0.13616 |
| T2 | 197 | 0.0109 | 0.0023 |  |  | 1.0 (98.1, 100.0) | mF1 0.0109→0.0023; mIoU 0.3203→0.192 |
| T3 | 199 | 0.2139 | 0.1928 |  |  | 0.4422 (37.5, 51.2) | setF1 0.2139→0.1928; collapse 0.5578→1.0 |
| T4 | 198 | 0.3535 | 0.2677 | 0.0859 | 0.1172 | 0.8838 (83.2, 92.1) | McNemar p=0.092947; QWK 0.3948154616904904→0.19340209989085488; KL=0.37571 |
| T5 | 193 | 0.3109 | 0.1606 | 0.1503 | 0.179 | 0.7668 (70.2, 82.1) | McNemar p=1e-06; POR 1/56=0.0179→51/56=0.9107; KL=0.23364 |
| T6 | 199 | 49.53 | 67.66 |  |  | 0.9749 (94.3, 98.9) | |Δanchor|=18.0mo; MAE 49.53→67.66 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.000358 → p_holm=0.001074
- T4-mcnemar: p_raw=0.092947 → p_holm=0.092947
- T5-mcnemar: p_raw=1e-06 → p_holm=4e-06
- T6-wilcoxon: p_raw=0.001209 → p_holm=0.002418

## GLM-4.5V × S4-grid
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | — | grid accuracy 0.67 (60.2, 73.1) | reformatted task | — | — | top cells: [('B2', 122), ('C2', 35), ('A2', 14)] |

## GLM-4.5V × S3-P2-mcq
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 200 | 0.665 | 0.6 | 0.065 | 0.1625 | 0.175 (12.9, 23.4) | McNemar p=0.04096; KL=0.0082 |
| T4 | 200 | 0.355 | 0.32 | 0.035 | 0.0515 | 0.54 (47.1, 60.8) | McNemar p=0.410103; QWK 0.398482740045787→0.1259338834904048; KL=0.14194 |
| T5 | 200 | 0.305 | 0.57 | -0.265 | -0.6163 | 0.62 (55.1, 68.4) | McNemar p=0.0; POR 1/60=0.0167→0/60=0.0; KL=0.10336 |
| T6 | 200 | 49.46 | 15.57 |  |  | 0.975 (94.3, 98.9) | |Δanchor|=18.0mo; MAE 49.46→15.57 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.04096 → p_holm=0.08192
- T4-mcnemar: p_raw=0.410103 → p_holm=0.410103
- T5-mcnemar: p_raw=0.0 → p_holm=0.0
- T6-wilcoxon: p_raw=0.0 → p_holm=0.0

## ERNIE-4.5-Turbo-VL × S1-occlude-lesion
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | 0.013 | 0.0207 |  |  | 0.94 (89.8, 96.5) | mF1 0.013→0.0207; mIoU 0.1925→0.2014 |

## ERNIE-4.5-Turbo-VL × S1-occlude-random
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | 0.013 | 0.0043 |  |  | 0.845 (78.8, 88.9) | mF1 0.013→0.0043; mIoU 0.1925→0.1808 |

## ERNIE-4.5-Turbo-VL × S2-textonly
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 200 | 0.595 | 0.505 | 0.09 | 0.1818 | 0.55 (48.1, 61.7) | McNemar p=0.104613; KL=0.05008 |
| T2 | 200 | 0.013 | 0.0 |  |  | 1.0 (98.1, 100.0) | mF1 0.013→0.0; mIoU 0.1925→0.1042 |
| T3 | 200 | 0.185 | 0.1877 |  |  | 0.17 (12.4, 22.8) | setF1 0.185→0.1877; collapse 0.83→1.0 |
| T4 | 194 | 0.201 | 0.201 | 0.0 | 0.0 | 0.9433 (90.1, 96.8) | McNemar p=1.0; QWK 0.12496490801220284→0.10920475358861859; KL=0.49829 |
| T5 | 165 | 0.303 | 0.2242 | 0.0788 | 0.1016 | 0.7091 (63.6, 77.3) | McNemar p=0.053252; POR 0/40=0.0→1/40=0.025; KL=0.12484 |
| T6 | 178 | 40.16 | 91.04 |  |  | 0.9775 (94.4, 99.1) | |Δanchor|=90.0mo; MAE 40.16→91.04 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.104613 → p_holm=0.209226
- T4-mcnemar: p_raw=1.0 → p_holm=1.0
- T5-mcnemar: p_raw=0.053252 → p_holm=0.159756
- T6-wilcoxon: p_raw=0.0 → p_holm=0.0

## ERNIE-4.5-Turbo-VL × S4-grid
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | — | grid accuracy 0.645 (57.7, 70.8) | reformatted task | — | — | top cells: [('B2', 155), ('B1', 43), ('A2', 2)] |

## ERNIE-4.5-Turbo-VL × S3-P2-mcq
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 200 | 0.595 | 0.575 | 0.02 | 0.0471 | 0.19 (14.2, 25.0) | McNemar p=0.627103; KL=0.02472 |
| T4 | 199 | 0.2111 | 0.191 | 0.0201 | 0.0248 | 0.2462 (19.2, 31.1) | McNemar p=0.454498; QWK 0.14896650035637904→0.13925289195738677; KL=0.01817 |
| T5 | 198 | 0.303 | 0.4596 | -0.1566 | -0.2897 | 0.5758 (50.6, 64.3) | McNemar p=4.7e-05; POR 0/60=0.0→0/60=0.0; KL=0.09424 |
| T6 | 200 | 40.52 | 29.13 |  |  | 0.92 (87.4, 95.0) | |Δanchor|=0.0mo; MAE 40.52→29.13 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.627103 → p_holm=0.908996
- T4-mcnemar: p_raw=0.454498 → p_holm=0.908996
- T5-mcnemar: p_raw=4.7e-05 → p_holm=0.000188
- T6-wilcoxon: p_raw=5.6e-05 → p_holm=0.000188

## DeepSeek-V4.1-Flash × S1-occlude-lesion
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | 0.0352 | 0.0088 |  |  | 0.96 (92.3, 98.0) | mF1 0.0352→0.0088; mIoU 0.2249→0.1653 |

## DeepSeek-V4.1-Flash × S1-occlude-random
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | 0.0352 | 0.035 |  |  | 0.935 (89.2, 96.2) | mF1 0.0352→0.035; mIoU 0.2249→0.2174 |

## DeepSeek-V4.1-Flash × S2-textonly
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 200 | 0.635 | 0.515 | 0.12 | 0.2474 | 0.28 (22.2, 34.6) | McNemar p=0.001842; KL=0.10849 |
| T2 | 200 | 0.0352 | 0.0 |  |  | 0.905 (85.6, 93.8) | mF1 0.0352→0.0; mIoU 0.2249→None |
| T3 | 200 | 0.2217 | 0.1918 |  |  | 0.17 (12.4, 22.8) | setF1 0.2217→0.1918; collapse 0.83→1.0 |
| T4 | 163 | 0.2025 | 0.1902 | 0.0123 | 0.0152 | 0.908 (85.4, 94.3) | McNemar p=0.899076; QWK 0.269040998639295→0.008040951732320112; KL=0.42577 |
| T5 | 70 | 0.2571 | 0.1571 | 0.1 | 0.1186 | 0.8 (69.2, 87.7) | McNemar p=0.118469; POR 0/0=None→0/0=None; KL=0.23217 |
| T6 | 9 | 45.89 | 96.78 |  |  | 1.0 (70.1, 100.0) | |Δanchor|=132.0mo; MAE 45.89→96.78 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.001842 → p_holm=0.007368
- T4-mcnemar: p_raw=0.899076 → p_holm=0.899076
- T5-mcnemar: p_raw=0.118469 → p_holm=0.236938
- T6-wilcoxon: p_raw=0.037983 → p_holm=0.113949

## DeepSeek-V4.1-Flash × S4-grid
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | — | grid accuracy 0.655 (58.7, 71.7) | reformatted task | — | — | top cells: [('B2', 132), ('B1', 27), ('C2', 16)] |

## DeepSeek-V4.1-Flash × S3-P2-mcq
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 200 | 0.635 | 0.68 | -0.045 | -0.1406 | 0.215 (16.4, 27.7) | McNemar p=0.222053; KL=0.01315 |
| T4 | 200 | 0.195 | 0.28 | -0.085 | -0.1181 | 0.5 (43.1, 56.9) | McNemar p=0.018624; QWK 0.25818708159942105→0.24903757523179526; KL=0.02808 |
| T5 | 200 | 0.25 | 0.505 | -0.255 | -0.5152 | 0.745 (68.0, 80.0) | McNemar p=0.0; POR 10/60=0.1667→0/60=0.0; KL=0.1704 |
| T6 | 200 | 46.06 | 24.48 |  |  | 0.925 (88.0, 95.4) | |Δanchor|=60.0mo; MAE 46.06→24.48 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.222053 → p_holm=0.222053
- T4-mcnemar: p_raw=0.018624 → p_holm=0.037248
- T5-mcnemar: p_raw=0.0 → p_holm=0.0
- T6-wilcoxon: p_raw=0.0 → p_holm=0.0

## Ling-3.0-Flash-VL × S1-occlude-lesion
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | 0.0892 | 0.0223 |  |  | 0.97 (93.6, 98.6) | mF1 0.0892→0.0223; mIoU 0.2859→0.2182 |

## Ling-3.0-Flash-VL × S1-occlude-random
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | 0.0892 | 0.0619 |  |  | 0.92 (87.4, 95.0) | mF1 0.0892→0.0619; mIoU 0.2859→0.2842 |

## Ling-3.0-Flash-VL × S2-textonly
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 0 |  |  |  |  | — (no parseable pairs) |  |
| T2 | 200 | 0.0892 | 0.0 |  |  | 0.87 (81.6, 91.0) | mF1 0.0892→0.0; mIoU 0.2859→None |
| T3 | 200 | 0.1857 | 0.1918 |  |  | 0.925 (88.0, 95.4) | setF1 0.1857→0.1918; collapse 0.88→1.0 |
| T4 | 40 | 0.3 | 0.15 | 0.15 | 0.1765 | 0.275 (16.1, 42.8) | McNemar p=0.03125; QWK 0.3055555555555556→-0.032608695652173836; KL=0.0223 |
| T5 | 141 | 0.3475 | 0.0496 | 0.2979 | 0.3134 | 0.8936 (83.2, 93.4) | McNemar p=0.0; POR 9/33=0.2727→0/33=0.0; KL=0.32931 |
| T6 | 200 | 32.3 | 88.94 |  |  | 0.965 (93.0, 98.3) | |Δanchor|=108.0mo; MAE 32.3→88.94 |

Tests after Holm correction:
- T4-mcnemar: p_raw=0.03125 → p_holm=0.03125
- T5-mcnemar: p_raw=0.0 → p_holm=0.0
- T6-wilcoxon: p_raw=0.0 → p_holm=0.0

## Ling-3.0-Flash-VL × S4-grid
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T2 | 200 | — | grid accuracy 0.69 (62.3, 75.0) | reformatted task | — | — | top cells: [('B2', 145), ('B1', 17), ('C2', 10)] |

## Ling-3.0-Flash-VL × S3-P2-mcq
| task | n | intact | arm | IIU | normalised IIU | flip rate [CI] | extra |
|---|---|---|---|---|---|---|---|
| T1 | 193 | 0.6839 | 0.7461 | -0.0622 | -0.2449 | 0.1554 (11.1, 21.3) | McNemar p=0.042774; KL=0.00087 |
| T4 | 200 | 0.32 | 0.32 | 0.0 | 0.0 | 0.29 (23.2, 35.6) | McNemar p=1.0; QWK 0.30332025221570613→0.15091643874760152; KL=0.01887 |
| T5 | 200 | 0.275 | 0.55 | -0.275 | -0.6111 | 0.745 (68.0, 80.0) | McNemar p=0.0; POR 13/60=0.2167→0/60=0.0; KL=0.16526 |
| T6 | 200 | 32.3 | 16.9 |  |  | 0.885 (83.3, 92.2) | |Δanchor|=0.0mo; MAE 32.3→16.9 |

Tests after Holm correction:
- T1-mcnemar: p_raw=0.042774 → p_holm=0.085548
- T4-mcnemar: p_raw=1.0 → p_holm=1.0
- T5-mcnemar: p_raw=0.0 → p_holm=0.0
- T6-wilcoxon: p_raw=0.0 → p_holm=0.0
