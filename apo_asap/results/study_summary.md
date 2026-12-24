# ASAP Automated Essay Scoring APO Study Report

## 1. Cross-Method Comparison (Pooled & Fold-Mean Macro-QWK, 95% Set-Stratified Bootstrap CI)

| Cell | N | Macro-QWK (95% CI) | Fold Mean ± SD | Soft QWK | Within-Band | Exact | NormMAE | Invalid JSON | Total Tokens |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| RB_L0_naive | 256 | 0.3528 [0.2769, 0.4137] | 0.3526 ± 0.0643 | 0.9150 | 37.1% | 28.9% | 0.2221 | 0.0% | 396,030 |
| RB_L1_defs | 256 | 0.4553 [0.3703, 0.5136] | 0.4521 ± 0.0703 | 0.9306 | 42.2% | 33.2% | 0.1985 | 0.0% | 456,979 |
| RB_L2_nodiag | 256 | 0.4584 [0.3569, 0.5249] | 0.4609 ± 0.0822 | 0.9336 | 48.8% | 35.2% | 0.1855 | 0.0% | 643,899 |
| RB_L3_expert | 256 | 0.5437 [0.4540, 0.6004] | 0.5246 ± 0.0597 | 0.9450 | 49.2% | 34.4% | 0.1704 | 0.0% | 814,033 |
| RB_L3_no_ling | 256 | 0.5093 [0.4127, 0.5678] | 0.4879 ± 0.0934 | 0.9475 | 46.1% | 29.3% | 0.1746 | 0.0% | 728,311 |
| RB_L3_no_anchors | 256 | 0.5268 [0.4376, 0.5797] | 0.5165 ± 0.0810 | 0.9419 | 45.3% | 31.6% | 0.1829 | 0.0% | 764,702 |
| GEPA_L0_naive | 256 | 0.4794 [0.3718, 0.5474] | 0.4683 ± 0.0843 | 0.9451 | 49.2% | 37.1% | 0.1703 | 0.0% | 3,308,786 |
| GEPA_L1_defs | 256 | 0.4571 [0.3623, 0.5159] | 0.4532 ± 0.0693 | 0.9391 | 44.9% | 30.5% | 0.1899 | 0.0% | 3,689,126 |
| GEPA_L2_nodiag | 256 | 0.4827 [0.3796, 0.5469] | 0.4722 ± 0.0611 | 0.9474 | 48.8% | 28.9% | 0.1733 | 0.0% | 4,842,433 |
| GEPA_L3_expert | 256 | 0.4923 [0.3881, 0.5536] | 0.4794 ± 0.0517 | 0.9472 | 43.4% | 30.9% | 0.1745 | 0.0% | 5,676,890 |
| ACE_L0_naive | 256 | 0.4455 [0.3325, 0.5116] | 0.4187 ± 0.0607 | 0.9418 | 49.6% | 33.2% | 0.1732 | 0.0% | 115,082,277 |
| ACE_L1_defs | 256 | 0.4376 [0.3239, 0.5050] | 0.4108 ± 0.0732 | 0.9348 | 51.6% | 30.5% | 0.1808 | 0.0% | 103,882,419 |
| ACE_L2_nodiag | 256 | 0.4800 [0.3838, 0.5426] | 0.4669 ± 0.0541 | 0.9459 | 51.2% | 34.0% | 0.1679 | 0.0% | 100,584,941 |
| ACE_L3_expert | 256 | 0.5234 [0.4081, 0.5908] | 0.5123 ± 0.0869 | 0.9535 | 53.9% | 37.9% | 0.1501 | 0.0% | 125,491,251 |
| R2R_L3 | 256 | 0.5653 [0.4797, 0.6174] | 0.5550 ± 0.1013 | 0.9570 | 52.3% | 37.5% | 0.1471 | 0.0% | 2,960,539 |
| KSample8_Median8_L3_expert | 256 | 0.5717 [0.4870, 0.6217] | 0.5580 ± 0.0697 | 0.9497 | 48.4% | 35.9% | 0.1631 | 0.0% | 6,511,222 |
| KSample8_Mean8_L3_expert | 256 | 0.5655 [0.4782, 0.6172] | 0.5518 ± 0.0662 | 0.9497 | 48.4% | 35.5% | 0.1635 | 0.0% | 6,511,222 |
| KSample8_Oracle8_L3_expert | 256 | 0.7236 [0.6516, 0.7681] | 0.7141 ± 0.0529 | 0.9723 | 67.2% | 53.1% | 0.0996 | 0.0% | 6,511,222 |
| KSample8_Median8_L1_defs | 256 | 0.4504 [0.3655, 0.5075] | 0.4536 ± 0.0608 | 0.9309 | 44.1% | 33.2% | 0.1962 | 0.0% | 3,661,603 |
| KSample8_Mean8_L1_defs | 256 | 0.4530 [0.3672, 0.5112] | 0.4563 ± 0.0626 | 0.9326 | 44.5% | 33.6% | 0.1934 | 0.0% | 3,661,603 |
| KSample8_Oracle8_L1_defs | 256 | 0.6611 [0.5881, 0.7051] | 0.6526 ± 0.0452 | 0.9632 | 64.5% | 53.5% | 0.1164 | 0.0% | 3,661,603 |
| KSample8_Median8_BestL3 | 256 | 0.5613 [0.4611, 0.6188] | 0.5436 ± 0.0451 | 0.9579 | 57.0% | 38.7% | 0.1417 | 0.0% | 183,444,113 |
| KSample8_Mean8_BestL3 | 256 | 0.5684 [0.4664, 0.6249] | 0.5503 ± 0.0455 | 0.9583 | 57.4% | 37.9% | 0.1405 | 0.0% | 183,444,113 |
| KSample8_Oracle8_BestL3 | 256 | 0.8083 [0.7419, 0.8478] | 0.8017 ± 0.0446 | 0.9824 | 78.1% | 65.2% | 0.0658 | 0.0% | 183,444,113 |
| exp2_f01_RB_L0_naive | 128 | 0.2989 [0.1860, 0.3803] | 0.2953 ± 0.0412 | 0.9102 | 34.4% | 27.3% | 0.2329 | 0.0% | 196,915 |
| exp2_f01_RB_L1_defs | 128 | 0.4086 [0.2949, 0.4817] | 0.3955 ± 0.0095 | 0.9245 | 38.3% | 28.9% | 0.2126 | 0.0% | 227,744 |
| exp2_f01_RB_L3_expert | 128 | 0.5227 [0.4015, 0.5926] | 0.5040 ± 0.0704 | 0.9426 | 46.1% | 33.6% | 0.1766 | 0.0% | 406,106 |
| exp2a_binary_pass_fail_GEPA_L0_naive | 128 | 0.4301 [0.2955, 0.5189] | 0.4368 ± 0.0651 | 0.9344 | 46.9% | 35.9% | 0.1866 | 0.0% | 1,540,109 |
| exp2a_binary_pass_fail_GEPA_L1_defs | 128 | 0.4343 [0.3034, 0.5260] | 0.4536 ± 0.1419 | 0.9294 | 46.9% | 32.8% | 0.1924 | 0.0% | 1,694,667 |
| exp2a_binary_pass_fail_GEPA_L3_expert | 128 | 0.5242 [0.4104, 0.5980] | 0.5196 ± 0.0903 | 0.9446 | 47.7% | 38.3% | 0.1645 | 0.0% | 2,617,906 |
| exp2a_binary_pass_fail_ACE_L0_naive | 128 | 0.3489 [0.2507, 0.4077] | 0.3466 ± 0.0454 | 0.9027 | 36.7% | 28.9% | 0.2349 | 0.0% | 67,836,574 |
| exp2a_binary_pass_fail_ACE_L1_defs | 128 | 0.3124 [0.1999, 0.3898] | 0.3245 ± 0.1293 | 0.9000 | 33.6% | 21.9% | 0.2507 | 0.0% | 68,549,510 |
| exp2a_binary_pass_fail_ACE_L3_expert | 128 | 0.4728 [0.3363, 0.5438] | 0.4813 ± 0.0241 | 0.9375 | 41.4% | 29.7% | 0.1908 | 0.0% | 80,762,135 |
| exp2a_verdicts_directional_GEPA_L0_naive | 128 | 0.4421 [0.3066, 0.5313] | 0.4428 ± 0.0708 | 0.9437 | 48.4% | 36.7% | 0.1721 | 0.0% | 1,694,725 |
| exp2a_verdicts_directional_GEPA_L1_defs | 128 | 0.4032 [0.2757, 0.4698] | 0.4007 ± 0.0580 | 0.9355 | 41.4% | 28.1% | 0.1993 | 0.0% | 1,802,488 |
| exp2a_verdicts_directional_GEPA_L3_expert | 128 | 0.4395 [0.3044, 0.5101] | 0.4370 ± 0.0028 | 0.9452 | 40.6% | 28.1% | 0.1818 | 0.0% | 2,675,635 |
| exp2a_verdicts_directional_ACE_L0_naive | 128 | 0.4552 [0.3087, 0.5258] | 0.4397 ± 0.0764 | 0.9422 | 47.7% | 28.9% | 0.1806 | 0.0% | 54,656,094 |
| exp2a_verdicts_directional_ACE_L1_defs | 128 | 0.3555 [0.2135, 0.4507] | 0.3630 ± 0.0435 | 0.9271 | 48.4% | 27.3% | 0.1938 | 0.0% | 50,926,143 |
| exp2a_verdicts_directional_ACE_L3_expert | 128 | 0.5558 [0.4201, 0.6216] | 0.5561 ± 0.1058 | 0.9607 | 55.5% | 39.8% | 0.1382 | 0.0% | 65,214,171 |
| exp2a_full_rationale_GEPA_L0_naive | 128 | 0.4569 [0.3156, 0.5420] | 0.4634 ± 0.0673 | 0.9326 | 46.1% | 29.7% | 0.1898 | 0.8% | 1,623,484 |
| exp2a_full_rationale_GEPA_L1_defs | 128 | 0.4883 [0.3558, 0.5582] | 0.4928 ± 0.0390 | 0.9465 | 46.1% | 30.5% | 0.1783 | 0.0% | 1,656,934 |
| exp2a_full_rationale_GEPA_L3_expert | 128 | 0.5188 [0.3988, 0.5852] | 0.5221 ± 0.0436 | 0.9458 | 49.2% | 28.1% | 0.1759 | 0.0% | 3,032,980 |
| exp2a_full_rationale_ACE_L0_naive | 128 | 0.4595 [0.3253, 0.5418] | 0.4611 ± 0.0254 | 0.9494 | 50.8% | 35.2% | 0.1639 | 0.0% | 47,701,690 |
| exp2a_full_rationale_ACE_L1_defs | 128 | 0.2792 [0.1614, 0.3595] | 0.2730 ± 0.0173 | 0.9164 | 39.8% | 21.1% | 0.2212 | 0.0% | 61,146,752 |
| exp2a_full_rationale_ACE_L3_expert | 128 | 0.5004 [0.3665, 0.5738] | 0.4921 ± 0.0344 | 0.9512 | 52.3% | 34.4% | 0.1602 | 0.0% | 65,607,163 |
| exp2b_selfrefl_GEPA_L1_defs | 128 | 0.3847 [0.2654, 0.4629] | 0.3793 ± 0.0143 | 0.9245 | 35.9% | 26.6% | 0.2150 | 0.0% | 1,048,844 |
| exp2b_selfrefl_GEPA_L3_expert | 128 | 0.5665 [0.4413, 0.6275] | 0.5422 ± 0.0813 | 0.9509 | 48.4% | 35.9% | 0.1609 | 0.0% | 1,669,470 |
| exp2b_selfrefl_ACE_L1_defs | 128 | 0.4196 [0.2874, 0.4971] | 0.4248 ± 0.0749 | 0.9278 | 43.8% | 28.9% | 0.1986 | 0.0% | 21,395,157 |
| exp2b_selfrefl_ACE_L3_expert | 128 | 0.4916 [0.3266, 0.5717] | 0.4614 ± 0.0288 | 0.9495 | 53.1% | 36.7% | 0.1578 | 0.0% | 27,763,647 |

## 2. Per-Set QWK (Sets 1–8)

| Cell | S1 (Pers) | S2 (Pers) | S3 (Src) | S4 (Src) | S5 (Src) | S6 (Src) | S7 (Narr) | S8 (Narr) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RB_L0_naive | 0.146 | 0.567 | 0.353 | 0.449 | 0.358 | 0.636 | 0.171 | 0.141 |
| RB_L1_defs | 0.420 | 0.414 | 0.609 | 0.719 | 0.516 | 0.628 | 0.208 | 0.129 |
| RB_L2_nodiag | 0.353 | 0.480 | 0.476 | 0.818 | 0.531 | 0.657 | 0.134 | 0.217 |
| RB_L3_expert | 0.543 | 0.698 | 0.625 | 0.770 | 0.546 | 0.636 | 0.310 | 0.221 |
| RB_L3_no_ling | 0.436 | 0.526 | 0.586 | 0.727 | 0.503 | 0.641 | 0.416 | 0.240 |
| RB_L3_no_anchors | 0.585 | 0.644 | 0.609 | 0.760 | 0.519 | 0.605 | 0.321 | 0.173 |
| GEPA_L0_naive | 0.357 | 0.537 | 0.594 | 0.709 | 0.612 | 0.667 | 0.322 | 0.036 |
| GEPA_L1_defs | 0.407 | 0.529 | 0.508 | 0.699 | 0.439 | 0.642 | 0.388 | 0.044 |
| GEPA_L2_nodiag | 0.407 | 0.470 | 0.615 | 0.685 | 0.552 | 0.547 | 0.415 | 0.171 |
| GEPA_L3_expert | 0.499 | 0.673 | 0.484 | 0.614 | 0.484 | 0.597 | 0.400 | 0.186 |
| ACE_L0_naive | 0.508 | 0.559 | 0.529 | 0.569 | 0.307 | 0.685 | 0.418 | -0.012 |
| ACE_L1_defs | 0.566 | 0.596 | 0.404 | 0.526 | 0.292 | 0.575 | 0.255 | 0.286 |
| ACE_L2_nodiag | 0.447 | 0.629 | 0.516 | 0.624 | 0.534 | 0.617 | 0.372 | 0.102 |
| ACE_L3_expert | 0.565 | 0.595 | 0.584 | 0.566 | 0.478 | 0.606 | 0.586 | 0.208 |
| R2R_L3 | 0.458 | 0.782 | 0.669 | 0.667 | 0.412 | 0.756 | 0.352 | 0.425 |
| KSample8_Median8_L3_expert | 0.649 | 0.737 | 0.591 | 0.798 | 0.490 | 0.635 | 0.404 | 0.270 |
| KSample8_Mean8_L3_expert | 0.621 | 0.737 | 0.591 | 0.798 | 0.476 | 0.635 | 0.396 | 0.270 |
| KSample8_Oracle8_L3_expert | 0.888 | 0.865 | 0.746 | 0.847 | 0.720 | 0.694 | 0.603 | 0.426 |
| KSample8_Median8_L1_defs | 0.349 | 0.556 | 0.542 | 0.727 | 0.457 | 0.659 | 0.172 | 0.141 |
| KSample8_Mean8_L1_defs | 0.379 | 0.556 | 0.542 | 0.727 | 0.440 | 0.659 | 0.172 | 0.148 |
| KSample8_Oracle8_L1_defs | 0.675 | 0.802 | 0.739 | 0.892 | 0.777 | 0.838 | 0.255 | 0.311 |
| KSample8_Median8_BestL3 | 0.719 | 0.690 | 0.602 | 0.624 | 0.429 | 0.632 | 0.588 | 0.206 |
| KSample8_Mean8_BestL3 | 0.711 | 0.720 | 0.602 | 0.624 | 0.444 | 0.615 | 0.569 | 0.262 |
| KSample8_Oracle8_BestL3 | 0.940 | 0.912 | 0.802 | 0.818 | 0.805 | 0.767 | 0.795 | 0.627 |
| exp2_f01_RB_L0_naive | 0.119 | 0.435 | 0.496 | 0.268 | 0.310 | 0.603 | 0.128 | 0.033 |
| exp2_f01_RB_L1_defs | 0.497 | 0.340 | 0.708 | 0.726 | 0.349 | 0.532 | 0.123 | -0.006 |
| exp2_f01_RB_L3_expert | 0.546 | 0.699 | 0.708 | 0.831 | 0.400 | 0.606 | 0.280 | 0.112 |
| exp2a_binary_pass_fail_GEPA_L0_naive | 0.298 | 0.532 | 0.591 | 0.768 | 0.304 | 0.607 | 0.315 | 0.027 |
| exp2a_binary_pass_fail_GEPA_L1_defs | 0.417 | 0.411 | 0.658 | 0.792 | 0.534 | 0.379 | 0.239 | 0.044 |
| exp2a_binary_pass_fail_GEPA_L3_expert | 0.552 | 0.694 | 0.576 | 0.834 | 0.577 | 0.642 | 0.240 | 0.077 |
| exp2a_binary_pass_fail_ACE_L0_naive | 0.228 | 0.175 | 0.585 | 0.761 | 0.063 | 0.616 | 0.118 | 0.245 |
| exp2a_binary_pass_fail_ACE_L1_defs | 0.127 | 0.274 | 0.484 | 0.476 | 0.136 | 0.632 | 0.255 | 0.115 |
| exp2a_binary_pass_fail_ACE_L3_expert | 0.553 | 0.498 | 0.536 | 0.674 | 0.316 | 0.669 | 0.453 | 0.082 |
| exp2a_verdicts_directional_GEPA_L0_naive | 0.267 | 0.514 | 0.654 | 0.702 | 0.439 | 0.667 | 0.277 | 0.016 |
| exp2a_verdicts_directional_GEPA_L1_defs | 0.157 | 0.563 | 0.500 | 0.638 | 0.377 | 0.650 | 0.296 | 0.043 |
| exp2a_verdicts_directional_GEPA_L3_expert | 0.411 | 0.644 | 0.424 | 0.597 | 0.210 | 0.569 | 0.494 | 0.166 |
| exp2a_verdicts_directional_ACE_L0_naive | 0.384 | 0.528 | 0.711 | 0.600 | 0.225 | 0.571 | 0.529 | 0.094 |
| exp2a_verdicts_directional_ACE_L1_defs | 0.043 | 0.643 | 0.330 | 0.441 | 0.113 | 0.591 | 0.358 | 0.326 |
| exp2a_verdicts_directional_ACE_L3_expert | 0.368 | 0.641 | 0.612 | 0.694 | 0.404 | 0.648 | 0.743 | 0.336 |
| exp2a_full_rationale_GEPA_L0_naive | 0.505 | 0.484 | 0.497 | 0.542 | 0.506 | 0.429 | 0.543 | 0.150 |
| exp2a_full_rationale_GEPA_L1_defs | 0.402 | 0.541 | 0.685 | 0.650 | 0.531 | 0.484 | 0.576 | 0.038 |
| exp2a_full_rationale_GEPA_L3_expert | 0.661 | 0.626 | 0.723 | 0.723 | 0.331 | 0.615 | 0.402 | 0.070 |
| exp2a_full_rationale_ACE_L0_naive | 0.096 | 0.393 | 0.719 | 0.833 | 0.517 | 0.750 | 0.344 | 0.023 |
| exp2a_full_rationale_ACE_L1_defs | 0.043 | 0.438 | 0.296 | 0.163 | 0.149 | 0.543 | 0.503 | 0.098 |
| exp2a_full_rationale_ACE_L3_expert | 0.474 | 0.654 | 0.576 | 0.747 | 0.313 | 0.562 | 0.505 | 0.173 |
| exp2b_selfrefl_GEPA_L1_defs | 0.219 | 0.387 | 0.692 | 0.586 | 0.513 | 0.556 | 0.125 | -0.000 |
| exp2b_selfrefl_GEPA_L3_expert | 0.591 | 0.737 | 0.756 | 0.785 | 0.379 | 0.674 | 0.356 | 0.254 |
| exp2b_selfrefl_ACE_L1_defs | 0.338 | 0.625 | 0.429 | 0.719 | 0.211 | 0.584 | 0.229 | 0.221 |
| exp2b_selfrefl_ACE_L3_expert | 0.570 | 0.607 | 0.646 | 0.674 | 0.304 | 0.569 | 0.516 | 0.046 |

## Paired Macro-QWK Differences (set-stratified bootstrap 95% CI, 10,000 bootstrap resamples)

Each difference is the cell's macro QWK minus the baseline's macro QWK on the essays shared by both.

| Cell | Δ vs RB_L0_naive (95% CI) | Δ vs RB_L3_expert (95% CI) |
|---|---|---|
| RB_L0_naive | — | -0.1909 [-0.2501, -0.1175], p=0.0000, n=256 |
| RB_L1_defs | +0.1025 [0.0361, 0.1587], p=0.0020, n=256 | -0.0884 [-0.1333, -0.0367], p=0.0010, n=256 |
| RB_L2_nodiag | +0.1056 [0.0282, 0.1647], p=0.0060, n=256 | -0.0853 [-0.1425, -0.0322], p=0.0006, n=256 |
| RB_L3_expert | +0.1909 [0.1175, 0.2501], p=0.0000, n=256 | — |
| RB_L3_no_ling | +0.1566 [0.0787, 0.2144], p=0.0000, n=256 | -0.0343 [-0.0892, 0.0140], p=0.1480, n=256 |
| RB_L3_no_anchors | +0.1740 [0.0981, 0.2323], p=0.0000, n=256 | -0.0169 [-0.0538, 0.0167], p=0.2998, n=256 |
| GEPA_L0_naive | +0.1266 [0.0371, 0.1897], p=0.0040, n=256 | -0.0643 [-0.1367, -0.0022], p=0.0442, n=256 |
| GEPA_L1_defs | +0.1044 [0.0274, 0.1637], p=0.0064, n=256 | -0.0865 [-0.1485, -0.0299], p=0.0024, n=256 |
| GEPA_L2_nodiag | +0.1299 [0.0430, 0.1933], p=0.0034, n=256 | -0.0610 [-0.1233, -0.0061], p=0.0284, n=256 |
| GEPA_L3_expert | +0.1395 [0.0500, 0.2035], p=0.0028, n=256 | -0.0514 [-0.1091, -0.0036], p=0.0374, n=256 |
| ACE_L0_naive | +0.0927 [-0.0054, 0.1613], p=0.0636, n=256 | -0.0982 [-0.1801, -0.0301], p=0.0054, n=256 |
| ACE_L1_defs | +0.0848 [-0.0133, 0.1564], p=0.0910, n=256 | -0.1061 [-0.1975, -0.0297], p=0.0054, n=256 |
| ACE_L2_nodiag | +0.1272 [0.0468, 0.1925], p=0.0012, n=256 | -0.0637 [-0.1276, 0.0018], p=0.0560, n=256 |
| ACE_L3_expert | +0.1706 [0.0744, 0.2339], p=0.0004, n=256 | -0.0203 [-0.1070, 0.0471], p=0.4890, n=256 |
| R2R_L3 | +0.2125 [0.1376, 0.2700], p=0.0000, n=256 | +0.0216 [-0.0307, 0.0723], p=0.4534, n=256 |
| KSample8_Median8_L3_expert | +0.2189 [0.1448, 0.2759], p=0.0000, n=256 | +0.0280 [-0.0045, 0.0604], p=0.0834, n=256 |
| KSample8_Mean8_L3_expert | +0.2127 [0.1379, 0.2684], p=0.0000, n=256 | +0.0218 [-0.0088, 0.0512], p=0.1570, n=256 |
| KSample8_Oracle8_L3_expert | +0.3709 [0.2983, 0.4355], p=0.0000, n=256 | +0.1800 [0.1357, 0.2314], p=0.0000, n=256 |
| KSample8_Median8_L1_defs | +0.0976 [0.0407, 0.1467], p=0.0006, n=256 | -0.0933 [-0.1434, -0.0379], p=0.0002, n=256 |
| KSample8_Mean8_L1_defs | +0.1002 [0.0418, 0.1485], p=0.0004, n=256 | -0.0907 [-0.1402, -0.0376], p=0.0004, n=256 |
| KSample8_Oracle8_L1_defs | +0.3083 [0.2502, 0.3582], p=0.0000, n=256 | +0.1174 [0.0717, 0.1721], p=0.0000, n=256 |
| KSample8_Median8_BestL3 | +0.2085 [0.1254, 0.2634], p=0.0000, n=256 | +0.0176 [-0.0455, 0.0696], p=0.6578, n=256 |
| KSample8_Mean8_BestL3 | +0.2156 [0.1323, 0.2693], p=0.0000, n=256 | +0.0247 [-0.0462, 0.0800], p=0.5596, n=256 |
| KSample8_Oracle8_BestL3 | +0.4555 [0.3866, 0.5187], p=0.0000, n=256 | +0.2646 [0.2084, 0.3343], p=0.0000, n=256 |
| exp2_f01_RB_L0_naive | +0.0000 [0.0000, 0.0000], p=1.0000, n=128 | -0.2238 [-0.3035, -0.1246], p=0.0000, n=128 |
| exp2_f01_RB_L1_defs | +0.1097 [0.0159, 0.1906], p=0.0198, n=128 | -0.1141 [-0.1711, -0.0482], p=0.0008, n=128 |
| exp2_f01_RB_L3_expert | +0.2238 [0.1246, 0.3038], p=0.0000, n=128 | +0.0000 [0.0000, 0.0000], p=1.0000, n=128 |
| exp2a_binary_pass_fail_GEPA_L0_naive | +0.1312 [0.0475, 0.2017], p=0.0020, n=128 | -0.0926 [-0.2007, 0.0136], p=0.0980, n=128 |
| exp2a_binary_pass_fail_GEPA_L1_defs | +0.1354 [0.0446, 0.2168], p=0.0032, n=128 | -0.0884 [-0.1742, 0.0023], p=0.0560, n=128 |
| exp2a_binary_pass_fail_GEPA_L3_expert | +0.2253 [0.1303, 0.3146], p=0.0000, n=128 | +0.0015 [-0.0567, 0.0721], p=0.8370, n=128 |
| exp2a_binary_pass_fail_ACE_L0_naive | +0.0500 [-0.0490, 0.1415], p=0.3542, n=128 | -0.1738 [-0.2556, -0.0802], p=0.0002, n=128 |
| exp2a_binary_pass_fail_ACE_L1_defs | +0.0135 [-0.0874, 0.1104], p=0.8346, n=128 | -0.2103 [-0.3036, -0.1038], p=0.0000, n=128 |
| exp2a_binary_pass_fail_ACE_L3_expert | +0.1739 [0.0519, 0.2649], p=0.0048, n=128 | -0.0499 [-0.1459, 0.0342], p=0.2224, n=128 |
| exp2a_verdicts_directional_GEPA_L0_naive | +0.1432 [0.0347, 0.2346], p=0.0078, n=128 | -0.0806 [-0.1810, 0.0241], p=0.1260, n=128 |
| exp2a_verdicts_directional_GEPA_L1_defs | +0.1043 [0.0033, 0.1810], p=0.0450, n=128 | -0.1196 [-0.1964, -0.0498], p=0.0012, n=128 |
| exp2a_verdicts_directional_GEPA_L3_expert | +0.1406 [0.0106, 0.2370], p=0.0334, n=128 | -0.0832 [-0.1676, -0.0108], p=0.0246, n=128 |
| exp2a_verdicts_directional_ACE_L0_naive | +0.1563 [0.0240, 0.2513], p=0.0208, n=128 | -0.0675 [-0.1771, 0.0184], p=0.1238, n=128 |
| exp2a_verdicts_directional_ACE_L1_defs | +0.0566 [-0.0765, 0.1764], p=0.4366, n=128 | -0.1672 [-0.2781, -0.0492], p=0.0036, n=128 |
| exp2a_verdicts_directional_ACE_L3_expert | +0.2569 [0.1437, 0.3370], p=0.0000, n=128 | +0.0331 [-0.0773, 0.1295], p=0.6134, n=128 |
| exp2a_full_rationale_GEPA_L0_naive | +0.1580 [0.0570, 0.2344], p=0.0018, n=128 | -0.0658 [-0.1583, 0.0200], p=0.1336, n=128 |
| exp2a_full_rationale_GEPA_L1_defs | +0.1894 [0.0701, 0.2817], p=0.0016, n=128 | -0.0344 [-0.1210, 0.0434], p=0.3628, n=128 |
| exp2a_full_rationale_GEPA_L3_expert | +0.2199 [0.1123, 0.3031], p=0.0000, n=128 | -0.0039 [-0.0633, 0.0520], p=0.8606, n=128 |
| exp2a_full_rationale_ACE_L0_naive | +0.1606 [0.0418, 0.2549], p=0.0086, n=128 | -0.0632 [-0.1666, 0.0343], p=0.2002, n=128 |
| exp2a_full_rationale_ACE_L1_defs | -0.0197 [-0.1217, 0.0708], p=0.6408, n=128 | -0.2435 [-0.3323, -0.1436], p=0.0000, n=128 |
| exp2a_full_rationale_ACE_L3_expert | +0.2015 [0.0726, 0.3013], p=0.0016, n=128 | -0.0223 [-0.1200, 0.0662], p=0.5828, n=128 |
| exp2b_selfrefl_GEPA_L1_defs | +0.0859 [0.0030, 0.1577], p=0.0416, n=128 | -0.1380 [-0.2122, -0.0568], p=0.0006, n=128 |
| exp2b_selfrefl_GEPA_L3_expert | +0.2676 [0.1539, 0.3499], p=0.0000, n=128 | +0.0438 [-0.0241, 0.1017], p=0.2246, n=128 |
| exp2b_selfrefl_ACE_L1_defs | +0.1207 [0.0155, 0.2028], p=0.0246, n=128 | -0.1031 [-0.1904, -0.0174], p=0.0178, n=128 |
| exp2b_selfrefl_ACE_L3_expert | +0.1928 [0.0573, 0.2777], p=0.0050, n=128 | -0.0311 [-0.1295, 0.0366], p=0.2858, n=128 |

## 3. D16 Mechanism & `<think>` Reasoning Audit Summary

| Cell | Fold | Kind | Calls | Non-Empty `<think>` | Truncated | Backtrack Rate | Mean Think Toks | Edit / Playbook Summary |
|---|---|---|---:|---:|---:|---:|---:|---|
| ACE_L0_naive | fold0 | ACE | 345 | 100.0% | 0 | 91.9% | 1083.3 | bullets=73, words=11982, helpful=97 |
| ACE_L0_naive | fold1 | ACE | 372 | 100.0% | 0 | 89.2% | 1084.1 | bullets=105, words=18780, helpful=122 |
| ACE_L0_naive | fold2 | ACE | 351 | 100.0% | 0 | 94.0% | 1265.4 | bullets=124, words=30580, helpful=198 |
| ACE_L0_naive | fold3 | ACE | 349 | 100.0% | 0 | 92.0% | 1077.6 | bullets=75, words=12491, helpful=80 |
| ACE_L1_defs | fold0 | ACE | 328 | 100.0% | 0 | 91.2% | 1099.4 | bullets=69, words=11880, helpful=86 |
| ACE_L1_defs | fold1 | ACE | 338 | 100.0% | 0 | 92.3% | 1195.7 | bullets=54, words=9122, helpful=42 |
| ACE_L1_defs | fold2 | ACE | 336 | 100.0% | 0 | 92.6% | 1184.1 | bullets=106, words=22108, helpful=162 |
| ACE_L1_defs | fold3 | ACE | 356 | 100.0% | 0 | 95.2% | 1183.6 | bullets=79, words=16296, helpful=150 |
| ACE_L2_nodiag | fold0 | ACE | 334 | 100.0% | 0 | 92.5% | 1250.3 | bullets=67, words=11059, helpful=117, skipped curator updates=1 (empty=0, json=1) |
| ACE_L2_nodiag | fold1 | ACE | 331 | 100.0% | 0 | 91.8% | 1266.2 | bullets=38, words=5260, helpful=15, skipped curator updates=1 (empty=0, json=1) |
| ACE_L2_nodiag | fold2 | ACE | 335 | 100.0% | 0 | 92.2% | 1196.8 | bullets=53, words=8548, helpful=36 |
| ACE_L2_nodiag | fold3 | ACE | 362 | 100.0% | 0 | 94.8% | 1266.8 | bullets=75, words=13080, helpful=43 |
| ACE_L3_expert | fold0 | ACE | 348 | 100.0% | 0 | 91.1% | 1219.8 | bullets=65, words=11847, helpful=78 |
| ACE_L3_expert | fold1 | ACE | 325 | 100.0% | 0 | 93.5% | 1290.6 | bullets=96, words=23157, helpful=153 |
| ACE_L3_expert | fold2 | ACE | 325 | 100.0% | 0 | 92.6% | 1265.8 | bullets=75, words=13924, helpful=119 |
| ACE_L3_expert | fold3 | ACE | 351 | 100.0% | 0 | 96.0% | 1233.5 | bullets=93, words=21595, helpful=212 |
| GEPA_L0_naive | fold0 | GEPA | 8 | 100.0% | 0 | 87.5% | 1377.0 | cos=0.59, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L0_naive | fold1 | GEPA | 9 | 100.0% | 0 | 88.9% | 1239.1 | cos=0.65, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L0_naive | fold2 | GEPA | 8 | 100.0% | 0 | 75.0% | 1118.5 | cos=0.60, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L0_naive | fold3 | GEPA | 8 | 100.0% | 0 | 87.5% | 1632.1 | cos=0.62, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L1_defs | fold0 | GEPA | 8 | 100.0% | 0 | 100.0% | 1087.9 | cos=0.71, types=seed_paraphrase,rubric_restatement,schema_constraint |
| GEPA_L1_defs | fold1 | GEPA | 8 | 100.0% | 0 | 75.0% | 909.5 | cos=0.76, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L1_defs | fold2 | GEPA | 8 | 100.0% | 0 | 100.0% | 1236.0 | cos=0.78, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L1_defs | fold3 | GEPA | 9 | 100.0% | 0 | 100.0% | 1154.3 | cos=0.64, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L2_nodiag | fold0 | GEPA | 9 | 100.0% | 0 | 100.0% | 1425.1 | cos=0.77, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L2_nodiag | fold1 | GEPA | 7 | 100.0% | 0 | 100.0% | 1458.6 | cos=0.74, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L2_nodiag | fold2 | GEPA | 11 | 100.0% | 0 | 100.0% | 1246.1 | cos=0.80, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L2_nodiag | fold3 | GEPA | 8 | 100.0% | 0 | 75.0% | 1272.6 | cos=0.70, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L3_expert | fold0 | GEPA | 11 | 100.0% | 0 | 100.0% | 1360.6 | cos=0.89, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L3_expert | fold1 | GEPA | 8 | 100.0% | 0 | 100.0% | 1455.4 | cos=0.83, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L3_expert | fold2 | GEPA | 9 | 100.0% | 0 | 100.0% | 1028.8 | cos=1.00, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| GEPA_L3_expert | fold3 | GEPA | 8 | 100.0% | 0 | 87.5% | 1020.0 | cos=0.74, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_binary_pass_fail_ACE_L0_naive | fold0 | ACE | 460 | 100.0% | 0 | 97.4% | 1309.3 | bullets=43, words=5818, helpful=27 |
| exp2a_binary_pass_fail_ACE_L0_naive | fold1 | ACE | 490 | 100.0% | 0 | 98.0% | 1418.6 | bullets=133, words=24326, helpful=185 |
| exp2a_binary_pass_fail_ACE_L1_defs | fold0 | ACE | 440 | 100.0% | 0 | 98.6% | 1510.1 | bullets=37, words=6185, helpful=29 |
| exp2a_binary_pass_fail_ACE_L1_defs | fold1 | ACE | 441 | 100.0% | 0 | 98.4% | 1332.6 | bullets=41, words=5950, helpful=24 |
| exp2a_binary_pass_fail_ACE_L3_expert | fold0 | ACE | 424 | 100.0% | 0 | 97.6% | 1630.9 | bullets=73, words=14899, helpful=56 |
| exp2a_binary_pass_fail_ACE_L3_expert | fold1 | ACE | 411 | 100.0% | 0 | 98.8% | 1653.5 | bullets=75, words=15921, helpful=109 |
| exp2a_binary_pass_fail_GEPA_L0_naive | fold0 | GEPA | 8 | 100.0% | 0 | 87.5% | 1506.5 | cos=0.63, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_binary_pass_fail_GEPA_L0_naive | fold1 | GEPA | 8 | 100.0% | 0 | 100.0% | 1446.6 | cos=1.00, types=seed_paraphrase,rubric_restatement,schema_constraint |
| exp2a_binary_pass_fail_GEPA_L1_defs | fold0 | GEPA | 10 | 100.0% | 0 | 100.0% | 1609.2 | cos=0.68, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_binary_pass_fail_GEPA_L1_defs | fold1 | GEPA | 10 | 100.0% | 0 | 100.0% | 1629.2 | cos=0.72, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_binary_pass_fail_GEPA_L3_expert | fold0 | GEPA | 9 | 100.0% | 0 | 88.9% | 1946.2 | cos=1.00, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_binary_pass_fail_GEPA_L3_expert | fold1 | GEPA | 12 | 100.0% | 0 | 91.7% | 1616.3 | cos=0.84, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_full_rationale_ACE_L0_naive | fold0 | ACE | 347 | 100.0% | 0 | 91.1% | 1156.6 | bullets=89, words=14438, helpful=156 |
| exp2a_full_rationale_ACE_L0_naive | fold1 | ACE | 340 | 100.0% | 0 | 93.5% | 1162.7 | bullets=82, words=13530, helpful=81 |
| exp2a_full_rationale_ACE_L1_defs | fold0 | ACE | 347 | 100.0% | 0 | 91.9% | 1167.8 | bullets=103, words=21543, helpful=171 |
| exp2a_full_rationale_ACE_L1_defs | fold1 | ACE | 326 | 100.0% | 0 | 95.4% | 1262.7 | bullets=86, words=19265, helpful=99 |
| exp2a_full_rationale_ACE_L3_expert | fold0 | ACE | 338 | 100.0% | 0 | 94.7% | 1366.7 | bullets=79, words=17699, helpful=178, skipped curator updates=1 (empty=0, json=1) |
| exp2a_full_rationale_ACE_L3_expert | fold1 | ACE | 326 | 100.0% | 0 | 94.2% | 1285.3 | bullets=83, words=16968, helpful=122, skipped curator updates=1 (empty=0, json=1) |
| exp2a_full_rationale_GEPA_L0_naive | fold0 | GEPA | 7 | 100.0% | 0 | 100.0% | 1530.7 | cos=0.60, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_full_rationale_GEPA_L0_naive | fold1 | GEPA | 8 | 100.0% | 0 | 87.5% | 1471.9 | cos=0.68, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_full_rationale_GEPA_L1_defs | fold0 | GEPA | 9 | 100.0% | 0 | 88.9% | 1163.4 | cos=0.72, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_full_rationale_GEPA_L1_defs | fold1 | GEPA | 8 | 100.0% | 0 | 75.0% | 924.1 | cos=0.72, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_full_rationale_GEPA_L3_expert | fold0 | GEPA | 8 | 100.0% | 0 | 100.0% | 1193.2 | cos=0.85, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2a_full_rationale_GEPA_L3_expert | fold1 | GEPA | 9 | 100.0% | 0 | 100.0% | 1606.3 | cos=0.79, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2b_selfrefl_ACE_L1_defs | fold0 | ACE | 440 | 0.0% | 0 | 0.0% | 0.0 | bullets=46, words=4022, helpful=227 |
| exp2b_selfrefl_ACE_L1_defs | fold1 | ACE | 481 | 0.0% | 0 | 0.0% | 0.0 | bullets=16, words=1435, helpful=28 |
| exp2b_selfrefl_ACE_L3_expert | fold0 | ACE | 448 | 0.0% | 0 | 0.0% | 0.0 | bullets=56, words=5663, helpful=330 |
| exp2b_selfrefl_ACE_L3_expert | fold1 | ACE | 430 | 0.0% | 0 | 0.0% | 0.0 | bullets=22, words=2127, helpful=64, skipped curator updates=3 (empty=3, json=0) |
| exp2b_selfrefl_GEPA_L1_defs | fold0 | GEPA | 17 | 0.0% | 0 | 0.0% | 0.0 | cos=1.00, types=seed_paraphrase,rubric_restatement,schema_constraint |
| exp2b_selfrefl_GEPA_L1_defs | fold1 | GEPA | 20 | 0.0% | 0 | 0.0% | 0.0 | cos=0.89, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2b_selfrefl_GEPA_L3_expert | fold0 | GEPA | 20 | 0.0% | 0 | 0.0% | 0.0 | cos=0.95, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |
| exp2b_selfrefl_GEPA_L3_expert | fold1 | GEPA | 11 | 0.0% | 0 | 0.0% | 0.0 | cos=0.95, types=seed_paraphrase,length_bias_rule,rubric_restatement,schema_constraint |

## 4. Phase-0 Validation Gates

| Gate | Status | Details |
|---|---|---|
| Gate 1: RB ladder progression | Passed | macro QWK gain 0.1909; soft QWK gain 0.03; pooled macro QWK L0 0.3528 → L1 0.4553 → L2 0.4584 → L3 0.5437; monotonic |
| Gate 2: R2R(L3) critic on fold 0 select | Failed | fold 0 select, N=32; macro QWK change vs draft -0.1259; false-positive score-flip rate 27.3% |
| Gate 3: GEPA and ACE smoke reasoning | Passed | ACE: 10/10 calls with nonempty reasoning, 0 truncated, seed template lines preserved; GEPA: 1/1 calls with nonempty reasoning, 0 truncated, seed template lines preserved |
