# Phase 5 results

**Research prototype. Not medical advice. Trained on unmatched public datasets with simulated image pairing.**

> Any influence of the retinal image on diabetes (DM) risk comes from SIMULATED pairing: during training, retinal images were randomly assigned to people with a probability that depends on their DM label. It is an artifact of the simulation, not evidence that retinal images predict diabetes in these patients.

## Setup

| Disease | Labelled test people | Positives | Prevalence |
|---|---|---|---|
| CVD | 1164 | 148 | 0.127 |
| DM | 1182 | 162 | 0.137 |
| CKD | 854 | 163 | 0.191 |

7 variants x 5 seeds x 2 pairing modes = 70 runs. Test metrics only. Mean ± SD over the 5 seeds. Calibration is temperature + bias fit on labelled validation samples.

## Test AUROC, pairing = dm_conditioned

| Variant | CVD | DM | CKD |
|---|---|---|---|
| V0a_clinical_only | 0.828 ± 0.002 | 0.924 ± 0.001 | 0.819 ± 0.002 |
| V0b_image_only | 0.569 ± 0.009 | 0.773 ± 0.003 | 0.566 ± 0.012 |
| V1_mlp | 0.825 ± 0.002 | 0.955 ± 0.001 | 0.804 ± 0.003 |
| V2_gnn_self | 0.826 ± 0.004 | 0.956 ± 0.001 | 0.798 ± 0.005 |
| V3_gnn_random | 0.824 ± 0.003 | 0.955 ± 0.002 | 0.798 ± 0.003 |
| V4_gnn_full | 0.824 ± 0.002 | 0.954 ± 0.001 | 0.795 ± 0.006 |
| V5_gnn_pathway | 0.823 ± 0.001 | 0.955 ± 0.001 | 0.798 ± 0.003 |

## Test AUROC, pairing = random

| Variant | CVD | DM | CKD |
|---|---|---|---|
| V0a_clinical_only | 0.828 ± 0.002 | 0.924 ± 0.001 | 0.819 ± 0.002 |
| V0b_image_only | 0.519 ± 0.007 | 0.465 ± 0.024 | 0.505 ± 0.024 |
| V1_mlp | 0.824 ± 0.003 | 0.919 ± 0.001 | 0.805 ± 0.002 |
| V2_gnn_self | 0.822 ± 0.004 | 0.916 ± 0.002 | 0.794 ± 0.004 |
| V3_gnn_random | 0.820 ± 0.002 | 0.917 ± 0.003 | 0.793 ± 0.003 |
| V4_gnn_full | 0.819 ± 0.003 | 0.917 ± 0.003 | 0.792 ± 0.004 |
| V5_gnn_pathway | 0.820 ± 0.002 | 0.918 ± 0.002 | 0.792 ± 0.005 |

## Calibration (pairing = dm_conditioned)

| Disease | Variant | Brier uncal | Brier temp | Brier temp+bias | ECE uncal | ECE temp | ECE temp+bias |
|---|---|---|---|---|---|---|---|
| CVD | V0a_clinical_only | 0.160 | 0.158 | 0.093 | 0.206 | 0.215 | 0.013 |
| CVD | V1_mlp | 0.182 | 0.179 | 0.093 | 0.258 | 0.266 | 0.011 |
| CVD | V5_gnn_pathway | 0.194 | 0.190 | 0.093 | 0.279 | 0.289 | 0.016 |
| CVD | constant-prevalence reference | 0.111 |  |  |  |  |  |
| DM | V0a_clinical_only | 0.106 | 0.107 | 0.063 | 0.145 | 0.138 | 0.020 |
| DM | V1_mlp | 0.079 | 0.079 | 0.048 | 0.118 | 0.109 | 0.014 |
| DM | V5_gnn_pathway | 0.083 | 0.082 | 0.048 | 0.118 | 0.116 | 0.013 |
| DM | constant-prevalence reference | 0.118 |  |  |  |  |  |
| CKD | V0a_clinical_only | 0.171 | 0.171 | 0.118 | 0.210 | 0.210 | 0.028 |
| CKD | V1_mlp | 0.175 | 0.175 | 0.122 | 0.212 | 0.212 | 0.026 |
| CKD | V5_gnn_pathway | 0.184 | 0.184 | 0.123 | 0.226 | 0.229 | 0.023 |
| CKD | constant-prevalence reference | 0.154 |  |  |  |  |  |

The reference row is p(1-p) from the test prevalence: the Brier score of giving everyone the average risk.

## Paired AUROC comparisons (A minus B)

Bootstrap over test people (1000 resamples), AUROC difference averaged over the 5 seeds.

| Pairing | Disease | A | B | Diff | 95% CI | CI excludes 0 |
|---|---|---|---|---|---|---|
| dm_conditioned | CVD | V1_mlp | V0a_clinical_only | -0.003 | [-0.015, +0.010] | no |
| dm_conditioned | CVD | V5_gnn_pathway | V1_mlp | -0.002 | [-0.007, +0.003] | no |
| dm_conditioned | CVD | V2_gnn_self | V1_mlp | +0.001 | [-0.003, +0.005] | no |
| dm_conditioned | CVD | V5_gnn_pathway | V2_gnn_self | -0.002 | [-0.006, +0.001] | no |
| dm_conditioned | CVD | V5_gnn_pathway | V3_gnn_random | -0.000 | [-0.003, +0.003] | no |
| dm_conditioned | CVD | V5_gnn_pathway | V4_gnn_full | -0.000 | [-0.003, +0.003] | no |
| dm_conditioned | DM | V1_mlp | V0a_clinical_only | +0.031 | [+0.016, +0.046] | yes |
| dm_conditioned | DM | V5_gnn_pathway | V1_mlp | +0.000 | [-0.001, +0.002] | no |
| dm_conditioned | DM | V2_gnn_self | V1_mlp | +0.001 | [-0.001, +0.003] | no |
| dm_conditioned | DM | V5_gnn_pathway | V2_gnn_self | -0.001 | [-0.002, +0.001] | no |
| dm_conditioned | DM | V5_gnn_pathway | V3_gnn_random | -0.000 | [-0.001, +0.001] | no |
| dm_conditioned | DM | V5_gnn_pathway | V4_gnn_full | +0.001 | [-0.001, +0.003] | no |
| dm_conditioned | CKD | V1_mlp | V0a_clinical_only | -0.015 | [-0.032, -0.001] | yes |
| dm_conditioned | CKD | V5_gnn_pathway | V1_mlp | -0.006 | [-0.013, +0.001] | no |
| dm_conditioned | CKD | V2_gnn_self | V1_mlp | -0.005 | [-0.012, +0.001] | no |
| dm_conditioned | CKD | V5_gnn_pathway | V2_gnn_self | -0.000 | [-0.004, +0.003] | no |
| dm_conditioned | CKD | V5_gnn_pathway | V3_gnn_random | +0.000 | [-0.003, +0.003] | no |
| dm_conditioned | CKD | V5_gnn_pathway | V4_gnn_full | +0.003 | [-0.000, +0.005] | no |
| random | CVD | V1_mlp | V0a_clinical_only | -0.004 | [-0.017, +0.009] | no |
| random | CVD | V5_gnn_pathway | V1_mlp | -0.003 | [-0.008, +0.002] | no |
| random | CVD | V2_gnn_self | V1_mlp | -0.002 | [-0.006, +0.002] | no |
| random | CVD | V5_gnn_pathway | V2_gnn_self | -0.001 | [-0.004, +0.002] | no |
| random | CVD | V5_gnn_pathway | V3_gnn_random | +0.000 | [-0.002, +0.003] | no |
| random | CVD | V5_gnn_pathway | V4_gnn_full | +0.001 | [-0.001, +0.004] | no |
| random | DM | V1_mlp | V0a_clinical_only | -0.005 | [-0.011, +0.002] | no |
| random | DM | V5_gnn_pathway | V1_mlp | -0.001 | [-0.004, +0.001] | no |
| random | DM | V2_gnn_self | V1_mlp | -0.003 | [-0.005, -0.001] | yes |
| random | DM | V5_gnn_pathway | V2_gnn_self | +0.002 | [+0.000, +0.003] | yes |
| random | DM | V5_gnn_pathway | V3_gnn_random | +0.001 | [-0.001, +0.002] | no |
| random | DM | V5_gnn_pathway | V4_gnn_full | +0.001 | [-0.000, +0.002] | no |
| random | CKD | V1_mlp | V0a_clinical_only | -0.014 | [-0.027, -0.001] | yes |
| random | CKD | V5_gnn_pathway | V1_mlp | -0.012 | [-0.020, -0.006] | yes |
| random | CKD | V2_gnn_self | V1_mlp | -0.010 | [-0.017, -0.004] | yes |
| random | CKD | V5_gnn_pathway | V2_gnn_self | -0.002 | [-0.005, +0.001] | no |
| random | CKD | V5_gnn_pathway | V3_gnn_random | -0.001 | [-0.003, +0.002] | no |
| random | CKD | V5_gnn_pathway | V4_gnn_full | -0.000 | [-0.002, +0.002] | no |

## Standalone NHANES XGBoost (script 01), temperature + bias

| Disease | n test | Positives | AUROC | AUPRC | Brier | ECE |
|---|---|---|---|---|---|---|
| CVD | 1164 | 148 | 0.817 | 0.325 | 0.095 | 0.016 |
| DM | 1182 | 162 | 0.924 | 0.746 | 0.063 | 0.014 |
| CKD | 854 | 163 | 0.822 | 0.586 | 0.115 | 0.033 |

These come from a separate script and are reported separately from V0a.

## Findings (selected by rule from the tables above)

- GNN variants vs MLP: 0 of 12 comparisons have a CI entirely above zero.
- Pathway graph (V5) vs V2/V3/V4: 1 of 18 comparisons have a CI entirely above zero.
- 7 of 36 comparisons exclude zero. No multiple-testing correction was applied, so a few are expected by chance.
  - dm_conditioned, DM: V1_mlp minus V0a_clinical_only = +0.031 (95% CI +0.016 to +0.046)
  - dm_conditioned, CKD: V1_mlp minus V0a_clinical_only = -0.015 (95% CI -0.032 to -0.001)
  - random, DM: V2_gnn_self minus V1_mlp = -0.003 (95% CI -0.005 to -0.001)
  - random, DM: V5_gnn_pathway minus V2_gnn_self = +0.002 (95% CI +0.000 to +0.003)
  - random, CKD: V1_mlp minus V0a_clinical_only = -0.014 (95% CI -0.027 to -0.001)
  - random, CKD: V5_gnn_pathway minus V1_mlp = -0.012 (95% CI -0.020 to -0.006)
  - random, CKD: V2_gnn_self minus V1_mlp = -0.010 (95% CI -0.017 to -0.004)
- DM image effect (V1 minus V0a): dm_conditioned +0.031 [+0.016, +0.046]; random -0.005 [-0.011, +0.002]. Under dm_conditioned pairing this reflects the simulation, not a real retinal signal.
- Calibration: temperature alone changes little; temperature + bias lowers ECE and Brier in every row of the calibration table. Differences between models after the bias fix are small.

## Limitations

- Image pairing is simulated; the clinical and retinal datasets are different people. Results are an architecture feasibility study, not clinical evidence.
- Confidence intervals resample test people and average over 5 training seeds. They do not capture variation from the train/val/test split.
- No multiple-testing correction over the 36 paired comparisons.
- Reliability curves are unstable at high predicted risk where few people fall; ECE is dominated by the large low-risk bins.
- Image-only (V0b) predictions use about 500 distinct retinal images; any signal comes only from the simulated pairing.
- Not validated clinically. Not medical advice.
