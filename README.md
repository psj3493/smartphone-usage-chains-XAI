# smartphone-usage-chains-XAI

Code for **"Temporal Chains of Smartphone App Use and Heterogeneous Responses to a Digital Well-Being Intervention: An Explainable AI Approach"**

Which app use leads to the next hour of smartphone use, and how this differs between people who respond differently to an intervention.

People who receive the same intervention to reduce smartphone use respond differently. Some cut down and stay down until the last week of the intervention, some cut down at first and then drift back, and others barely change. Daily screen time alone does not show why. This code analyses hourly app logs of 78 adults over 35 days (14 days before and 21 days during an intervention) and asks which use leads to the next hour of use, and whether this structure differs between response types.

- **Next-hour model.** A Transformer reads the last 24 hours of use (49 variables: use by 6 app categories, 36 app-to-app transition counts, sessions, screen checks, and 4 context variables) and predicts app use in the next hour. Models are trained in person-level 5-fold cross-validation, so every prediction is for a person the model has not seen. A BiLSTM is trained the same way as a check.
- **Multivariate time-series SHAP.** Each prediction is split into contributions of 5 behavioral factors (functional use, SNS chain, content chain, game chain, screen checks) over time segments with GroupSegment-SHAP ([Kim & Park, CIKM '26](https://github.com/jirungx/groupsegment-shap)). The unit of a contribution is minutes of next-hour use.
- **Response types and checks outside the model.** Participants are classified as sustained, transient, or non-responders from their daily use. Contributions are compared between types before and during the intervention, split into use amount and contribution per unit of use, and checked against log-based indicators and immersive carry-over computed without the model.

The steps below reproduce the analyses, tables, and figures of the manuscript.

## Installation

Run these commands from the repository root on Linux with Python 3.13. All steps run on CPU.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/jirungx/groupsegment-shap ../groupsegment-shap
git -C ../groupsegment-shap checkout 8ed7e2a57d0461a1fd9ba6ba7bc6ab6b44df2b3e
```

The second repository provides the GroupSegment-SHAP implementation and the sequence models. The commit above is the one used for the manuscript.

## Data

The participant data are not publicly available because the raw logs and the survey export contain identifiable information. They are available from the corresponding author on reasonable request. The code runs on any data set in the format below. Keep everything under `data/` and `runs/` out of version control (see `.gitignore`).

| Input | Contents |
| --- | --- |
| Raw logs (ZIP or folder) | One CSV per participant named `<id>_<device>.csv` (for example `p001_957f....csv`), with the columns `timestamp_ms` (Unix ms, converted to Asia/Seoul), `timestamp`, `screen_state` (events ending in `SCREEN_ON` or `SCREEN_OFF`), `top_app` (foreground app), and `intervention_yn` (the first non-empty day is the intervention start) |
| Survey export | Pre-survey with the participant code in column 1, the 33 Smartphone Addiction Scale items in columns 11–43, and the 12 Self-Report Habit Index items in columns 44–55 (6-point Korean response labels) |
| Pre-survey demographics | 15 columns: `id, sex, age, job, consent, q1–q9, src` (q4 = self-reported daily use, q8 = willingness to reduce use) |

Build the hourly data set.

```sh
python -m habit_chain preprocess --logs data/raw_logs.zip --survey data/survey_raw.csv \
  --presurvey data/presurvey.csv --out data/processed
```

This writes, in `data/processed/`, the event table, app sessions and transitions, the app category table `app_map.csv` (Appendix Table A.2), the participant table `id_map.csv`, overdependence levels, and `hourly_features.csv` (participant × hour, 35 days × 24 hours). A ZIP file of raw logs is extracted to `data/processed/logs/` (a folder is linked instead); do not share this folder.

## Quick start

Run the tests with synthetic data.

```sh
python -m unittest discover -s tests -v
```

## Reproduce the analysis

```sh
python -m habit_chain reproduce --data data/processed --gsshap ../groupsegment-shap \
  --out runs/full --workers 2
```

The run has these stages, in order: `types` (response types), `windows` (24-hour input windows), `train` (Transformer and BiLSTM, 5 folds), `tune` (nested cross-validation, Appendix B.1), `explain` (GS-SHAP for 6,240 windows per model), `validation` (deletion faithfulness and segmentation sensitivity, Appendices B.2 and C.1), `analysis`, and `figures`. Use `--stages analysis,figures` to run some of them, or `--skip tune`. Finished steps are skipped when the same command runs again, so an interrupted run can be resumed. The `explain` and `validation` stages take several hours on CPU. At the end, `reproduction_check.json` compares the response-type counts and the main preintervention contrast with the manuscript. Settings are in [config/experiments.json](config/experiments.json).

### Main outputs

| Path within the run directory | Contents |
| --- | --- |
| `inputs/response_types.csv` | Response type of each participant (written to the data folder) |
| `logs/train_*.log`, `logs/tune_transformer.log` | Out-of-sample R², MAE, and RMSE per fold (Table 4, Appendix B.1) |
| `gs_tr_a.csv`, `gs_tr_b.csv`, `gs_bilstm.csv` | GS-SHAP value of every factor × segment for each explained window |
| `table3_descriptives.csv`, `od_by_category.csv` | Means, SDs, and correlations (Table 3); overdependence by app category (Section 4.4.2, Appendix D.4) |
| `demo_by_type.csv` | Characteristics by response type (Table 2) |
| `type_tests_tr.csv`, `type_tests_bilstm.csv` | Differences in factor contributions between types, permutation tests and FDR (Table 6, Appendix Table E.1) |
| `behav_desc.csv`, `behav_tests.csv`, `behav_indicators.csv` | Log-based indicators by type and period (Table 7, Appendix Figure D.1) |
| `carry_person.csv`, `carry_null.csv` | Immersive carry-over, and the same after shuffling records within clock hour (excess carry-over; Section 4.5.3, Appendix Table C.4) |
| `expo_sens.csv`, `demo_adj_person.csv` | Use amount and slope of the recent immersive contribution; adjustment for demographics and baseline use (Appendix Table C.3) |
| `thr_type_sens.csv`, `thr_rawlog_sens.csv` | Sensitivity to the response-type thresholds and log thresholds (Appendix Table C.2) |
| `prepeak_tests.csv` | Behavioral states before the evening peak (Appendix Table D.1) |
| `od_relation.csv`, `interaction_od.csv` | Contribution shares and slopes by overdependence level (Appendix Table D.2) |
| `sens_*.csv` | GS-SHAP with other segmentation settings and grouping (Appendix Table C.1) |
| `natural_variation.csv` | Early reductions against week-to-week variation before the intervention: McNemar test and per-participant natural-variation distribution (Section 3.6.1, Appendix A.3) |
| `immersive_sum_person.csv`, `immersive_sum_tests.csv` | Summed SNS + content + game contribution by type and week; permutation tests, leave-one-out, HC3 regression with the preintervention value, Cliff's δ (Section 4.5.1) |
| `effect_sizes.csv` | Cliff's δ for the preintervention game chain, the last-4-h immersive contribution and carry-over (Sections 4.4.1, 4.5.2, 4.5.3) |
| `carry_fe.csv` | Hourly fixed-effects model of carry-over (participant × clock hour × period), permutation p values, leave-one-out, 1-h and 1-min criteria (Sections 3.7.2, 4.5.3, Appendix C.3) |
| `omnibus_tests.csv` | Type × time interaction tests per factor and the 24-lag curve test (Appendix D.5, Table D.3) |
| `route_means.csv`, `route_tests.csv`, `route_pairs.csv` | 36 category-to-category transition routes by type and period, with permutation tests (Appendix D.6, Table D.4) |
| `route_shap.csv`, `route_shap_*.csv` | Indicator-level SHAP values (45 indicators, 512 orderings per window) and tests of route importance (Appendix D.6, Table D.5) |
| `table_E1.csv`, `table_E2.csv` | All 120 factor comparisons with the BiLSTM replication, and all 81 log-indicator comparisons (Appendix E) |
| `fig/` | Figures (PNG, 300 dpi) |

### Figures

| Manuscript | File in `fig/` |
| --- | --- |
| Figure 3 | `fig_traj_by_type.png` |
| Figure 4 | `figA_summary_tr.png` |
| Figure 5 | `figB_dependence_tr.png` |
| Figure 6 | `figT1_lag_global.png` |
| Figure 7 | `fig2_change_by_type.png` |
| Figure 8 | `figT3_lag_by_type.png` |
| Appendix Figures D.1, D.2, D.3 | `fig3_behaviour.png`, `figA2_cases.png`, `figT5_interaction_od.png` |

Figures 1 and 2 (study workflow, participant flow and prediction design) and Appendix Figure A.1 (screenshots of the notifications) were drawn outside this code. `fig0_framework.png` is a draft of the workflow diagram.

Permutation p values depend on the random seed and the number of permutations, so values in the last digits can differ slightly from the manuscript. `route_shap.py` takes about an hour on two CPU cores.

### Names in the manuscript and in the code

| Manuscript | Code |
| --- | --- |
| Sustained responders, transient responders, non-responders | `sustained`, `fading`, `nonresponder` |
| Functional use, SNS chain, content chain, game chain, screen checks | `functional`, `sns`, `content`, `game`, `screen` |
| Messenger·call, search·browser·AI, life·finance·shopping·tools, SNS·community, video·content, game | `MSG`, `INFO`, `LIFE`, `SNS`, `CONTENT`, `GAME` |
| Preintervention, intervention weeks 1–3 | `base`, `wk1`, `wk2`, `wk3` |
| Recent 4 hours, earlier 20 hours | `recent 4 h`, `earlier 20 h` |

## Source code

- Command-line runner. [habit_chain/\_\_main\_\_.py](habit_chain/__main__.py)
- Raw logs and surveys to hourly features, app categories, participant table. [habit_chain/preprocessing/](habit_chain/preprocessing/)
- Log and survey checks (coverage, app names, criterion validity of the survey). [habit_chain/data_quality/](habit_chain/data_quality/)
- Input windows and HSIC factor grouping. [habit_chain/core/](habit_chain/core/)
- Model training and nested cross-validation. [habit_chain/training/](habit_chain/training/)
- GS-SHAP explanations, faithfulness, and segmentation sensitivity. [habit_chain/explain/](habit_chain/explain/)
- Response types, comparisons between types, carry-over, robustness, transition routes, and the full comparison tables. [habit_chain/analysis/](habit_chain/analysis/)
- Figures. [habit_chain/figures/](habit_chain/figures/)
- Factor definition used in the manuscript, the category-based alternative, and the 800 windows of the sensitivity analysis. [config/](config/)
- Early analyses not reported in the manuscript. [habit_chain/legacy/](habit_chain/legacy/)

The factor grouping used in the manuscript is stored in `config/hsic_groups_beh_K5.json`. `core/hsic_groups.py` shows the HSIC and spectral-clustering procedure; set `recompute_hsic_groups` in the config to run it.

## Citation

To be added after publication.
