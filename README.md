# 41B: Persistence and emergence in Indian district MSME registrations
Authors: Anmol Chaudhary, Sarada Hari, Shivangi Kapoor (Goa Institute of Management)

## Run
    pip install -r requirements.txt   # Python 3.13
    ./run_all.sh                      # download check, pipeline, tests, executed notebook, .py export
Split seed 42 is the disclosed example; the headline random-split result averages 100 seeds. See `FRESH_RUN_LOG.txt` for date, machine, package versions and runtime. Rebuilding the manuscript needs Node with `docx` and LibreOffice (`bash paper/build.sh`).

## Table and figure map
| Paper item | Script | Output (outputs/tables) |
|---|---|---|
| Table V, Fig. 1 | 08_volume, 09_circularity | volume_loso, volume_checks, volume_predictions, flow_baseline |
| Table VI, horizon | 09_circularity | circularity, circularity_loso |
| Table I data audit | 01_parse, 02_build | run log |
| Tables II-IV | 03_analyse | eda, conditions, by_state |
| Table VII, Fig. 3 | 03_analyse, 06_robust | main_results, main_ci_all, random100 |
| Primary contrasts, gap | 06_robust | primary_refit, gap100, paired_vs_early |
| Permutation, power | 06_robust | permutation, power |
| Table VIII | 03_analyse | folds_loso |
| Tables IX-X | 04_extra, 06_robust | within_state, within_by_state, within_jackknife |
| Calibration slope | 06_robust | calibration |
| Tables XI-XIII | 03_analyse | sens_threshold, sens_other, ablation |
| Table XIV | 06_robust, 07_crosswalk | sens_revision, sens_crosswalk |
| Table XV | 03_analyse | ranking_loso_full |
| Figs. 2-6 | 05_figures | outputs/figures |
| Label by state flows | 06_robust | state_flows |
| District mapping check | 07_crosswalk | crosswalk_check; data/derived/crosswalk.csv |

## Layout
`src/` pipeline; `tests/` leakage tests; `data/raw/` inputs; `data/derived/` processed data; `data/crosswalk_sources.csv` hand-collected mapping sources; `data/census_spotcheck_TO_BE_COMPLETED.csv` (not yet done); `data/DATA_DICTIONARY.md`; `paper/` manuscript builder.

## Sources, versions and terms
- Udyam annexure, Lok Sabha USQ 2479: https://www.udyamregistration.gov.in/docs/RSQ_2479_10082026.pdf (sha256 e1a85c01c289781402011b12b7a22711036680489cae38366ef5c9c99c2b319d). No explicit open licence found; check the portal's terms before redistributing.
- Census-2011 district CSV: github.com/nishusharma1608/India-Census-2011-Analysis, commit 103e357c72afb10611ebf1bb68e81d3e3cf7b865. No licence file found at that commit; do not publish this file without permission (00_download fetches it).
- Boundaries: github.com/datameet/maps, commit b3fbbde595310b397a55d718e0958ce249a4fa1f. README states data are CC BY 4.0 unless stated otherwise; attribute DataMeet India community.
- District panel sha256 9245d8491bb2232a6480e42d62a95e27a41d1284f3f45b2f5373897828d35311.
The MIT licence covers the code only.
