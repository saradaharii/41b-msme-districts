# Data dictionary
## derived/udyam_district_fy.csv (one row per current district per financial year)
fy; sl (annexure serial); state; district; micro, small, medium, total (registrations); mfg, services, trading.
## derived/crosswalk_applied.csv
state, district, fy (current names); parent_state_key, parent_district_key (Census-2011 parent, letters only); total, mfg.
## derived/district_panel.csv (one row per Census-2011 district)
censuscode, state, district, n_children (current districts aggregated, FY2025-26), population (2011), region (zonal group);
literacy, female_literacy (% of population / females); urban_share (% households); nonfarm_share (% household+other workers);
sc_share, st_share (% population); electricity, clean_fuel, latrine, internet (% households);
{total,micro,mfg,services,trading}_{2122..2526}: registrations in that financial year.
## derived/district_model_table.csv (main specification)
s0, s1: cumulative registrations since Apr 2021 at 31 Mar 2023 / 2026; d0, d1: per 1,000 population; g: ln d1 - ln d0;
early_growth: ln((FY23+0.5)/(FY22+0.5)); mfg_share: manufacturing share of s0; log_d0, log_pop; log_nbr: log mean d0 of queen neighbours;
y_full: label with full-sample thresholds (description only; validation re-estimates them per fold); scale, urban: subgroup bins.
## derived/district_edges.csv
a, b: censuscodes of contiguous districts.
## derived/crosswalk.csv (one row per current annexure district)
current names and assigned Census-2011 parent; parents_in_source (| separated); source_type (official/secondary, blank if unchecked); source_url; assigned_parent_in_source; confidence.
## crosswalk_sources.csv
hand-collected input to 07_crosswalk.py for the 32 checked districts.
## outputs/tables (revision)
random100: mean over 100 random splits, with state-cluster interval; units_random100.csv.gz: held-out predictions; main_ci_all: metrics and intervals by label set, scheme, model; gap100, primary_refit, paired_vs_early: PR-AUC differences; permutation, power; within_by_state, within_jackknife; sens_revision, sens_crosswalk; calibration; state_flows.
volume_loso, volume_checks, volume_predictions: concentration forecast metrics, robustness checks and per-district predictions (new registrations per 1,000, FY2023-24 to FY2025-26).
circularity, circularity_loso, flow_baseline: denominator test, count and per-year models, and recent-flow baseline.
