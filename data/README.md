# Data

Everything the paper uses is in this folder, so the analysis runs without any download.
`scripts/build_panel.py` documents how the processed files were built from the public sources.

## `original/` (del Rio-Chanona et al. 2021)

Files from the replication archive of del Rio-Chanona, Mealy, Beguerisse-Díaz, Lafond and Farmer (2021),
"Occupational mobility and automation: a data-driven network model", *Journal of the Royal Society Interface* 18: 20200898.
Zenodo record [4453162](https://doi.org/10.5281/zenodo.4453162), licence CC BY 4.0. Unchanged.

| File | Content |
|---|---|
| `occupational_mobility_network.csv` | 464 x 464 occupational mobility network, rows sum to one. Built by Mealy, del Rio-Chanona and Farmer (2018) from CPS transitions. |
| `ipums_employment_2016.csv` | Employment by occupation, used as the initial state in the replication. |
| `ipums_variables.csv`, `ipums_labs_mSML_manual.csv` | Occupation labels, codes and automation probabilities (Frey and Osborne; Brynjolfsson, Mitchell and Rock). |
| `Total_unemployment_BLS1950-2018.csv`, `vacancy_rateDec2000.csv` | Aggregate unemployment and job openings rates used in the original calibration. |

## `processed/` (built for this paper)

| File | Content | Sources |
|---|---|---|
| `panel_model_occ_month.csv.gz` | Employment, unemployment (by occupation of last job), long-term unemployment and sample counts for the 464 occupations, monthly, January 2015 to November 2026. October 2025 is missing at the source. | Current Population Survey basic monthly public-use files, US Census Bureau (public domain). Census occupation crosswalks 2010 to 2018 and the ACS public-use occupation grouping. |
| `exposure_by_model_occ.csv` | AI exposure scores for the 464 occupations, with 2019 and 2022 employment. Columns ending in `_imputed` flag scores filled with the major-group mean. | Eloundou, Manning, Mishkin and Rock (2024), repository `openai/GPTs-are-GPTs` (MIT licence). Anthropic Economic Index, observed exposure, files of March and December 2026 (CC BY 4.0); according to their documentation both rest on usage data from August and November 2025 and differ in how tasks are linked between O*NET editions. O*NET-SOC to SOC crosswalks, O*NET Resource Center (CC BY 4.0). |
| `occ2018_to_model_shares.csv` | Share of each Census 2018 occupation code that goes to each model occupation (one row per pair). 29 codes feed more than one model occupation. Used to assign survey respondents to exposure groups in `scripts/run_mechanism_checks.py` and to flag occupations in `scripts/run_estimation_checks.py`. | Census 2010 to 2018 crosswalk and the allocation of step 3 below. |
| `aggregate_monthly.csv` | Unemployment rate (seasonally adjusted) and job openings rate, monthly, December 2000 to November 2026. | Unemployment: BLS series in the original archive to 2018, then computed from the CPS files and seasonally adjusted with factors estimated on the overlap. Job openings: JOLTS total nonfarm job openings rate (BLS, via FRED series JTSJOR). The November 2026 value repeats October. |

## Harmonisation in brief

1. The CPS reports Census 2010 occupation codes to December 2019 and Census 2018 codes from January 2020.
2. Census 2010 codes map to the 464 model occupations through the Census Bureau's ACS public-use grouping.
3. Census 2018 codes map back to 2010 codes through the Census crosswalk. 29 of the 2018 codes feed more than one model occupation (4.2% of employment); they are split by iterative proportional fitting on 2019 and early 2020 employment.
4. Exposure scores go from O*NET-SOC or SOC 2018 codes to Census 2018 codes and then to model occupations, weighted by 2022 employment.

Military occupations and ten residual "all other" codes are outside the model. They hold 0.77% of employment.
