# Amplitude normalization and early seizure detection across EEG datasets

This directory extends xAI-VNS with a separate offline seizure-detection study. The original authorization study remains available at https://doi.org/10.5281/zenodo.22849836. These experiments do not assess clinical stimulation.

## Results

The results directory contains primary counts, all source operating budgets, paired participant bootstrap estimates and a voltage-gain check. A/B/F use five original case identifiers and C/D/E use the expanded source cohort. A/C retain the original features, B/D correct ratios, and F/E additionally normalize dimensional features by the initial RMS reference. LL uses adaptive line length. Hybrid takes the larger threshold-scaled E and LL score before persistence and independent source calibration.

Split 0 is the original participant grouping. Splits 1–5 repeat grouped validation in the same 23 participants. The early count for E exceeded LL in every partition. Only the original grouping was used for external evaluation. The separate Siena, Helsinki and Penn analyses were exploratory. Treat the two-start budget as a calibration target. Compare observed workloads before interpreting coverage.

## Reproduction

This GitHub directory provides analysis code and summary results. The study's accompanying Supplementary File S1 supplies the required input assets, feature caches, fitted models, manifests, outcome records and validation scripts. No raw patient recordings are committed. To rerun from a clean folder extract S1, preserve its assets and follow its README and START instructions. Run run.ps1 first on Windows 11 x64. Then run extension/run_extra.py with the same virtual environment. The original Windows run identifier is machine-dependent. The supplemental extension locates its matching original results automatically. Run extra/check.py from the extracted supplement to verify the additional results independently. The sensitivity script runs from analysis. Use the original directories in S1 for those checks.

Data sources: CHB-MIT and Siena on PhysioNet, Helsinki NEMAR nm001121 v1.0.1 and Penn nm000456 v1.0.2. Source terms apply, including CC BY-NC-SA 4.0 for Penn adaptations. Never commit local EEG caches or participant-level data. The independent adult validation protocol is a proposal. No new adult cohort was tested.
