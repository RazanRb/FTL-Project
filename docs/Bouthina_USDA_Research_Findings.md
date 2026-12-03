# USDA Beetle Vibration — research handover
**Bouthina Ammar — Data & Research | FTL Project | 2026-12-03**

## Source and scope
- Phillips, M. E., Morrison, W., and Gerken, A. (2026). Data from: Acoustic detection and classification of three stored product insect pests. USDA Ag Data Commons. [Dataset DOI](https://doi.org/10.15482/USDA.ADC/32663844.v1), CC0.
- Source description: adult beetles in 200 g whole wheat, 5, 20 and 40 insects/kg; substrate-borne vibration; metal plate and screw sensor deployments compared. The released CSV contains calculated features, not WAV or raw vibration waveforms. Exact sensor configuration for each row is not established.
- Full associated manuscript not available in the materials reviewed. Recording duration, sensor model, sampling rate, reason for omitted observations and independence of blocks remain unresolved.
- Dataset description reports up to 80% species classification accuracy using linear discriminant models; this is not an FTL result or density-estimation accuracy.

## Observed data quality
159 observations, 12 columns, 0 missing cells, 0 full duplicate rows, 0 duplicate IDs. Twenty observed Trial blocks (A–U excluding G). Eight complete, twelve incomplete; 21 of 180 possible species-density combinations absent within observed blocks (88.33% coverage). No zero-density observations. Missing combinations are not missing cells or negative samples.

| Species | 5 insects/kg | 20 | 40 | Total |
|---|---:|---:|---:|---:|
| R. dominica | 10 | 16 | 19 | 45 |
| S. zeamais | 16 | 20 | 19 | 55 |
| T. castaneum | 19 | 20 | 20 | 59 |
| Total | 45 | 56 | 58 | 159 |

## Exploratory findings
| Feature | Spearman vs density (all) | R. dominica | S. zeamais | T. castaneum |
|---|---:|---:|---:|---:|
| Av_Int | -0.1254 | -0.1902 | -0.1507 | -0.5743 |
| Av_Dur | 0.1154 | 0.1124 | 0.1932 | 0.1471 |
| Count | 0.3511 | 0.4889 | 0.6088 | 0.7140 |
| Freq | -0.2604 | -0.1827 | -0.4367 | -0.8394 |

Median Count rises with density in all three species. At 40 insects/kg, the medians are 116, 537 and 7204.5 respectively; type of insect matters. Overall Count medians at 5, 20, 40 insects/kg are 48, 210 and 578.5. IQR flags: Av_Int 2, Av_Dur 3, Count 22, Freq 0. No automatic deletion. All three provided logarithmic features match log10 within test tolerance; Count skewness changes from 2.3691 to -0.0723. Mean Freq 5.1207 kHz (3.7703–6.6968 observed range). Rice audio sampled at 8 kHz cannot faithfully represent frequencies above its 4 kHz Nyquist limit; vibration and audio are different modalities, so this comparison is a caution, not a quantified loss estimate.

## Recommendations for AI/software
- Exclude ID and Unnamed: 0 from model inputs. ID contains species/density-related codes. Use Trial for provisional grouped evaluation (GroupKFold or GroupShuffleSplit), not as a feature. Independence across blocks is unverified.
- Compare original and log-transformed feature sets with identical grouped splits; check coverage by species and density; report MAE/RMSE overall and by subgroup. Include Species only if genuinely available at inference, or evaluate separate species models when justified.
- Keep raw data unchanged. Count is pulses, not insects. No causal inference or predictive performance has been demonstrated by EDA.
- USDA alone cannot establish cross-grain generalization or detection of infestation vs absence. Do not combine these CSV features with WAV as identical measurements.

## Reproducibility and files
[Research notebook](../notebooks/Bouthina_USDA_Data_Audit_EDA.ipynb) reconstructs the Colab analysis; it has not been end-to-end tested after reconstruction. Place the original source files locally as indicated in repository README. [Column dictionary](../data/metadata/Bouthina_USDA_Data_Dictionary.csv).
The complete Word research report v1.0 (21 figures) and issue log v1.1 are separate artifacts; this Markdown is a concise repository companion, not a replacement. Numbers reflect the completed Colab analysis. No model was trained in this research workflow.
