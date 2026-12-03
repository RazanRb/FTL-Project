# Rice Acoustic Sensor — research audit
Bouthina Ammar | FTL Project | 2026-12-03

Source: https://github.com/cbalingbing/Rice-Acoustic-Sensor
Paper: https://doi.org/10.1007/s12571-024-01493-6
WAV reuse license remains unverified; public access is not permission to redistribute.

## Observed results (Colab audit)
75 WAV files inspected, zero read errors, zero size mismatches, zero nonfinite or constant recordings. 72 insect recordings (24 each RD, SO, TC), 3 unlabeled MEMS tests. 66 long recordings (600 s), 6 short recordings (180 s, HBP 6 and 12), all 8 kHz mono PCM16. Three MEMS tests: 48 kHz stereo PCM32, 30 s, all flagged for potential clipping at absolute amplitude >=0.999. No such flags in the insect recordings.
Median full-recording RMS: long 0.000057, short 0.003734; median exact-zero samples 48.715781% vs 0.353472%. Median relative energy 2500–4000 Hz: long 7.159404%, short 0.704085%. Different preprocessing is suspected, not proven. Six-file test did not support alternating zero samples. Preserve all original files; analyze long and short separately.
Primary EDA: 66 long recordings, 22 per species; 20 evenly spaced nonoverlapping 1 s windows per recording; 1320 windows, 12 features, zero extraction errors or missing feature values reported. Median aggregation at recording level. Species median spectral centroid (Hz): RD 675.463447, SO 1017.098738, TC 886.507600. RMS medians approximately 0.000023, 0.000022, 0.000023 respectively. Descriptive results, not validated discrimination.

## Use and limitations
Metadata v1.0: 75 rows, 57 fields, no duplicate IDs or paths, 66 primary EDA eligible. Species labels provisional from filenames. Conservative split groups RICE_SERIES_RD/SO/TC (24 each) and RICE_MEMS_TEST (3); independent experimental replicates unverified, one candidate series per species prevents reliable held-out species-classification evaluation. Do not randomly split windows or treat MEMS tests as negatives. No verified sample-linked mass/count/density; published protocol 500 g and 20 insects (40/kg) is not a recording-level label. Rice only. No binary detection or density regression supported. No final training approval.
Use only as complementary descriptive research and potential pipeline compatibility check subject to license. Nyquist at 8 kHz is 4 kHz: do not apply ASPIDS 500–6000 Hz bandpass unchanged. Published 93.75–2500 Hz bandpass is a candidate for testing, not an approved filter. Do not remove exact zeros automatically.
USDA and ASPIDS remain the primary modeling priorities.

## Deliverables shared separately
Bouthina_Rice_Acoustic_Data_Audit_EDA.ipynb (extracted from original Colab; not rerun end to end after separation), Rice_Metadata_v1.0.csv, Rice_Data_Dictionary_v1.0.csv, Rice_Final_Audit.csv, Rice_Window_Features_EDA.csv, Rice_File_Features_EDA.csv, Rice_Species_Summary.csv, other audit tables and figures, Bouthina_Rice_Acoustic_Research_Report_v1.0.docx, Bouthina_FTL_Data_Issue_Log_v1.2_2026-12-03.docx. Private handoff document is not for public repository. This list is not proof of upload.
