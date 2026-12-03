# ASPIDS — Data & Research handoff
Bouthina Ammar | 2026-12-03 | Research candidate, not validated model data

Source: https://www.kaggle.com/datasets/dkadyrov/stored-product-insect-database-spidb-aspids
Paper: https://doi.org/10.3390/s24206736
Kaggle Data Card declares MIT (screenshot supplied 2026-12-03); separate WAV copyright notice not located. Preserve source attribution and applicable notice/license; do not redistribute raw WAV here.

## Audit results
- 11,761 WAV files; reconstructed timing is estimated, assumes contiguous segments, with scoped date correction and repair of 360 files.
- 4,872 unique full temporal matches; 5,329 no overlap; 1,488 partial/ambiguous; 72 multiple full matches. Unique matches are provisional, not verified labels.
- 4,512 conservative binary candidates across all channels (4,376 positive, 136 negative). Unconfirmed absence, unknown insect, nonspecific insect and speech excluded from candidate set, not relabeled.
- Internal microphone channels 4 and 5 (published system mapping, not individually verified): 1,128 files, 24 kHz mono PCM_24 WAV, 415 sessions, 44 experiment rows; 1,094 positive and 34 negative files. 1,107 basic signal checks passed; 21 potential clipping flags. 865 eligible for exploratory analysis under duration >=1 s and basic signal check.
- Metadata v1.1 contains 56 fields; 30 connected session-experiment split groups (27 positive, 3 negative). Grouping prevents splitting known session/experiment links, not all possible leakage. Negative groups: rice, corn flakes, wet rice, one each. Independence not established.
- No sample mass or reliable density label in this subset; do not use for density regression. No confirmed per-window insect activity.

## EDA
Channel 4 only; up to 10 nonoverlapping 1 s windows per eligible file; 2,932 windows from 432 files, 293 sessions, 44 experiment rows, zero reported extraction errors. Median aggregation window -> file -> session/experiment -> experiment. Descriptive only.
Rice RMS median 0.003301 (negative) vs 0.001200 (positive); corn flakes 0.004480 vs 0.002850. Relative spectral energy 500–6000 Hz (%): rice 0.022600 vs 0.771251; corn flakes 0.063428 vs 0.286596. Only one negative experiment row per material. Confounding by material, insect species, session and sensor remains.
Offline Butterworth bandpass 500–6000 Hz, order parameter 4, sosfiltfilt with context: 2,932 windows, zero reported errors. RMS after filtering rice 0.000045 vs 0.000052; corn flakes 0.000089 vs 0.000054. No evidence of improved classifier performance; noncausal filter not approved for real-time deployment.

## Handoff to AI/software
Use split_group_id for any exploratory split; never split channels or windows randomly. Check class coverage and overlap of recording intervals; avoid using identifiers, labels, durations or audit flags as predictors. Treat file-level labels as weak labels. Report class metrics and limits, not generalization claims. Compare raw and causal filtering only with appropriate grouped evaluation. Separate WAV acoustic data from USDA vibration CSV. Coordinate sensor/domain differences with hardware lead.
Prepared deliverables (to be uploaded separately): Bouthina_ASPIDS_Data_Audit_EDA.ipynb, ASPIDS_Internal_Mic_Metadata_v1.1.csv, ASPIDS_Data_Dictionary_v1.1.csv, ASPIDS_Split_Group_Summary.csv, Bouthina_ASPIDS_Research_Report_v1.0.docx, Bouthina_FTL_Data_Issue_Log_v1.1_2026-12-03.docx, EDA tables. Notebook reconstructed from prior workflow; CSV mode reported tested, raw mode not fully validated. This summary is not a claim that those files are already in the repository.
