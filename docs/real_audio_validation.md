# Real audio validation — engineering results
Local numerical reproduction using both original uploaded WAV files and equivalent formulas from pipeline.py, advanced.py, adaptive.py. The Colab notebook calls the repository functions directly; full notebook execution in Colab has not yet been verified. No raw audio, per-window features, plots or event timestamps are published here.
## Recording inspection
Both files: 48,000 Hz, 30 s, 1,440,000 samples/channel, two channels, int32 PCM representation. Channel 0 active; channel 1 all zero in both files. Near-clipping fraction (abs(x)>=0.999) zero. No per-recording gain normalization. Hardware microphone model, exact recording command, effective bit depth and gain not yet confirmed.
| Recording | AC RMS (FS) | AC peak (FS) | Median 1 s RMS | Fixed candidate count | Adaptive candidate count |
|---|---:|---:|---:|---:|---:|
| quiet | 0.001870672 | 0.056815625 | 0.000129 | 1 | 1 |
| clicks | 0.002588981 | 0.161730894 | 0.000918 | 2 | 32 |
## Features
60 one-second windows, 42 candidate features per window: 7 basic, 4 band powers, 26 MFCC summaries, 5 adaptive event statistics. Fixed count and threshold are comparison metadata. Undefined mean duration and mean peak: 43 windows each; undefined mean onset interval: 51 windows. Do not silently replace NaN with zero.
## Interpretation
Adaptive threshold equals its minimum 0.005 in all 60 windows. Consequently, the observed difference is equivalent to comparing two fixed thresholds (0.05 and 0.005) on these recordings, not evidence that adaptation itself improved performance. Two adaptive events in the clicks recording touch a window boundary; possible split/double count. No true click count or timestamps; no precision/recall, no insect detection claim, no grain comparison. Quiet is not a verified negative insect sample. No hardware real-time benchmark. Only two recordings; no generalization.
## Reproduction
Open notebooks/05_real_audio_validation.ipynb in Colab. Upload original WAVs only into the private runtime. Outputs under ignored data/processed/real_audio_validation. Do not commit notebook outputs or raw audio.
