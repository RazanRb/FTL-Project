# FTL Project — Acoustic Detection of Stored-Grain Insects

Frontier Tech Leaders Syria 2026. Research prototype investigating how grain type affects acoustic/vibration signals, insect detection and infestation density estimation.

## Latest experimental prototype (V2)

- [FTL_live_detection_v2.py](FTL_live_detection_v2.py): standalone real-time acoustic inference with embedded V2 model and V1 comparison.
- [FTL_live_detection.py](FTL_live_detection.py): original standalone V1, retained for reproducibility.
- [V2 model parameters](models/aspids_lr_drop_band_experimental.json): 11 effective features; the 500–1000 Hz ratio is excluded from the decision by a zero coefficient, while all 12 measured features remain visible.
- [Original V1 model](models/aspids_lr_augmented_experimental.json), [model selection](docs/final_model_selection.md), [deployment guide](docs/mahmoud_monitored_deployment.md).
- Training and evaluation history: [notebooks](notebooks).

## Quick start on Raspberry Pi

Use Python 3.10+ with NumPy, SciPy and ALSA capture tools installed. In an existing virtual environment with dependencies available:

```bash
arecord -l
python3 FTL_live_detection_v2.py --device hw:1,0 --channel 0 --seconds 60
```

Replace the device and channel if the actual hardware configuration differs. The example uses the ALSA device and channel from the latest reported tests. Do not run two capture processes simultaneously. The standalone script accepts 48 kHz stereo S32_LE input, selects one channel, resamples to 24 kHz and calculates features per second. It reports V1 and V2 scores every ten seconds and saves private diagnostic logs under the user's home directory. It does not save raw audio. For offline replay, use `--replay-wav path/to/file.wav --channel 0 --seconds 60` instead of `--device` with compatible PCM32 stereo 48 kHz audio.

## Results and limitations

The V1 model uses balanced logistic regression with noise and gain augmentation (432 ASPIDS files, 30 connected groups, 2,160 training vectors). V2 is an exploratory refinement, not a replacement validated on independent insects. Removing the 500–1000 Hz feature reduced positive outputs on five local development recordings from 30/30 to 10/30. Exploratory mean group balanced accuracy across five source-domain scenarios was 78.89% for V1 and 75.56% for V2; worst-case values were 66.67% and 50.00%, respectively. These reused grouped evaluations are not independent target accuracy.

In two reported live 60-second V2 diagnostic runs, the model produced six positive outputs during simulated mechanical vibration and six negative outputs during the quiet condition. V1 produced positive outputs in both runs. All twelve blocks were valid, with zero recorded unprocessed input frames and near-clipping samples. Feature/inference P95 was approximately 44.90 ms (vibration) and 44.71 ms (quiet); this is not end-to-end latency. These are mechanical tests, not live-insect validation, and cannot be interpreted as detection accuracy or as separate results for each grain.

The separate USDA Beetle Vibration Random Forest density model uses four pre-extracted vibration features from 159 wheat measurements. Grouped cross-validation MAE was 9.965 insects/kg, RMSE 11.871 insects/kg and R² 0.296. No compatible live vibration density pipeline or cross-grain density validation is established.

The prototype is experimental: no verified infestation alarm, automatic pest-control action, commercial readiness, or field accuracy is claimed. Future work includes independent live-insect tests, grain-specific evaluation, domain adaptation and potential CNN comparison.

## Research setup and data

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Place the original USDA CSV and Data Key in `data/raw/usda_beetle/` locally and run `notebooks/01_usda_data_loading.ipynb`. Keep WAV acoustic data and CSV vibration data separate. Audit data sources, labels, licenses, groups and quality before training. Keep related samples together during evaluation to avoid leakage.

## Team

- Razan Rai Al Balha — AI, software, signal processing and integration.
- Bouthina Ammar — data and research.
- Mahmoud Mawed — hardware and recording.

This repository is public. Do not upload private recordings, diagnostic logs, restricted datasets or unpublished sensitive material. Existing research reports and earlier implementations are retained.
