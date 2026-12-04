# Mahmoud — diagnostic Raspberry Pi integration
**Not a field-ready detector.** Quiet and click fixtures produced saturated positive scores. Do not trigger infestation alarms or control equipment. Purpose is capture/latency/format integration only.
On Pi Zero 2 W or Pi 3 with Bookworm, verify actual ALSA device with `arecord -l`; confirm sensor model and that channel 0 is active (known only for supplied fixtures). No assumption of identical devices. Use existing Python venv or create with system packages:
```bash
sudo apt install python3-numpy python3-scipy alsa-utils python3-venv
git clone https://github.com/RazanRb/FTL-Project.git
cd FTL-Project
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -c 'import numpy, scipy; print(numpy.__version__, scipy.__version__)'
arecord -l
```
If repo already exists, use git pull --ff-only instead of clone. Replace hw:0,0 only after confirming capture device. Known previous command format S32_LE, 48 kHz, stereo. No SoX gain/remix. From repo root (bash):
```bash
set -o pipefail
arecord -D hw:0,0 -f S32_LE -r 48000 -c 2 -t raw | python -u -m src.audio.pi_diagnostic --model models/aspids_lr_experimental.json --channel 0 | tee diagnostic.jsonl
```
Ctrl-C to stop. Expected first score after 10 s + 64 sample lookahead + compute/buffering, then one per 10 complete seconds. JSON status experimental_unvalidated is not a decision. invalid_audio means at least one invalid window; no score. Capture EOF/errors require restart; discard incomplete block. No ALSA overrun recovery/automatic gap detection; capture stderr and reject runs with overruns. No clipping gate on raw input beyond resampled-window check; inspect raw audio separately. Timing field last_window_feature_inference_ms is NOT whole-block or end-to-end latency.
Test 60 s quiet and 60 s controlled clicks separately; record actual capture duration and timestamps, device/model, OS, Python/NumPy/SciPy versions, CPU/RAM, capture stderr, score logs, and raw WAV privately. Measure end-to-end latency including capture and resampling separately. Deliver logs to Razan, metadata to Bouthina. Then matched independent grain samples, verified negative and positive, same sensor/gain/mass/temp and known species/count, randomized replicated setup, no density inference from this model. Do not use any output for pest decisions before independent evaluation.

## Notebook 19 update
Use [monitored deployment guide](mahmoud_monitored_deployment.md) for new bounded capture tests and detailed logs. Existing diagnostic command remains available. Physical Pi acceptance pending.
