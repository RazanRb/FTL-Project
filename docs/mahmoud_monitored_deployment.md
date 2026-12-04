# Mahmoud — monitored deployment test (Notebook 19)
Use Pi 3 Model B / Bookworm / INMP441 as reported, verify actual device and channel. Existing tests need not be discarded. This is diagnostic only; model score is not a reliable infestation decision.
From repo root:
```bash
git pull --ff-only
source .venv/bin/activate
arecord -l
git rev-parse HEAD
sha256sum models/aspids_lr_augmented_experimental.json
mkdir -p -m 700 "$HOME/ftl-private-runs"
```
If no venv yet, follow previous guide. Do not run with sudo. Confirm hash equals d0afca0be6c035a2df1ec029a25c3bf0a4bceb985190efb3e21e348d6f7ad491. Verify hw:0,0 and active channel 0 before using commands; change only if actual configuration differs. Unique output paths, do not overwrite. 
```bash
python -u -m src.audio.pi_monitored --model models/aspids_lr_augmented_experimental.json --device hw:0,0 --channel 0 --seconds 60 --out "$HOME/ftl-private-runs/quiet_v2"
python -u -m src.audio.pi_monitored --model models/aspids_lr_augmented_experimental.json --device hw:0,0 --channel 0 --seconds 60 --out "$HOME/ftl-private-runs/clicks_v2"
python -u -m src.audio.pi_monitored --model models/aspids_lr_augmented_experimental.json --device hw:0,0 --channel 0 --seconds 600 --out "$HOME/ftl-private-runs/continuous_v2"
```
Run sequentially, check exit and summary before proceeding. No simultaneous other arecord. Expected 60/600 windows and 6/60 diagnostic blocks, 2,880,000/28,800,000 frames for full durations. For comparable model outputs use same private WAV with --replay-wav instead of --device and --seconds 30; old model requires trusted SHA256 from verified repository snapshot, not blindly computed from a suspect file. 
Each run contains events.jsonl, summary.json, model_snapshot.json and capture.stderr (capture mode). Return events, summary, stderr, model SHA, actual device/channel, OS, sensor, versions, commit, duration, screenshots and resource observations to Razan privately; metadata to Bouthina. Do not upload raw audio/private logs to public GitHub. If stderr or status failed/quality warning, preserve logs; do not call it successful. For raw WAV collection use separate documented protocol; this monitor does not save raw audio. CPU is Python process relative to one core; RSS sampled, not total Pi RAM; timing excludes I/O. Use actual system monitor if whole-device resource metrics needed. Stop with Ctrl-C; interrupted session not accepted as complete. No automated restart or alert. 
