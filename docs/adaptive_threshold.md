# Engineering issue: fixed threshold under noise
Previous detector used 0.05 full-scale RMS threshold. When background exceeds it, bursts merge. Candidate: max(0.005, median(envelope) + 6 * 1.4826 * MAD(envelope)). Same 1 ms smoothing, 3 ms minimum and 2 ms gap as before. Offline full-window estimate.
## Local reproduction results
Mean TP/FP/FN per one-second recording, ten seeds per noisy condition, clean once. Local numerical reproduction of detector and experiment, not full Colab execution.
| Case | SNR/level | Fixed TP/FP/FN | Adaptive TP/FP/FN |
|---|---|---|---|
| equal | clean,30,20,10 (each) | 4/0/0 | 4/0/0 |
| equal | 0 | 0/1/4 | 4/0/0 |
| equal | -10 | 0/1/4 | 0.3/0.2/3.7 |
| mixed | clean,30,20,10 (each) | 3/0/1 | 4/0/0 |
| mixed | 0 | 0/2.1/4 | 2.9/0.4/1.1 |
| mixed | -10 | 0/1/4 | 1/0/3 |
| noise only | clean,30,20,10 (each) | 0/0/0 | 0/0/0 |
| noise only | 0,-10 (each) | 0/1/0 | 0/0/0 |
Noise-only levels use reference RMS 0.1, not SNR. All values from synthetic fixtures; no real insects or hardware. Parameters provisional, no held-out tuning. Onset matching only, not event duration accuracy. Adaptive is not a denoiser and does not solve severe noise. Sustained activity can contaminate background estimate. Validate on real labeled recordings; streaming adaptation not implemented. Run notebooks/04_adaptive_threshold.ipynb to reproduce and export per-trial CSV.