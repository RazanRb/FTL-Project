# USDA Bug Bytes — research findings
Bouthina Ammar | FTL Project | 2026-12-03

Source DOI recorded in project metadata: https://doi.org/10.15482/USDA.ADC/1504600
Source license recorded as CC0 / US Public Domain; retain original license evidence and attribution.

## Inventory and scope
95 WAV files and 95 source descriptions, 3 source fields, no missing source fields or duplicate rows. All 95 matched one-to-one. Keyword screening returned 14 candidates. Selected 9 stored-grain recordings (A.3–A.11) and 2 supplementary dry dog food recordings (A.1–A.2); 84 excluded from current analysis, not deleted. A.12 is cockroach arena activity; E.1 is wheat stem activity; F.7a/b are communication sounds.

## Technical audit
SoundFile failed on A.1–A.7 (SF_INFO struct incomplete); wave and SciPy decoded all seven. Final SciPy audit: 11/11 decoded, mono PCM16, zero remaining errors, constant signals or nonfinite samples. Five at 25 kHz, four at 20 kHz and two at 50 kHz. Four maize microphone recordings have measured durations differing from descriptions. A.8 potential clipping 0.000239%; A.2 DC offset -0.1123911. Seven recordings have peak amplitudes near 0.998; previous processing is possible but not proven.
A.5/A.6 nominal sensor frequencies 40/30 kHz exceed recorded Nyquist 25 kHz; original ultrasonic frequencies cannot be inferred directly.

## Exploratory results
Welch PSD with Hann, 2048 samples, overlap 1024, constant detrend; no extra filtering or resampling. Full-recording energy fractions within 500–6000 Hz: A.7 Piezo 85.82%, A.3 PVDF 37.13%, A.4 accelerometer 60.99%, A.5/A.6 18.77%/18.20%. A.11 has 99.52% of PSD energy below 100 Hz, dominant bin 48.83 Hz; possible interference, not established. A.5/A.6 have 61.02%/63.69% at or above 10 kHz. These are descriptive energy fractions, not measured filter performance or insect-specific energy.
167 non-overlapping complete 1 s windows, 16 features plus 5 identifiers, zero extraction errors. 127 primary windows and 40 supplementary. 77 missing above-10-kHz values are expected for 20 kHz recordings. Aggregate via median per recording (11 rows, 21 fields). A.3 and A.7 median crest factors 20.95 and 15.16. Do not treat windows as independent.
Technical note: original whole-file and window PSD band definitions handle the 10 kHz endpoint slightly differently; harmonize before reuse. Whole-file ZCR was not measured; window ZCR uses raw sign changes and may be affected by DC offset and sample rate.

## Limitations and recommendations
Metadata: 95 rows, 42 fields; dictionary 42 rows, 5 fields. No duplicate sample IDs or paths. No verified density labels; A.2 documents one larva but no mass. No verified matched negative controls or independent experiment groups. All training eligibility flags false. Wheat recordings use contact/ultrasonic sensors and S. oryzae larvae; maize uses microphones and two other species/life stages. Cannot isolate grain effect or rank sensors. Use complementary EDA and pipeline tests only, not final model training, density estimation or binary detection.
Razan: preserve sensor modality, native sample rate, recording IDs and missing values; use SciPy PCM16 decoding; investigate A.11 separately; do not apply a universal 500–6000 Hz bandpass without testing.
Mahmoud: contact sensors merit controlled tests; document gain, coupling, noise, ADC bandwidth, sample rate and anti-alias filtering. Capture of 40 kHz directly requires sample rate above 80 kHz and suitable analog bandwidth; not a hardware selection mandate.
