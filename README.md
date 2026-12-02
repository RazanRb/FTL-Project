# FTL Project
Acoustic and vibration analysis of stored-grain insects and infestation density.

## Setup
Use Python 3.10+ in a virtual environment.
```bash
python -m pip install -r requirements.txt
python -m jupyter notebook
```
Place the original CSV and Data Key in `data/raw/usda_beetle/` locally and run `notebooks/01_usda_data_loading.ipynb`.

## Scope
Separate WAV audio and CSV vibration pipelines. USDA Beetle Vibration supports density analysis within wheat only. A-SPID may support material comparisons subject to labels and license verification. No trained model or validated real-time system is claimed.

## Workflow
Audit sources and licenses, preserve raw files, inspect labels and grouping, extract signal features, then evaluate a baseline on independent groups. Use MAE/RMSE for density and precision/recall/F1 for detection if labels permit.

## Team handoff
Data/research: inventory and licenses. Hardware: WAV and recording metadata. AI/software: pipeline and evaluation. Blank templates are in `data/metadata/`. Do not upload restricted data or unpublished sensitive material; this repository is public at setup. Existing PDFs are retained.
