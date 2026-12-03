# ASPIDS research deliverables

Source: [Kaggle ASPIDS](https://www.kaggle.com/datasets/dkadyrov/stored-product-insect-database-spidb-aspids). MIT declared on Data Card; separate WAV copyright notice not located. Keep applicable notices. Raw audio is not stored in this repository.

## Start here
- [Research findings](../Bouthina_ASPIDS_Research_Findings.md)
- [Split group summary](../../data/metadata/ASPIDS_Split_Group_Summary.csv)
- [Source path resolver](../../notebooks/Bouthina_ASPIDS_Load.py)
- [Filtering summary](ASPIDS_Filtering_Summary.csv)
- [Band energy summary](ASPIDS_Band_Energy_Summary.csv)
- [Signal quality summary](ASPIDS_Signal_Quality_Summary.csv)

## Files shared separately with the AI lead
Use the research handoff package for the original Metadata v1.1 (1128 rows), Data Dictionary v1.1, reconstructed audit notebook, Word reports and detailed EDA tables. These are not necessarily present in GitHub. Attach original ASPIDS in Kaggle using Add Input, locate the dataset root, and provide the metadata file to the resolver. Do not infer labels from filenames alone.

Labels are provisional, only three negative split groups exist, and density is unavailable. Use connected session-experiment groups, check overlapping recording intervals and class coverage, and keep related windows and channels together. No validated classifier or deployment filter is claimed.
