# Design decisions
- Predict presence of diagnostic annotations from voltage alone. Keep all SCP likelihoods, including unknown. Exclude unmapped-only rows from supervised work.
- Use original 100 Hz voltages for learning. Audit both rates. Avoid augmentation, resampling and potentially morphology-changing filters in the primary analysis.
- Separate fold 9 by patient into calibration and tuning sets. No fold 10 decisions.
- Local benchmark exploration only. No uploads, diagnosis, personalized advice or external publication.
- Primary contrast fixed before final evaluation: Residual vs Forest on paired macro AUROC. CNN and prior/logistic provide context. Pilot jointly changes weighting, scaling, batch, LR, width, depth and dropout for a four-epoch feasibility check only.
- Primary selective analysis ranks mean binary entropy after Platt calibration with 80% retention, against seeded random order and all records. Supplement with minimum threshold distance, waveform quality, equal-weight combination and 16 head dropout draws for neural models. Report every policy irrespective of benefit. Binary decisions use tuning F1 thresholds. Independently set combined review alert above the tuning 80th percentile and elevated entropy above the tuning 75th percentile.
- Patient bootstrap resamples test patients as clusters, including all their ECGs, paired by replicate. Exploratory slices never feed back into models.
