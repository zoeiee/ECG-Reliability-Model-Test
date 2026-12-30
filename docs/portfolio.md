# Portfolio materials

## GitHub summary
A retrospective study of 12-lead ECG annotation models on PTB-XL with patient-independent evaluation, probability calibration and an interactive review-budget simulator. Explore which labels move out of the retained cohort as coverage falls.

## Three résumé bullets
- Audited 21,799 PTB-XL ECGs across both sampling rates and engineered 234 waveform features for a five-label benchmark with patient-disjoint training, calibration, tuning and testing.
- Trained two PyTorch waveform networks and three traditional comparators. The 1D CNN achieved 0.9276 macro AUROC and 0.8245 macro average precision on 2,158 held-out ECGs, versus 0.8545 AUROC for the forest.
- Built a FastAPI and React workbench to compare review policies. At 80% target coverage, residual-model entropy ranking reduced retained Hamming loss by 2.87 percentage points versus seeded random deferral, with 432 ECGs deferred.

Use these as project descriptions. Explain which parts you personally reviewed, modified and reproduced and disclose AI-assisted implementation where appropriate.

## Interview walkthrough
Start by drawing a 12 × 1,000 matrix. One row is one electrical viewpoint over ten seconds. Show how time pooling turns local features into a recording representation. Then explain why one patient appearing on both sides of the split could inflate apparent generalization. End by opening the simulator. Retaining easier ECGs changes the class distribution, so a lower retained error cannot be interpreted without review workload and missed labels.

If asked what surprised you, contrast the two questions. The plain CNN ranked better than the deeper network in this run. Adding a quality heuristic to entropy also weakened the primary result. Both motivate independent replication and careful feature ablation.

## 28 practice questions and answer cues
1. What does an ECG measure? Surface potential differences over time.
2. How do leads differ from electrodes? Leads combine measurements into electrical viewpoints.
3. How does QRS differ from T? Ventricular activation versus recovery.
4. Why inspect WFDB headers? Check rate, gain, baseline, channels and units before trusting amplitudes.
5. Why start at 100 Hz? Lower cost and a consistent supplied series, at the expense of high-frequency detail.
6. Why avoid a 50 Hz notch? It lies at the Nyquist boundary of this representation.
7. Why keep original voltages? Aggressive filtering alters morphology and edges.
8. What does FFT power omit? Precise time localization and phase.
9. Why mark missing peaks? A failed detector is different from zero rate.
10. Why avoid long-duration HRV claims? Ten seconds gives few intervals and misses slow variation.
11. Why allow NORM plus another code? The release contains overlapping annotations.
12. What does a zero SCP likelihood mean? Unknown likelihood for a present statement.
13. Why exclude records without mappings? Their five-bit target is unobserved.
14. How could report text leak labels? It may state the reference directly.
15. Why split by patient? Repeat traces can share stable individual features.
16. Why split fold 9 again? Separate score mapping from cutoff choice.
17. Why sigmoid outputs? Each label may be present independently of the others in the output representation.
18. What does a residual shortcut do? It lets the network learn a correction to a projected input.
19. What is macro AP? Equal mean of label-wise precision weighted by recall increments.
20. Why can micro and macro AUROC disagree? Pooling gives common decisions greater influence.
21. What does calibration change? The score scale and probability errors, often preserving ranking.
22. Why can low ECE mislead? Constant prevalence forecasts can be well calibrated yet uninformative.
23. How does Youden J differ from F1? It weights sensitivity and specificity equally while F1 combines precision and recall.
24. How does entropy differ from threshold distance? Maximum ambiguity at one half versus proximity to a chosen decision boundary.
25. What does head dropout miss? Uncertainty in fixed upstream representations and unknown acquisition shifts.
26. Why report class-specific deferral? A retained set may systematically lose difficult positives.
27. Why bootstrap patients? It keeps repeated recordings together in each paired draw.
28. What would support wider use? Independent cohorts, replications, prospective workflow research and explicit assessment of harms and workload.
