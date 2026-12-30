# ECG reliability investigation
1. Verify PhysioNet 1.0.3, archive integrity, lead metadata, annotations and patient isolation.
2. Derive waveform features and fixed training statistics. Compare prevalence, logistic regression and forest. Freeze Phase 1 handover on development results.
3. Fit two 1D networks. Lock calibration, operating thresholds and review policies on development data.
4. Evaluate once on fold 10. Estimate patient-aware uncertainty, computational cost, subgroup outcomes and review workload.
5. Package local research viewer, verify seven routes, test controls, document results, caveats and reproduction.

## Status
All five milestones completed for the 100 Hz study. Both source rates audited. See PROGRESS.md for execution history, docs/final_validation.md for the test record and DECISIONS.md for prespecified choices. Optional follow-up work includes validating independent sites and measuring seed variability.
