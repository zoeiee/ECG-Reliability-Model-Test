# When does abstention reduce ECG annotation error?

**Retrospective analysis of PTB-XL 1.0.3**  
The central question was whether calibration, model uncertainty and waveform quality could identify recordings whose automated labels were more likely to disagree with the reference.

## Summary
At a nominal 80% retention budget, mean binary entropy reduced residual-network Hamming loss from 11.91% under a seeded random policy to 9.04%. Of 2,158 eligible ECGs, 432 were deferred. Deferred cases were disproportionately positive for several classes. The combined score produced 9.64% risk and waveform quality alone produced 12.07%. In this experiment, giving the quality score equal weight weakened the entropy result.

![Risk and class trade-offs](screenshots/05-simulator.png)

## Biological context and cohort
An ECG measures surface potential differences associated with cardiac activation and recovery. Atrial depolarization contributes to P, ventricular activation to QRS and ventricular recovery to T. Electrical orientation matters, so lead order and voltage scaling are essential. The [primer](../docs/primer.md) connects physiology, sampling and signal processing.

[PTB-XL](../docs/data_sources.md) includes 21,799 ten-second ECGs from 18,869 patients collected in 1989–1996. We verified both rates and used the 100 Hz copy. We excluded 411 ECGs without a diagnostic superclass, preserving 21,388 from 18,617 patients. We retained unknown-likelihood SCP keys and allowed simultaneous annotations. The learning target measures reference presence. We did not independently verify diagnoses.

## Experiment
We tested whether waveform learning improved ranking, whether calibration reduced probability error, whether artifacts marked difficult cases and whether uncertainty, quality or their combination reduced error at matched coverage. The [protocol](../docs/evaluation_design.md) used 17,084 training ECGs, 1,089 to fit calibration, 1,057 for tuning and 2,158 from 1,877 patients for final evaluation. Patient sets were disjoint. Reports, identifiers, validation, demographics and artifact annotations never served as model features.

The 234 voltage descriptors capture amplitude, Fourier power, timing and signal integrity. We compared three feature pipelines with two networks on original training-standardized waves. The [architecture and pilot](../docs/model_card.md) document temporal convolution, residual shortcuts and training. We fitted per-class [Platt calibration](../docs/calibration.md), then selected separate decision thresholds. The primary review policy ranked mean entropy. [Secondary comparisons](../docs/uncertainty_methodology.md) used distance to cutoffs, quality scores, their specified alternative, stochastic dropout and random retention.

## Findings
The plain CNN achieved macro AUROC 0.9276 and macro AP 0.8245. The prespecified residual model achieved 0.9211 and 0.8137. The forest reached 0.8545 and 0.6930. Paired macro AUROC differences against forest were +0.0731 for CNN and +0.0666 for Residual. The latter had a 95% interval of +0.0581 to +0.0757. CNN exceeded Residual by 0.0065, with interval 0.0030 to 0.0102. This small gap is conditional on one training seed. Greater depth did not confer an advantage here.

Residual macro Brier fell from 0.0896 to 0.0834, ECE from 0.0534 to 0.0149 and log loss from 0.3082 to 0.2760. Ranking was unchanged at reported precision. F1-optimized cutoffs ranged from 0.3236 for HYP to 0.4645 for NORM. They raised macro F1 from 0.7285 at a fixed half to 0.7437 while increasing Hamming loss from 0.1121 to 0.1168. The Youden cutoffs yielded F1 0.7142. Different prevalence and probability distributions change the trade-off.

### Workload and errors
Among 1,726 retained records, entropy risk was 9.04% (95% interval 8.30–9.75%). The paired decrease from random was 2.87 percentage points (2.36–3.35). At full coverage it was 11.68%. Entropy AURC was 0.0583 versus 0.1172 for random. Margin risk at the same coverage was 9.52% and dropout risk 10.35%. The latter's extra computation showed no benefit over entropy here.

| Class | Retained positives | Deferred positives | False negatives retained | Recall retained |
|---|---:|---:|---:|---:|
| NORM | 904 | 59 | 51 | 94.36% |
| MI | 361 | 189 | 106 | 70.64% |
| STTC | 334 | 187 | 64 | 80.84% |
| CD | 336 | 160 | 88 | 73.81% |
| HYP | 157 | 105 | 70 | 55.41% |

HYP lost 40.1% of its positives to deferral compared with 6.1% for NORM. Even on retained records, 30.53% had at least one label mismatch. The full residual test set contained 165 recordings with an incorrect bit assigned at least 90% confidence. Deferral changes the evaluated population. Human review outcomes and staffing cost were never measured.

### Signal quality and subgroups
Residual AUROC was 0.9139 on 513 ECGs with documented artifacts and 0.9234 on 1,645 without documentation. The difference interval of −0.0289 to +0.0083 included zero. Only two test records had electrode problems, precluding a stable estimate. Static noise was documented on 307 and burst noise on 38. Under the fixed combined rule the deferral fraction was 6.69% for ages 0–39 and 34.26% for ages 80–89. The older group also had higher error. Age masking, case mix, site and repeated recordings complicate comparison. See the [quantitative appendix](../docs/evaluation_results.md) for recorded sex, site, device and quality groups. These associations do not establish cause.

### Computational cost
The Apple M4 used MPS for training and two PyTorch CPU threads for inference. Warm median single-record forward times were 0.427 ms CNN, 0.843 ms Residual and 14.706 ms forest. The neural models processed approximately 4,621 and 2,537 ECGs/s in batches of 64. Residual preprocessing took 0.016 ms. Reusing its deterministic trunk for 16 dropout head draws raised median forward time to 0.886 ms. The combined preprocessing, stochastic inference, calibration and entropy path took 0.883 ms. Separate medians vary with scheduling. Thirty single-record and ten batch timings followed warm-up, on development data. Timings exclude disk, waveform quality extraction for review, attribution, network and rendering. They do not measure a live service.

## Statistical limits and next experiment
One thousand patient-cluster bootstrap draws with replacement carried every ECG in each sampled cluster and used identical draws across models. Percentile intervals condition on fixed fitted models, thresholds and random ranking. We did not correct exploratory subgroup comparisons for multiplicity. Neither label noise, retraining variance nor population shift is captured. Before broader claims, freeze the protocol and evaluate across independent acquisition settings and seeds. This study offers no evidence of clinical benefit.
