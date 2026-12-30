# Review experiment
A retained ECG contributes the fraction of its five label decisions that disagree with the reference. Selective risk averages this fraction over retained ECGs. Each record has equal weight. Exact error counts any mismatch once. Neither estimates patient harm.

## Strategies
- Entropy averages −p log₂ p − (1−p) log₂(1−p) across calibrated labels. It is highest near a half and measures ambiguity under this model.
- Margin uses one minus the smallest absolute distance to a class-specific F1 cutoff. It can identify uncertain decisions away from a half.
- Quality averages training percentile ranks for waveform proxies in the [dictionary](feature_dictionary.md). Higher indicates more unusual measurements. Expert tags are reserved for auditing.
- Combined takes the unweighted mean of quality and entropy. This simple weighting is a hypothesis.
- Dropout averages per-label population SD of 16 calibrated probabilities with independent dropout masks on the pooled representation. Only the head is stochastic. Batch normalization stays in evaluation mode. This approximates variation within one fitted model and cannot capture all uncertainty or identify distribution shift.
- Random assigns one fixed seed-42 uniform score per record. Comparisons are conditional on that draw. Ties use a seeded secondary order.

Sort by ascending score and retain the nearest whole number to the requested coverage times group size, at least one. Coverage is the retained share. Workload is the complement. AURC is mean risk over all nonempty prefixes, lower is better. The simulator recomputes prefixes inside each subgroup. The downloadable review tables compare 100%, 95%, 90%, 80% and 70% across all test ECGs.

Separate record-level statuses use frozen fold 9B rules. Review required means combined score above its 80th percentile. Otherwise Elevated uncertainty means entropy above its 75th percentile. Remaining records receive Prediction available. Incompatible recordings produce Unsupported input. For Residual the cutoffs were 0.54903 and 0.58015 respectively. The research workflow does not prescribe care.

On fold 9B current residual Hamming risks at 80% were 0.0903 entropy, 0.0983 margin, 0.1194 quality, 0.0969 combined, 0.1009 dropout and 0.1147 random. These use tuning observations. See [fold 10 estimates](evaluation_results.md) for independent results. Cutoff-based deferral and quota-based deferral answer different questions.
