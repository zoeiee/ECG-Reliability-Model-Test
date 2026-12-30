# Phase 1 • handover
PTB-XL 1.0.3 contains 21,799 ten-second ECGs from 18,869 patients. All 100 Hz signals read as 1,000 × 12 mV, one constant lead retained and no identical physical arrays. The 500 Hz copy is outside the training task. See data/metadata/waveforms.csv for both audits after acquisition.

21,388 eligible records from 18,617 patients contain NORM 9,514, MI 5,469, STTC 5,235, CD 4,898 and HYP 2,649. 411 lacked eligible annotations. Among eligible rows 4,912 have documented artifacts (drift 1,579, static 3,206, burst 580, electrode 28, overlapping), 16,476 have none documented. Empty fields cannot establish signal integrity.

The official partition gives 17,084 train (14,823 patients), 2,146 validation (1,089 calibration from 962 patients and 1,057 tuning from 955), 2,158 test (1,877 patients). Zero patient overlaps. See outputs/folds.csv and [protocol](evaluation_design.md).

The [234 features](feature_dictionary.md) include 12 × 19 lead summaries, limb consistency and five rhythm descriptors. Peak screening failed on 4.26% across the release. Development macro AUROC / AP / tuned F1 on 1,057 tuning ECGs were 0.5000 / 0.2600 / 0.4033 for prevalence, 0.8448 / 0.6558 / 0.6544 for logistic regression and 0.8664 / 0.7017 / 0.6684 for forest. Prior F1 predicts all labels at its own selected cutoffs. These are apparent development results. Carry the forest forward as primary traditional comparator. Historical annotations are imperfect and correlated. Reproduce with README through src.baselines.fit.

## Completed integrity check
The 500 Hz audit also covered 21,799 records, each 5,000 × 12 in mV. One constant lead and zero exact duplicate arrays were observed at this rate. Every physical array at both rates matched its saved digest when read again through WFDB's current read_record interface. The high-rate copy was not used for model fitting. See [source provenance](data_sources.md).
