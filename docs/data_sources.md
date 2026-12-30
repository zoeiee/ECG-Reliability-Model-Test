# Data provenance and attribution
[PhysioNet PTB-XL version 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) is the sole clinical source. The publisher's ZIP link redirects to [the open bucket](https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip). Our last downloaded part was written 2026-12-28 07:48:07 UTC. The reconstructed ZIP has 1,839,504,686 bytes and local SHA-256 `2d98687a9c69c8df03dbd69e0c569b3363981a0f667861c279c747d4aec29812`. This archive digest pins the observed distribution. Verification also checked every listed file against the supplied SHA256SUMS.txt.

If automatic transfer fails, download the linked ZIP in a browser and save the unmodified file as data/raw/official.zip. Run the downloader again. It verifies the digest and extracts into data/raw without replacing existing originals. On a hash error inspect the affected file and restore a fresh copy in a separate directory. Never fill a gap with generated signals. The downloader retains range parts for interrupted sessions. data/metadata/source_manifest.csv lists version, URL, completion timestamp, relative name, bytes and hash for the ZIP and members. See data/metadata/waveforms.csv for physical hashes.

## Contents
- The metadata table ptbxl_database.csv covers 21,799 ECGs, 18,869 patients, 51 nonmissing site values, 11 device values, 17 missing sites. See outputs/fields.csv for completeness of all 28 columns. Dates and identifiers are de-identified. Code 300 masks ages above 89. Reports and validation fields are excluded from inputs.
- The scp_statements.csv table maps 44 diagnostic keys into five classes. Counts match PhysioNet. The supplied example groups by key presence. We hold out validation separately, exclude empty target sets and retain unknown likelihoods as annotated statements. See outputs/combinations.csv, cooccurrence.csv and likelihoods.json. The rarest observed combination NORM + MI + CD + HYP occurs once.
- Both records100 and records500 contain ten-second WFDB header and signal pairs for every row. Each reads in mV in order I, II, III, AVR, AVL, AVF, V1–V6. The 100 Hz copy supplies model inputs. The 500 Hz copy supports integrity checks only. No independent replication is implied.
- Quality fields are baseline_drift, static_noise, burst_noise and electrodes_problems. An empty field means no documentation. A source without the fields is unsupported by this protocol. Extra beats and pacemaker annotations describe signal patterns and are excluded from the artifact definition.

## Credit
The source uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve attribution, link the license and identify changes when sharing. Notebook plots and screenshots derive from PTB-XL by waveform visualization, optional filtering and aggregation. No project endorsement is implied.

- Wagner, Strodthoff, Bousseljot, Samek and Schaeffter (2022). [PTB-XL v1.0.3, PhysioNet](https://doi.org/10.13026/kfzx-aw45).
- Wagner et al. (2020). [PTB-XL, a large publicly available electrocardiography dataset](https://doi.org/10.1038/s41597-020-0495-6). Scientific Data.
- Pollard et al. (2026). [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z). Nature Health.
- Strodthoff et al. [Deep Learning for ECG Analysis](https://doi.org/10.1109/JBHI.2020.3022989). [Reference implementation](https://github.com/helme/ecg_ptbxl_benchmarking). Differences in release, pooling, validation and modeling preclude exact leaderboard comparisons.
