# ECG Reliability Intelligence
A local retrospective PTB-XL research workbench for waveform classification, calibration and selective prediction. The primary question is whether ranking uncertainty helps identify likely annotation errors at a fixed review budget. No diagnostic, clinical or triage use.

[Start with the physiological primer](docs/primer.md) · [Scientific report](reports/study.md) · [Results](docs/evaluation_results.md) · [Model card](docs/model_card.md) · [Interview guide](docs/portfolio.md)

![ECG waveform viewer](reports/screenshots/02-workspace.png)

**Measured on fold 10** • The plain CNN achieved 0.9276 macro AUROC. The prespecified residual model reached 0.9211 versus 0.8545 for the forest. At 80% target coverage, residual-model entropy ranking deferred 432 of 2,158 ECGs. Retained Hamming loss was 9.04% versus 11.91% for one seeded random order. Deferral removed 105 of 262 HYP positives. These are benchmark annotation results.

## Launch this prepared Desktop copy
Open [the workbench](http://127.0.0.1:8077) while its server runs. To start it again in Terminal, run the following. Press Control-C to stop a foreground server.

```sh
cd ~/Desktop/ECG-Reliability-Intelligence
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8077
```

The same server serves the built React app and API. The top selector controls the model across pages. Record numbers are local fold 10 positions. Enter a number and press Return, or open a case from Failure Analysis. Workspace and Classification use the selected ECG. Evaluation and Simulator use the test cohort. In Simulator, compare Entropy and Quality at identical coverage, then inspect positive counts by class. Download aggregate tables and position-indexed predictions from Governance. Keep exports local.

## Reproduce from a fresh checkout
Use a separate copy for retraining to preserve the measured run. Execute from the repository root in a POSIX shell. Tested with macOS arm64, Python 3.14.2, Node 26.7.0, npm 11.19.0, Git 2.51.0 and curl. Allow roughly 10–12 GB for the environment, range parts, archive, both extracted resolutions and derived files. Training detects CUDA, MPS or CPU. The lock captures this Mac. For other platforms resolve requirements.txt in a separate environment and check PyTorch compatibility.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip check
mkdir -p data/raw data/metadata data/processed data/splits outputs checkpoints
npm ci --prefix frontend
python -m src.data.download_dataset
python -m src.data.audit
python -m src.data.verify
python -m src.features.extract
python -m src.baselines.fit
python -m pytest tests/test_foundation.py -q
python -m src.train
python -m src.develop
python -m src.evaluate
python -m src.metrics.bootstrap
python -m src.report
jupyter nbconvert --execute --to notebook --inplace notebooks/*.ipynb
python -m pytest -q
npm run build --prefix frontend
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8077
```

In a second terminal with the server running and Google Chrome installed, run `npm test --prefix frontend`. For frontend development run `npm run dev --prefix frontend` and use the Vite address it prints. The proxy forwards API requests to 8077. The API schema lives at [/docs](http://127.0.0.1:8077/docs). Use `jupyter notebook` inside the activated environment for interactive exploration. Only load trusted local checkpoints and feature pickles.

The downloader verifies a pinned ZIP and publisher hashes. [Manual acquisition and credit](docs/data_sources.md). If only the large waveform cache is missing, use `python -m src.data.rebuild`. If only the forest artifact is missing, rerun `python -m src.baselines.fit` with the original lock and compare outputs. Run tests before serving. Avoid choosing further hyperparameters from the published test results.

## Repository map
| Location | Role |
|---|---|
| src/data, src/signal_processing | Acquisition, file validation, partitioning and display filtering |
| src/features, src/baselines | 234 features and three comparators |
| src/models, src/train.py, configs | Networks, optimization and experiment settings |
| src/develop.py, src/uncertainty | Calibration, threshold selection, policy construction |
| src/evaluate.py, src/metrics, src/report.py | Frozen scoring, patient bootstrap and quantitative appendix |
| src/inference, backend, frontend | Live local inference, FastAPI routes and React viewer |
| notebooks, tests | Executed EDA and reliability analyses, automated checks |
| data, checkpoints, outputs | Ignored local source, processed arrays, model files, logs and exports |
| docs, reports | [Phase 1 handover](docs/phase_1_handover.md), [validation](docs/final_validation.md), [screenshots](reports/screenshots/) and study findings |

[PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) by Wagner et al., PhysioNet, CC BY 4.0. The included ECG plots and screenshots are derived visualizations. See [source details and references](docs/data_sources.md).
