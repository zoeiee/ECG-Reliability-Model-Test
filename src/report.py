"""Render quantitative appendices from frozen evaluation artifacts."""

import json
from pathlib import Path

import pandas as pd


def main():
    study = json.loads(Path("outputs/results.json").read_text())
    intervals = pd.read_csv("outputs/bootstrap.csv", index_col=0)
    lines = [
        "# Fold 10 results",
        "All estimates are record-weighted. Each table uses the same 2,158 eligible ECGs unless a subgroup or coverage is specified. Dashes indicate unavailable metrics.",
    ]

    def table(title, head, rows):
        def value(x):
            return "—" if x is None else f"{x:.4f}" if isinstance(x, float) else str(x)

        lines.extend(
            [
                "## " + title,
                "| " + " | ".join(head.split()) + " |",
                "|" + "---|" * len(head.split()),
            ]
        )
        lines.extend("| " + " | ".join(map(value, r)) + " |" for r in rows)
        lines.append("")

    def metrics(d, keys):
        return [d[k] for k in keys.split()]

    table(
        "Platt probabilities with tuned F1 cutoffs",
        "Model AUROC Micro-AUROC AP F1 Brier Log-loss ECE Hamming Exact",
        [
            [
                n,
                *metrics(
                    v["scores"]["f1"], "auc micro ap f1 brier logloss ece hamming exact"
                ),
            ]
            for n, v in study.items()
        ],
    )
    table(
        "Uncalibrated probabilities",
        "Model AUROC AP Brier Log-loss ECE",
        [[n, *metrics(v["raw"], "auc ap brier logloss ece")] for n, v in study.items()],
    )
    table(
        "Paired patient bootstrap · 95% percentile intervals",
        "Quantity Estimate Lower Upper",
        [[k, *v] for k, v in intervals.iterrows()],
    )
    lines.append(
        "Model differences refer to macro AUROC. Entropy80 is residual Hamming risk at target 80% coverage. Entropy-Random subtracts matched random risk. ArtifactGap subtracts residual AUROC with no documented artifact from AUROC with documentation. BrierDelta is calibrated minus raw for the residual network.\n"
    )
    table(
        "CPU costs · milliseconds, 64-record throughput",
        "Model Bytes Prepare Forward With-dropout End-to-end ECG/s",
        [
            [n, *metrics(v["bench"], "bytes preprocess single withMC end throughput")]
            for n, v in study.items()
        ],
    )
    for n, v in study.items():
        s = v["scores"]["f1"]
        table(
            n + " · decision rules",
            "Rule F1 Hamming Exact NORM MI STTC CD HYP",
            [
                [k, *metrics(r, "f1 hamming exact"), *v["thresholds"][k]]
                for k, r in v["scores"].items()
            ],
        )
        table(
            n + " · per label",
            "Label Positives AUROC AP F1 Precision Recall Specificity Raw-Brier Brier ECE",
            [
                [
                    *metrics(
                        r, "label positive auc ap f1 precision recall specificity"
                    ),
                    a["brier"],
                    r["brier"],
                    r["ece"],
                ]
                for r, a in zip(s["classes"], v["raw"]["classes"])
            ],
        )
        table(
            n + " · retained Hamming loss",
            "Policy AURC 100% 95% 90% 80% 70%",
            [
                [k, r["aurc"], *[p["risk"] for p in r["points"]]]
                for k, r in v["review"].items()
            ],
        )
    v = study["Residual"]
    lines.append(
        "For the next table, retention uses the development combined-score cutoff. Sample counts and deferral rates therefore vary. Age, recorded sex, site and device slices require at least 30 ECGs. The four artifact tags overlap.\n"
    )
    table(
        "Residual · subgroup audit",
        "Group ECGs Patients AUROC AP F1 Brier Hamming Entropy Deferral Risk",
        [
            [
                k,
                *metrics(
                    r, "n patients auc ap f1 brier hamming uncertainty deferral risk"
                ),
            ]
            for k, r in v["subgroups"].items()
        ],
    )
    table(
        "Residual · entropy policy at 80%",
        "Label Retained-positive Deferred-positive FN FP Recall",
        [
            [
                c["label"],
                *[
                    v["review"]["Entropy"]["points"][3][k][i]
                    for k in ["positive", "deferredPositive", "fn", "fp", "recall"]
                ],
            ]
            for i, c in enumerate(v["scores"]["f1"]["classes"])
        ],
    )
    Path("docs/evaluation_results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
