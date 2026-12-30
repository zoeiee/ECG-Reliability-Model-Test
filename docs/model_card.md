# ECG Lab v1 model card

## Scope
This local benchmark estimates membership in NORM, MI, STTC, CD and HYP on PTB-XL 1.0.3. The reference consists of dataset statements. Intended users are students and researchers investigating confidence, artifacts and error deferral. Clinical use, triage, treatment, screenshots, PDF inputs, uploads, other sensors, missing leads and unverified units are out of scope. No external validation or prospective deployment study was conducted.

## Inputs and learning
Each neural batch has dimensions batch × 12 × 1,000. Train-only lead means and SDs preserve relative amplitudes. Each filter slides over time, mixing input leads into one feature map. Wider kernels and successive layers increase how many original samples influence a position, its receptive field. A stride of two halves the sampling density of the map. Max pooling keeps the strongest local response. Global averaging summarizes each learned channel over time and gives up precise timing. A residual block adds a projected and downsampled input to a learned transformation before ReLU, providing a shorter gradient path.

| Model | Configuration | Parameters | Best epoch / total | Tuning macro AUROC | Seconds |
|---|---|---:|---:|---:|---:|
| CNN | 15-sample stem, three 7-sample convolutions with pooling, dropout 0.25 | 150,405 | 14 / 16 | 0.9317 | 53.08 |
| Residual | Same stem, three 9/5 blocks with 1-point shortcuts, final 5-sample convolution, dropout 0.30 | 443,653 | 10 / 15 | 0.9237 | 79.09 |
| Pilot | Smaller weighted CNN, per-record scaling, dropout 0.15 | 37,229 | 4 / 4 | 0.8964 | 12.01 |

The full networks progress through 32, 64, 96 and 128 channels. Batch normalization and ReLU follow the main convolutions except the final convolution inside each residual block, where activation follows addition. Five logits use independent binary cross-entropy with logits. Sigmoid converts each into a probability. Use AdamW, cosine annealing, patience five and seed 42. Learning rates 0.003 and 0.002 for CNN and Residual, batch 128. The pilot simultaneously changes depth to two stages, width to 24, learning rate to 0.001, batch to 64 and positive weights to negative/positive frequency. It tests feasibility only. Its short run cannot isolate any individual effect. No augmentation was used.

Traditional comparators use training prevalence, one-vs-rest L2 logistic regression (C = 0.1) and one hundred trees per class with minimum leaf size four. The standardized feature pipeline uses training medians for missing values. See [feature definitions](feature_dictionary.md).

## Interpretation
The default workbench model is the prespecified residual comparison. The plain CNN ranked better in this run. [Measured performance](evaluation_results.md) includes all comparators. The workspace uses original mV values and a separate optional display filter. Classification is always from original inputs. Model saliency uses mean absolute gradients of the selected logit with respect to standardized input. Half-second occlusion reports original minus masked logit. A positive difference indicates that replacing this window with training means lowered the model score. Gradients can saturate, masking can create unrealistic boundaries and correlated leads can share evidence. Neither method locates clinically verified abnormalities.

Repeated patients, differing validation quality, old hardware, limited duration, selection by annotations, small subgroups and imperfect quality proxies restrict transfer. False negatives and confident errors persist. Do not interpret a low review score as a guarantee.
