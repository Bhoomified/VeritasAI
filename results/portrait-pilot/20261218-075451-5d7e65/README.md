# VeritasAI portrait classification pilot

Colab GPU run `20261218-075451-5d7e65` · [Presentation PDF](VeritasAI-Colab-results.pdf)

Validation selected the fine-tuned model. It classified 1,642 of 1,934 held-out portraits correctly before applying the review policy.
This experiment covers real FFHQ portraits and StyleGAN2 faces from one collection.
It does not establish performance on other generators, face swaps, videos or general photographs.


![Colab validation and confusion matrices](comparison.png)

## Held-out test results

The first table applies the fitted threshold to every usable test face, before human review.

| EfficientNet-B0 | Accuracy | ROC-AUC | PR-AUC | Precision | Recall | F1 | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen encoder | 80.92% | 0.8853 | 0.8914 | 0.8070 | 0.8225 | 0.8147 | 0.0360 |
| Last two stages tuned | 84.90% | 0.9279 | 0.9333 | 0.8409 | 0.8682 | 0.8543 | 0.0295 |

## Review policy

The second table shows the results after withholding scores inside the uncertainty band.
Risk is the fraction wrong among automatic decisions. The 10% calibration target is empirical.

| Model | Threshold | Band ± | Decided | To review | Error among decided |
|---|---:|---:|---:|---:|---:|
| Frozen encoder | 0.5151 | 0.24 | 1207 | 727 | 10.19% |
| Last two stages tuned | 0.4873 | 0.23 | 1435 | 499 | 8.01% |

## Data and limitations

[Source images and labels](https://github.com/bhunakit/HeadshotClassification/tree/d9c8a26912a5a1f866855801ac319f365855b8ee) · seed 42 · cuda · [rounded measurements](summary.json)

| Partition | Real | Generated |
|---|---:|---:|
| train | 1434 | 1491 |
| val | 239 | 248 |
| calibration | 239 | 248 |
| test | 948 | 986 |

Of 6,000 inputs, 15 perceptual near-duplicates and 152 without a usable face were excluded.
The test partition comes from data_crossval. Identity labels were unavailable, so repeated identities cannot be ruled out.
The real files were PNG and generated files JPEG. We matched JPEG settings before a shared quality-95 pass.
Differences in source processing may still influence results. Use an independent dataset before deployment.

Training used ImageNet features, a linear head and then two unfrozen encoder stages.
Early stopping used validation ROC-AUC. Platt scaling, Youden threshold and the review band used a separate calibration split.
The confusion matrices use all usable test faces. Neither model has been evaluated with actual human reviewers.

[Full-precision Colab metrics and checkpoint hashes](metrics.json) accompany the rounded summary. Both private checkpoints were checked against these hashes.
