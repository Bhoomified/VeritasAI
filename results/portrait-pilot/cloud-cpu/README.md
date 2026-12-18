# VeritasAI portrait classification pilot

Validation selected **Last two stages tuned** before test evaluation.
This experiment covers real FFHQ portraits and StyleGAN2 faces from one collection.
It does not establish performance on other generators, face swaps, videos or general photographs.

![Validation curves and held-out test confusion matrices](comparison.png)

## Held-out test results

The first table applies the fitted threshold to every usable test face, before human review.

| EfficientNet-B0 | Accuracy | ROC-AUC | PR-AUC | Precision | Recall | F1 | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen encoder | 79.68% | 0.8897 | 0.8964 | 0.7631 | 0.8722 | 0.8140 | 0.0440 |
| Last two stages tuned | 85.94% | 0.9338 | 0.9399 | 0.8822 | 0.8357 | 0.8583 | 0.0320 |

## Review policy

The second table shows the results after withholding scores inside the uncertainty band.
Risk is the fraction wrong among automatic decisions. The 10% calibration target is empirical.

| Model | Threshold | Band ± | Decided | To review | Error among decided |
|---|---:|---:|---:|---:|---:|
| Frozen encoder | 0.4251 | 0.29 | 1086 | 848 | 9.30% |
| Last two stages tuned | 0.5686 | 0.19 | 1554 | 380 | 8.43% |

## Data and limitations

[Source images and labels](https://github.com/bhunakit/HeadshotClassification/tree/d9c8a26912a5a1f866855801ac319f365855b8ee) · seed 42 · cpu · [raw measurements](metrics.json)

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

## Reproduce or present

- [One-page presentation PDF](VeritasAI-results.pdf)
- [Run the training in Google Colab](https://colab.research.google.com/github/Bhoomified/VeritasAI/blob/7bf62f7e7cc54e8f7eec0a7ec4378811bf83595f/notebooks/11_portrait_finetune_colab.ipynb)
- [Training code](../../../ml/portrait_pilot.py)

The CPU run cached the frozen feature maps locally and resumed from that cache for training. The notebook runs both steps in sequence. The baseline trained for six epochs and fine-tuning for five. The fine-tuned model classified 1,662 of 1,934 test portraits correctly at the binary threshold. It incorrectly flagged 110 real faces and missed 162 generated faces. With abstention, 1,423 of 1,554 automatic decisions were correct. The remaining 380 portraits would require review.

For the app demo, use the feature code on this branch and point `IMAGE_CHECKPOINT_PATH` to the private `fine_tuned.pt` produced by the notebook. Use the same OpenCV Haar detector. The research pipeline matched JPEG compression between classes, while the web app processes uploads in their original format. The measurements above apply to the research pipeline. Validate the deployment separately.
