# Comparing models

| Candidate | Fit and decision contribution | Failure mode |
|---|---|---|
| Legacy portrait | EfficientNet-B0 largest-face binary checkpoint with review margin | No usable crop or unseen generator |
| Whole frame | ImageNet B0 and logistic head on RGB embeddings | Background and camera shortcuts |
| Face | Same backbone, average crop embedding and independent classifier | Missed or diluted face evidence |
| FFT, residual, patches | Standardised logistic regressions on each descriptor family | Texture, scale or recompression confounds |
| Mean | Temperature-scaled probabilities averaged for comparison, uniform vote when missing | No interactions and missing values can flatten scores |
| Stack | Multiclass linear logit model fitted on disjoint fusion examples with availability indicators | Overfitting on small fusion sets |

Use comparison.csv for macro F1, balanced test inspection via metrics.json, and calibration error. No new method has demonstrated superiority. The historical 84.90% tuned portrait accuracy is not a V3 score. Compare against the legacy run only on matching held-out inputs.
