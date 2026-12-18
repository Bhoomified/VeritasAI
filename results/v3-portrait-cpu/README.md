# VeritasAI v3 • CPU portrait experiment

The logistic stack classified **338 of 399** internal test images correctly before applying review. All inputs came from [one collection](https://github.com/bhunakit/HeadshotClassification/tree/d9c8a26912a5a1f866855801ac319f365855b8ee). This experiment addresses FFHQ versus StyleGAN2. It cannot measure AI edits, modern generators or video accuracy.

| Evaluation | Images | Accuracy | ROC-AUC |
| --- | ---: | ---: | ---: |
| Internal test | 399 | 84.71% | 0.9180 |
| Sealed same-source pool | 2,006 | 85.79% | 0.9336 |

We fitted standardized logistic heads to a frozen ImageNet B0 and forensic descriptors using 1,197 training examples. The fusion set held 199 examples and the separate calibration set held 199. The external pool comprises 2,000 data_crossval examples and six linked images moved out of development to prevent near-duplicate leakage. No shared perceptual group crossed partitions. Individual identities are unknown. The held-out material has appeared in earlier research on this project. There is no independent cross-generator validation.

The binary confusion matrix has 180 true negatives, 20 false positives, 41 false negatives and 158 true positives. Positive precision was 88.76%, recall 79.40% and F1 83.82%. A 500-resample group bootstrap gave an approximate accuracy interval of 81.20–88.22%. Temperature scaling reduced ECE from 0.0468 to 0.0400. The calibration set contains 100 reference negatives, so 1% FPR operating points are particularly unstable.

**Review changes the interpretation.** The selected 0.55 confidence cutoff works alongside quality, disagreement and subtype checks. The binary model flags suspected AI involvement for review because it cannot distinguish generation from editing. Only 186 of 399 received an automatic camera decision. Of those, 155 were correct and 31 were wrong. The other 213 require review. This asymmetric policy achieved 83.33% selective accuracy. There is no measured human or combined accuracy.

![Risk curve and binary matrix](risk.png)
![ROC, precision-recall and reliability](evaluation.png)

## Comparisons

The whole-frame head achieved 81.45%, the available-branch mean 83.21%, and the full stack 84.71%. The face-only row uses the 388 test portraits with a detected crop. Post-hoc removal of the noise branch reached 85.21%, higher than the full stack. The full system therefore has no demonstrated advantage over every ablation. No test-dependent change was made to the exported weights. The legacy fine-tuned 84.90% experiment used a different split and 1,934 test portraits.

On the same 256 internal examples, the original images scored 85.94%, JPEG quality 60 scored 75.78%, resizing scored 67.19% and blur scored 51.95%. Repeated encoding, central cropping, changes in colour and sharpness, and simulated screenshot and messaging transformations are recorded in [comparison.csv](comparison.csv). These are simulations. Some exploratory MLP fits reached their iteration limit. [Ablation results](ablations.json) are diagnostic only.

## Reproduce

Use the [training environment](../../docs/COLLEGE_GPU.md), Python 3.12, torch 2.8.0 CPU, OpenCV 4.14 and scikit-learn 1.10. The trained run used three PyTorch CPU threads and one OpenBLAS thread. Training sources are pinned by hash in [the manifest](manifest.json) at commit ae066c0. The experiment took 595.74 seconds. The classifier heads and stack were fitted from labelled data with no additional encoder tuning.

```sh
python scripts/prepare_portrait_v3.py data/headshots data/matched
python scripts/train_v3.py --data data/matched --work runs/pilot --mode balanced --cap 1000 --epochs 0 --batch 16
python scripts/compare_v3.py runs/pilot
```

[Full metrics](metrics.json) · [JPEG and PNG upload parity](parity.json) · [Runtime](status.json)

The two CPU parity checks produced zero observed score difference within a 1e-5 tolerance. Five warm repetitions per input measure the scoring path only. CPU timings on this host cannot predict Mac or GPU latency.

Download the weights from the private delivery. SHA-256 of the training ZIP is `b53de45fb69f9fcf9a4b76a5863764aa4fda999914c94f79cc8647dedb4d9392`. No training images, cached features, user uploads or weights are committed.
