# Phase 3 baseline at 481868b

The authenticated video flow already has private storage, quotas, asynchronous stages,
cancellation, deletion and owner checks. A magic header alone can pass validation
without a decodable video. The application has no image classifier, case queue,
verified delivery outbox, run ledger or downloadable report. No Astra or GPT client,
model ID, credentials contract, pricing or tool interface appears in the Python sources.

The registry reads experiment summaries separately from deployment. No active checkpoint,
training data or face strips are present here. No scores can be reproduced from the CSV
alone. The default OpenCV 5 build also lacks the Haar fallback when YuNet is unreachable.
Use OpenCV 4 for offline development. Never substitute Haar for a YuNet-trained model.

Playwright captured the authenticated desktop baseline before edits at 1280×720.
SHA-256 hashes follow for the full-page PNGs.

~~~text
5e8800b898a5bef3a54a03bcec14dcb438753b771b53f6138f0d1af97ae486d7  dashboard.png
fc3cf74c07ddfa8980d0558f292374526fe840ed7c23620d0422972284de488c  history.png
0ab9fb9bd7adb1b86f422c5f1171d628e8e605b042c55b9e1fad34d56cc5c3c9  home.png
feb78fd9ad5eb986a63b9dfb02bada126e341d2ebd33621db0e50ca306a59e78  research.png
d2e875d71d0629788f1d7a75016a86e07e35aa2cd6a9fe3730dccf391ed5d506  upload.png
~~~

## Evidence and selection

Rebuild [the summary](phase3/evaluation.json), [hash manifest](phase3/manifest.json)
and figure with `python scripts/phase3_audit.py`. The script selects 16-frame
runs with reported test results, uses the CV runs for WildDeepfake A/B/C,
and takes the first matching result per dataset and head. Recalibration
runs are excluded to avoid counting the same ranking twice. Error bars show
variation across seeds. Missing cells remain null.

![Existing held-out ROC-AUC by dataset and model](phase3/test_auc.png)

| Frozen video model | WildDeepfake validation best seed | WildDeepfake test mean | Test coverage | FF++ test | FF++ to Celeb-DF |
|---|---:|---:|---:|---:|---:|
| ResNeXt50 LSTM | .8054 | .7167 | 25.81% | .6268 | .6024 |
| B0 frame probability | .8021 | .8064 | 7.57% | .6583 | .5667 |
| B0 GRU | .8285 | .7921 | 20.47% | — | — |
| B0 signed gated fusion | .8272 | .7894 | 21.09% | .6686 | .5663 |

The validation column selects a seed. Test means aggregate three seeds.
Coverage measures the fraction decided at the fitted operating point. A
high ranking score can coexist with abstention on most examples. Earlier
frame averaging at .8055 and 9.55% coverage used a different run. Keep the
existing frame baseline pending prospective validation of a replacement.

The phase 2 manifest and split code groups sources and respects official tests.
FF++ c23 uses paired identities and Celeb-DF uses the 518-video official list.
WildDeepfake has less identity information. Original frames, group manifests,
cached features and checkpoints are absent here, so overlap, cache provenance
and calibration cannot be independently rechecked. Keep source groups together
before augmentation, hash raw inputs, record face failures by class and rebuild
caches on changes to preprocessing, weights or split. Exact hashes cannot detect
all near duplicates. Audit source IDs and perceptual neighbours separately.

BENCH-002 reports 192 ms per B0 fusion video versus 702 ms for the LSTM on
four CPU threads, with 6.16 versus 67.65 GMAC. The 101 ms MobileNetV3-L
variant merits a cost comparison. ShuffleNetV2 mean pooling reaches .7002
on FF++ and .6423 on transfer in the raw CSV. Those runs alone do not
justify selecting on the test set. No GPU latency was measured here.

A plausible reason for the reversal is the change from heterogeneous internet
content to paired, compressed manipulations. Temporal differences can capture
camera motion and FFT features can capture codecs. Test this by holding sources
and augmentations fixed while ablating appearance, motion and frequency.
Compare equal fusion, auxiliary losses and modality dropout across seeds.
Report validation and external ECE, Brier, coverage and selective risk alongside
AUC. Validation reuse for early stopping and Platt fitting can bias risk estimates.
Reserve an independent calibration split or use grouped out-of-fold logits.
The band search returns its largest candidate if the risk target is missed.
Check achieved risk before release.

## Image research and remaining work

The new frozen ImageNet B0 spatial model uses a class-weighted binary logit
loss, validation AUC early stopping, Platt calibration and Youden threshold.
It shares the face crop and normalization code. Compare it on licensed,
source-grouped still images against MobileNetV3 and ShuffleNet before deployment.
Measure JPEG quality, resizing and blur strata. Test partial unfreezing only
after the frozen baseline. Fit on training data only, preserve the official test
set, then measure a second domain without refitting. Benchmark CPU/GPU latency
on the target and compare ONNX FP32 parity before considering INT8. Require
calibration and accuracy checks after quantisation.

No new real-world accuracy is claimed. All six notebook code paths executed
on temporary engineering fixtures with arbitrary labels, including CPU fine-tuning,
curve generation, calibration replay, transfer and ONNX parity. Those artifacts
were discarded. No fixture model is configured. Real training and deployment need
licensed data, reviewed split manifests, suitable compute and validated checkpoints.
