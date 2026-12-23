# Viva Preparation

Answers are grounded in this repository. Pointers in brackets name the evidence to show if asked.
**Golden rule:** if a result is not in `results/`, say "not measured yet" and explain why.

## 1. The 60-second pitch
"Deepfake detectors that combine several kinds of evidence usually run a separate deep network for
each, which makes them expensive. VeritasAI takes three kinds of evidence (what the face looks like,
how it changes between frames, and its frequency spectrum) from *one* lightweight EfficientNet-B0. We
measured 11× fewer multiply-accumulates and about 3.5× lower CPU latency than our Phase-1
ResNeXt50-LSTM. The output is a calibrated decision that can say *Inconclusive*, rather than a
yes/no verdict. On the in-the-wild WildDeepfake benchmark, the efficient encoder beat our Phase-1
model clearly (0.79–0.81 vs 0.72 AUC). But the extra streams did not beat simple frame averaging, so
that is the model we deploy. Cross-dataset tests on FaceForensics++ and Celeb-DF are pending access."

## 2. Likely questions

### Motivation and novelty
**Q: What is new? All components exist already.**
Correct, and the paper says so (LITERATURE_REVIEW §3). The contribution is a *controlled,
compute-accounted* study: all three streams on one shared frozen encoder at 1/11 of the baseline MACs,
an identity-safe protocol with cross-dataset testing, ablations that check the stream weights, and a
deployed calibrated system. It is an engineering-research contribution, not a new layer type.

**Q: Why not just use the closest paper (S8, Fuzzy-DFD)?**
S8 uses three ResNet-50s plus SEA-RAFT optical flow. That is several times our compute even before the
flow network is counted. We test whether most of its benefit survives with shared features. We cannot
compare accuracy directly until we run the same protocol, and S8's numbers come from its abstract.

### Method
**Q: Feature differences are not optical flow. Why call it temporal evidence?**
We never call it optical flow (RD-03). Differences of high-level features change when identity texture,
blending or lighting flickers between frames. That is a cue for temporal *inconsistency*, at the cost
of one subtraction. Whether it adds information is RQ3, tested by the `a` versus `am` ablation.

**Q: Why FFT? Couldn't it just learn JPEG compression?**
Up-sampling in generators leaves spectral traces (Durall, Frank, F3-Net). The shortcut risk is real.
Mitigations: real and fake crops get the *same* JPEG q95 round trip (RD-05), each frame's profile is
z-normalised, and we planned shortcut checks (frequency-only AUC on c23 vs c40, and on Celeb-DF).

**Q: What does the gate weight mean? Is it an explanation?**
No. It is how the fusion layer weighted each stream for this video (RD-07, UI wording). Ablations and
per-stream AUC test whether high weight corresponds to useful evidence. Auxiliary losses and modality
dropout stop one stream from dominating ("modality laziness", S10).

**Q: Why freeze the backbone?**
Frozen features are cached once, so hundreds of head configurations train in minutes on a CPU, and
cross-dataset generalisation is often better without overfitting the backbone. Approach D (fine-tuning)
tests whether unfreezing pays for its cost (RQ6).

### Evaluation
**Q: How do you avoid data leakage?**
FF++ uses the official pair split (360/70/70 pairs). Elsewhere we use union-find over every identity a
video involves plus file hashes, and preparation aborts on any cross-split group
[`ml/datasets.py`, tests `test_ml_phase2`]. Phase 1 had two leakage bugs, test-set seed selection and
target-only grouping (audit F1/F2). Both are fixed and covered by tests.

**Q: Were thresholds tuned on the test set?**
No. Selection, early stopping, Platt calibration, the Youden threshold and the abstention band all use
validation only. Test and Celeb-DF are evaluated once. A test asserts that the selected seed has the best
validation AUC.

**Q: Why AUC and not accuracy?**
AUC does not depend on a threshold or class balance. We still report accuracy, balanced accuracy, F1,
EER, ECE, Brier score and coverage at the *validation* threshold, plus a bootstrap CI.

**Q: Why Platt scaling and not temperature scaling?**
Class-weighted training shifts the logit bias, which temperature scaling cannot correct. On a synthetic
fixture (engineering evidence only), ECE fell from 0.20 with temperature scaling to 0.077 with Platt
(RD-08). The choice will be re-checked on FF++ validation.

### Efficiency
**Q: 11× fewer MACs but only ~3.5× faster. Why?**
Depthwise convolutions do few MACs per byte moved, so they are memory-bound on CPU. EfficientNet-B4 has
2.8× fewer MACs than ResNeXt50 yet is slower [BENCH-001]. This is why we report measured latency next to
GMACs (RD-02, ShuffleNetV2's guideline).

**Q: How reliable are your latency numbers?**
We repeated each suite three times (BENCH-005). Run means vary by up to 31 % on the shared VM, but the
rankings never changed, and the baseline/tri-stream ratio was 3.36–3.51 in every run.

**Q: Is the frequency stream free?**
No. We first estimated 0.3 ms per frame, then measured ~2.4 ms per frame. After optimising the FFT it
costs 19.5 ms per video, about 10 % of the network (BENCH-006). We corrected the decision record instead
of keeping the estimate.

**Q: Why not INT8?**
We measured it: dynamic INT8 was 7× slower on this CPU (BENCH-003), so it is a negative result. ONNX
Runtime fp32 was 2.2× faster than PyTorch with identical outputs.

### System and ethics
**Q: What happens if someone uploads a video with no face?**
If fewer than 50 % of the sampled frames contain a usable face, the result is *Insufficient Facial
Evidence* and no score is shown.

**Q: Why does the demo say "Model Unavailable"?**
No checkpoint trained on real labelled data exists yet. The app refuses checkpoints without stored
metrics and checkpoints trained on synthetic fixtures (ADR-005). Showing a result from an untrained
model would be fabrication.

**Q: Security?**
Magic-byte checks, size, rate and concurrency limits, random private storage names with no public media
route, owner-only access (404 for others), CSRF, POST-only state changes, a login throttle, strict CSP
and secure defaults. All are covered by 22 web tests (docs/SECURITY.md).

**Q: Could this be misused or cause harm?**
A false "authentic" verdict could lend credibility to a fake. Hence the calibrated probability, the
Inconclusive band, the limitations on every result page, and the wording "statistical evidence, not
proof". Synthetic data is only created with written consent and never imitates real third parties
(docs/SYNTHETIC_DATASET.md).


### WildDeepfake results
**Q: Your proposed model lost to a simple baseline. Isn't the project a failure?**
It is a negative result for one part of the hypothesis on one dataset, and we report it as such. The
efficiency part held: the B0 encoder beat the Phase-1 model by 7–9 AUC points at 11× fewer MACs. The
ablations show why fusion did not help: frequency evidence is near chance on heavily re-compressed
internet video, and with only 507 training videos the temporal heads overfit. The cross-dataset test
on FF++/Celeb-DF, which is where multi-stream evidence is expected to matter most, is still pending.

**Q: You changed the selection protocol after seeing test results. Isn't that test-set tuning?**
We changed it once, wrote the new protocol down before running it, and report both runs. The new
protocol uses only the training split for every choice, and the deployed seed was fixed in advance.
The ranking did not change (frame averaging stayed best), so the revision did not favour our model.
No further revision will be run on that test set.

**Q: Why does the app say Inconclusive so often?**
The band is fitted so that at most about 10 % of decided videos are wrong on validation. At about 0.8
AUC, that means abstaining on most videos. We prefer an honest "Inconclusive" to a confident wrong answer.

**Q: Why WildDeepfake as well as FF++?**
FF++ and Celeb-DF access arrived late, so WildDeepfake (open, Apache-2.0, real internet content) was used
first. Both are now reported. DFDC needs Kaggle competition membership, which the finished competition no
longer grants.

### FF++ and Celeb-DF results
**Q: Your FF++ AUCs (0.63–0.70) are far below published 0.95+. Why?**
Every model here uses frozen ImageNet features on CPU; published FF++ detectors are fine-tuned end to end
on GPU. Our numbers compare heads and backbones under one fixed protocol, not with the literature.
Fine-tuning (Approach D) is ready as a Kaggle notebook.

**Q: Does the tri-stream model generalise better?**
It depends on the training data. Trained on WildDeepfake, it transferred best to Celeb-DF (0.741 vs 0.654
for frame averaging; paired bootstrap +0.086 [0.042, 0.131]; one seed). Trained on FF++ with frozen
features, all B0 and ResNeXt50 models were near chance on Celeb-DF (0.51–0.60). So the hypothesis is
supported for one train/test pair, not in general.

**Q: Why not deploy the tri-stream model, since it transferred best?**
Deployment was fixed on WildDeepfake validation evidence before Celeb-DF was seen. Switching now would
make Celeb-DF a selection set and its numbers would no longer be an honest out-of-domain test.

**Q: Which manipulation is hardest?**
NeuralTextures (0.55–0.64 AUC); Deepfakes is easiest (0.71–0.83). Motion features help most on FaceSwap.

**Q: Why did the cheapest backbones do best on FF++?**
ShuffleNetV2 + mean reached 0.700 test AUC at 2.30 GMACs, and MobileNetV3-S + attention transferred best
(0.717). A plausible explanation is that shallower ImageNet features keep more low-level artefacts; we have
not tested that.

**Q: Did INT8 or optical flow help?**
No. Static INT8 lost accuracy (test 0.659 vs 0.808) and was only faster with all ops quantised, which was
the most damaging variant. Dense optical flow costs 4–1 000 ms per video against 0.01 ms for feature
differences, which is why the motion stream uses feature differences.

## 3. Numbers to know by heart (all measured)
| Quantity | Value | Source |
|---|---|---|
| Proposed detector | 4.61 M params, 6.16 GMACs / 16-frame video | BENCH-002 |
| Phase-1 baseline | 29.28 M, 67.65 GMACs | BENCH-002 |
| MAC reduction | 11.0× | BENCH-001/002 |
| CPU latency, mean of 3 runs | 212.5 vs 733.9 ms (3.45×) | BENCH-005 |
| Frequency stream | 19.5 ms per video | BENCH-006 |
| ONNX fp32 vs eager | 60.4 vs 132.1 ms (2.2×) | BENCH-003 |
| Tests | see `python manage.py test tests` output | CI |
| WildDeepfake test AUC: deployed A / tri-stream C / GRU B / Phase-1 | 0.806 / 0.789 / 0.792 / 0.717 | EXP-W2, W4 |
| Frequency stream alone | 0.572 (near chance) | EXP-W3 |
| Deployed model decides | 7.6 % of test videos (rest Inconclusive) | EXP-W4 |
| FF++ c23 test AUC: Phase-1 / frame mean / tri-stream / ShuffleNetV2 mean | 0.627 / 0.658 / 0.669 / 0.700 | EXP-B0, A1, C1, B1 |
| FF++ → Celeb-DF (B0 / ResNeXt50 models) | 0.51–0.60 | EXP-X1 |
| WildDeepfake → Celeb-DF: frame mean / GRU / tri-stream | 0.654 / 0.723 / 0.741 | EXP-X2 |

## 4. Things not to say
* Do not quote WildDeepfake numbers as FF++ or Celeb-DF results, and do not compare our frozen-feature FF++ numbers with published fine-tuned FF++ accuracies.
* Do not say the tri-stream model generalises better in general: it did when trained on WildDeepfake, not when trained on FF++.
* Do not say the tri-stream model is our best model. On WildDeepfake it is not; frame averaging is.
* Do not say "the gate explains why the video is fake".
* Do not say "the timeline shows the manipulated frames".
* Do not say "this proves the video is real/fake".
* Do not compare our efficiency with S8's accuracy as if both were measured under one protocol.

## 5. Team roles (fill in)
| Member | Owns | Can demo |
|---|---|---|
| Bhoomi Bankapur | `<data pipeline / datasets>` | manifests, leakage report |
| Sneha Shettar | `<models / training>` | train_head, ablations |
| Soumya Patil | `<web app / security>` | upload, privacy controls |
| Subham Mishra | `<evaluation / paper>` | benchmarks, report tables |

## Image evidence review

**Why separate fusion and calibration?** The stack needs predictions on unseen component examples. A second set chooses temperature and abstention without using the final test.

**Does a missing signature imply synthesis?** No. Screenshots and ordinary exports strip metadata.

**Can you prove where an image was edited?** No. CAM and residual tiles are diagnostic. Localisation requires separate mask annotations and validation.

**Why can an image with no face be processed?** The whole frame and statistical components need no crop. Missing face evidence is represented separately.

## Current CPU pilot

Why can a convincing portrait be missed? A classifier may respond to compression or the generator family rather than true provenance. On a matched subset, blurring lowered the current pilot's accuracy to 51.95%. Why keep a review queue? The binary training data contain no verified edit class. A high synthetic score alone cannot establish the type of edit. Report the 84.71% binary accuracy separately from the 46.62% automatic coverage. See results/v3-portrait-cpu for denominators and errors.
