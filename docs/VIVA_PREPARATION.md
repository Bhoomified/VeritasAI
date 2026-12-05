# Viva Preparation

Answers are grounded in this repository. Pointers in brackets name the evidence to show if asked.
**Golden rule:** if a result is not in `results/`, say "not measured yet" and explain why.

## 1. The 60-second pitch
"Deepfake detectors that combine several kinds of evidence usually run a separate deep network for
each, which makes them expensive. VeritasAI takes three kinds of evidence (what the face looks like,
how it changes between frames, and its frequency spectrum) from *one* lightweight EfficientNet-B0. We
measured 11× fewer multiply-accumulates and about 3.5× lower CPU latency than our Phase-1
ResNeXt50-LSTM. The output is a calibrated decision that can say *Inconclusive*, rather than a
yes/no verdict. Accuracy on FaceForensics++ and Celeb-DF is not measured yet: dataset access is
pending, and we will not report numbers we have not measured."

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
| Detection accuracy | **not measured yet** (B1/B2) | – |

## 4. Things not to say
* Do not say "our model achieves X % accuracy". There is no such measurement yet.
* Do not say "the gate explains why the video is fake".
* Do not say "the timeline shows the manipulated frames".
* Do not say "this proves the video is real/fake".
* Do not compare our efficiency with S8's accuracy as if both were measured under one protocol.

## 5. Team roles (fill in)
| Member | Owns | Can demo |
|---|---|---|
| `<AUTHOR 1>` | `<data pipeline / datasets>` | manifests, leakage report |
| `<AUTHOR 2>` | `<models / training>` | train_head, ablations |
| `<AUTHOR 3>` | `<web app / security>` | upload, privacy controls |
| `<AUTHOR 4>` | `<evaluation / paper>` | benchmarks, report tables |
