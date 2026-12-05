# VeritasAI: A Compute-Accounted, Calibrated Tri-Stream Detector for Deepfake Videos on One Shared Lightweight Encoder

`<AUTHOR 1>`, `<AUTHOR 2>`, `<AUTHOR 3>`, `<AUTHOR 4>` · Guide: `<GUIDE NAME>`
`<DEPARTMENT>`, `<INSTITUTION>`, `<CITY, COUNTRY>` · `<CONTACT E-MAIL>`

> **Draft status (2026-12-05).** Sections on method, protocol and computational cost are complete
> and every number in them is measured. **Detection accuracy has not been measured yet**, because
> FaceForensics++ and Celeb-DF v2 access requests are pending. Tables III–V are therefore empty
> templates that `python -m ml.report` fills from `results/results.csv`. No accuracy figure in this
> draft may be quoted. Raw data: `results/benchmarks/`. Registry: `docs/EXPERIMENT_REGISTRY.md`.

## Abstract
Multi-evidence deepfake video detectors combine appearance, motion and structural cues, but often
pay for each cue with a separate deep encoder and an optical-flow network. We present VeritasAI, a
detector that derives three evidence streams from **one** shared ImageNet-pretrained EfficientNet-B0:
per-frame appearance features, temporal differences of those same features, and an azimuthally
averaged FFT log-spectrum of each tracked face crop. A gated fusion head, trained with modality
dropout and auxiliary per-stream losses, produces a single score. A validation-fitted Platt calibrator,
decision threshold and abstention band turn that score into one of seven reported result states. On a
4-thread CPU, the full detector has 4.61 M parameters and needs 6.16 GMACs per 16-frame video,
against 29.28 M and 67.65 GMACs for a ResNeXt50-BiLSTM baseline (11.0× fewer multiply-accumulates).
Its mean network latency is 212 ms against 734 ms (3.45×, mean over three repeated runs). The
frequency stream adds 19.5 ms per video. We fix an identity-safe protocol in advance: training on
FaceForensics++ (c23, official splits), selection, calibration and thresholds on validation only,
and cross-dataset testing on the 518 official Celeb-DF v2 test videos. Detection results are
pending dataset access. The system is deployed as a privacy-preserving web application that
refuses to report a result without a validated checkpoint.

**Index Terms**: deepfake detection, video forensics, efficient neural networks, multi-stream fusion, calibration, selective classification.

## I. Introduction
Face-manipulation methods such as face swapping and facial reenactment have become accessible
enough that detection now needs to run cheaply and be trustworthy, not only accurate [FFPP], [CDF].
Video-level detectors that combine several kinds of evidence report strong in-dataset accuracy. The
closest work in our survey, Fuzzy-DFD [S8], fuses RGB, optical-flow and edge evidence and reports
99 % accuracy on FaceForensics++ and 93 % on Celeb-DF v2 (abstract-level claims). It uses three
separate ResNet-50 encoders plus a SEA-RAFT optical-flow network. Our survey of eleven recent papers
[S1]–[S11] shows four recurring gaps: (G1) compute is rarely reported for multi-evidence video
detectors, (G2) identity-safe and cross-dataset protocols are uncommon, (G3) the contribution of
individual streams is seldom validated, and (G4) none of the surveyed abstracts address calibration
or abstention.

VeritasAI tests the following **hypothesis**: a tri-stream detector whose streams all come from one
shared lightweight frozen encoder can be competitive with heavier spatio-temporal detectors, and
generalise better across datasets, at a fraction of their compute. This draft contributes:

1. A tri-stream design in which motion and frequency evidence cost one feature subtraction and one FFT
   per frame, with four fusion variants (concat, equal, learned, gated) sharing one code path for
   controlled ablation.
2. A compute account (parameters, GMACs, CPU latency with dispersion over repeated runs,
   preprocessing stages, ONNX Runtime and INT8 deployment) against the ResNeXt50-BiLSTM baseline from
   the project's first phase.
3. A pre-registered, leakage-safe evaluation protocol: validation-only selection, calibration,
   threshold and abstention; three seeds; cross-dataset testing.
4. A deployed application whose output is a calibrated, abstaining decision with explicit
   limitations, rather than a binary verdict.

We do not claim state-of-the-art accuracy. Whether the hypothesis holds will be decided by the
experiments in Section V.

## II. Related Work
**Benchmarks.** FaceForensics++ [FFPP] provides 1,000 YouTube sources manipulated by Deepfakes,
Face2Face, FaceSwap and NeuralTextures at three compression levels, with official pair splits.
Celeb-DF v2 [CDF] offers higher-quality swaps and an official 518-video test list. DFDC [DFDC]
provides a large, diverse corpus.

**Spatio-temporal detectors.** CNN-RNN pipelines [GUERA] encode frames with a CNN and aggregate them
with an LSTM, as our Phase-1 ResNeXt50-LSTM baseline did [RESNEXT]. Attention-based [MAT] and
lip-motion [LIPS] detectors improve generalisation at higher cost. In the survey, S8 and S11 combine
several evidence types with fuzzy and attention fusion respectively.

**Frequency evidence.** Up-sampling leaves spectral artefacts [DURALL], and frequency-domain features
help detect GAN imagery [FRANK] and face forgeries [F3NET]. We use the cheapest form, a radial
log-spectrum profile.

**Efficient backbones.** EfficientNet [EFFNET], MobileNetV3 [MBV3] and ShuffleNetV2 [SHUFFLE] trade
accuracy for compute. ShuffleNetV2 notes that FLOPs are only an indirect proxy for latency, which our
measurements confirm. S2 and S5 use EfficientNet and ShuffleNet features for face-image forgery.

**Balanced multi-stream learning.** Multi-branch models can suffer modality laziness [S10] or
imbalance [OGM]. Auxiliary losses [MTL] and modality dropout counteract them.

**Reliability.** Modern networks are often miscalibrated [GUO]. Platt scaling [PLATT] and selective
classification [GEIF] provide calibrated probabilities and principled abstention.

## III. Method
### A. Face track
Sixteen frames are sampled uniformly over the video. Faces are detected with YuNet [YUNET] (SHA-256
pinned model; OpenCV Haar fallback, recorded per video) on frames down-scaled to 480 px width. The most
prominent face is associated across frames by IoU, re-acquired after three misses, smoothed with an
exponential moving average (α = 0.6), expanded by a margin of 1.3 and resized to 224 × 224. Frames
without a usable face (score < 0.6, or shorter side < 40 px) are marked in a binary mask m_t, and
masked frames are excluded by every temporal encoder. Crops pass through the same JPEG (q = 95) round
trip at training and inference time, so real and fake videos share identical compression processing.

### B. Shared encoder and the three streams
A frozen ImageNet-pretrained EfficientNet-B0 maps each crop x_t to f_t ∈ ℝ^1280. Features are
computed once and cached.

* **Appearance:** the sequence (f_1, …, f_T).
* **Temporal differences:** d_t = f_t − f_{t−1}, with d_1 = 0 and d_t = 0 when m_t or m_{t−1} is 0.
  This is a cue for temporal incoherence. It is not optical flow and we do not claim equivalence.
* **Frequency:** for each crop, the grey-level image is mean-centred, its 2-D FFT magnitude is
  log-compressed (log(1 + |F|)), averaged in 64 radial bins and z-normalised per frame, which removes
  global brightness and contrast. Four optional band descriptors (high-frequency energy share,
  log mid/low and high/mid energy ratios, spectral slope) can be appended.

### C. Fusion head
Appearance and difference sequences are encoded by masked bidirectional GRUs (64 units per direction, 128 output). The
frequency sequence uses a masked temporal convolutional encoder (64 channels). Each encoding is
projected to z_s ∈ ℝ^128, s ∈ {a, m, f}. The fused representation is h = Σ_s w_s z_s, where:

* *gated* (default): w = softmax(g([z_a; z_m; z_f])) with a two-layer MLP g, per video;
* *learned*: w = softmax(θ), with θ ∈ ℝ^3 shared by all videos;
* *equal*: w_s = 1/3;
* *concat*: h = [z_a; z_m; z_f] (no explicit weights).

A dropout + linear classifier maps h to a logit. During training, *modality dropout* hides one
randomly chosen stream for 20 % of samples (its gate logit is set to −10^4), and *auxiliary* linear
heads on each z_s are trained with weight 0.3:

L = BCE(ŷ, y) + 0.3 · Σ_s BCE(ŷ_s, y).

Gate weights w are reported per video as the model's *weighting* of the streams. They are not causal
explanations, and their meaning is checked by stream ablations and per-stream AUC.

### D. Calibration and decision
On the validation split only, we fit Platt scaling p = σ(a·z + b) (L2-regularised), choose the
threshold t by Youden's J, and choose the smallest band b such that validation selective risk
(error among non-abstained videos with |p − t| ≥ b) is at most 10 %. At inference:
face ratio < 0.5 → *Insufficient Facial Evidence*; |p − t| < b → *Inconclusive*; otherwise
*Likely Manipulated* if p ≥ t, else *Likely Authentic*. Three further states (*Unsupported Video*,
*Model Unavailable*, *Analysis Failed*) never carry a score. A confidence value is displayed only for
calibrated checkpoints.

## IV. Experimental Protocol
**Data.** Training and validation use FaceForensics++ c23 with the official pair split (360/70/70
source pairs, i.e. 720/140/140 original videos). Fakes are capped at a 1:1 ratio with reals per split (method-stratified) for training
and validation, and the test distribution is reported as is. Celeb-DF v2 is used only for its 518
official test videos. The DFDC sample is an optional development set. All other splits group videos
by every identity they involve (union-find over source and target identities and file hashes), and
leakage checks abort preparation if any group crosses splits.

**Approaches.** (A) frame-level classifier on frozen features with mean-probability, mean-logit and
max aggregation; (B) frozen backbone + temporal head {mean, max, LSTM, GRU, TCN, attention} over six
backbones; (C) the tri-stream head with fusion and stream ablations; (D) selective fine-tuning of the
last 2–3 backbone stages.

**Training.** AdamW (lr 2·10⁻³, weight decay 10⁻²), one-cycle schedule, batch 64, up to 40 epochs,
early stopping on validation AUC (patience 8), gradient clipping 1.0, class-weighted BCE,
feature-space augmentation (15 % frame dropout with hold-last-frame, 5 % Gaussian feature noise).
Seeds 42, 43 and 44. The deployed seed is the one with the best validation AUC.

**Metrics.** ROC-AUC with a 95 % video-level bootstrap CI, PR-AUC, EER, accuracy, balanced accuracy,
precision, recall, specificity and F1 at the validation threshold, ECE (15 bins), Brier score, and
coverage with selective risk at the validation band. Results are reported as mean ± std over seeds.

**Model selection rule.** Among configurations whose validation AUC is within 0.01 of the best, we
deploy the one with the lowest CPU latency. Test and cross-dataset sets are evaluated once, after
every choice is frozen. Cross-dataset AUC is never used for selection.

**Compute.** Parameters, GMACs (PyTorch FlopCounter FLOPs / 2) and CPU latency for one 16 × 3 × 224 × 224
video on an Intel Xeon @ 2.30 GHz with 4 threads (PyTorch 2.15, ONNX Runtime 1.29): 3 warm-up
runs, then 20–40 timed runs. We report mean, standard deviation, p50 and p95, and repeat each suite
three times to quantify between-run variance.

## V. Results
### A. Computational cost (measured)

**Table I. Backbone cost per 16-frame video** (BENCH-001; latency also shown as the mean and range over three repeats, BENCH-005).

| Backbone | Params (M) | GMACs | Latency, run 1 (ms, mean ± std) | Mean of 3 repeats (range) |
|---|---|---|---|---|
| MobileNetV3-Small | 0.93 | 0.88 | 36.7 ± 1.8 | 35.1 (30.2–38.1) |
| ShuffleNetV2 ×1.0 | 1.25 | 2.30 | 45.9 ± 8.5 | 49.8 (44.7–56.7) |
| MobileNetV3-Large | 2.97 | 3.43 | 103.7 ± 8.7 | 108.1 (100.4–120.2) |
| **EfficientNet-B0** | **4.01** | **6.15** | 179.4 ± 8.1 | 202.6 (172.6–222.7) |
| EfficientNet-B4 | 17.55 | 24.03 | 543.0 ± 24.5 | 559.7 (530.0–584.1) |
| ResNeXt50-32×4d | 22.98 | 67.65 | 511.3 ± 54.4 | 563.0 (466.5–643.1) |

**Table II. Complete detectors** (BENCH-002 / BENCH-005).

| Detector | Params (M) | GMACs | Head-only (ms) | Mean of 3 repeats (range), ms |
|---|---|---|---|---|
| ResNeXt50 + 2-layer BiLSTM (Phase-1 baseline) | 29.28 | 67.65 | 2.62 | 733.9 (725.7–741.7) |
| EfficientNet-B0 + BiGRU (B) | 4.25 | 6.16 | 0.50 | 217.7 (209.0–233.9) |
| **EfficientNet-B0 tri-stream, gated (C)** | **4.61** | **6.16** | 1.44 | **212.5 (209.1–216.2)** |
| MobileNetV3-L tri-stream, gated (C, light) | 3.49 | 3.43 | 1.41 | 109.1 (100.5–114.6) |

The tri-stream head adds 0.60 M parameters and under 0.01 GMACs to the shared backbone. Compared with
the Phase-1 architecture, the proposed detector has 6.4× fewer parameters and 11.0× fewer MACs, and
is 3.45× faster on average (per-run ratios 3.36, 3.51, 3.49). The latency gain is much smaller than
the MAC reduction: EfficientNet's depthwise convolutions are memory-bound on CPU, and EfficientNet-B4
is slower than ResNeXt50 despite 2.8× fewer MACs. This supports reporting measured latency rather
than FLOPs alone [SHUFFLE]. Between-run variation reached 31 % for individual backbones on this
shared virtual machine, so differences smaller than about 30 % between single runs are not interpreted.

**Preprocessing (BENCH-006).** Per 16-frame video: JPEG round trip 16.6 ± 0.3 ms; frequency profile
19.5 ± 1.8 ms (23.4 ± 0.7 ms with band descriptors); decoding plus YuNet detection on a 640 × 360
synthetic video without faces, 193.4 ± 23.3 ms. The frequency stream is therefore about 10 % of the
network's latency. An initial implementation cost about twice as much before we moved it to a
single-precision multi-threaded FFT. Decoding and detection cost as much as the network itself, so
end-to-end latency will be reported separately once real face videos are available.

**Deployment runtimes (BENCH-003).** ONNX Runtime fp32 ran the tri-stream model in 60.4 ± 7.1 ms
against 132.1 ± 16.7 ms for PyTorch eager in the same session, with a maximum logit difference of
3.7·10⁻⁹. Dynamic INT8 quantisation shrank the model from 18.4 MB to 5.4 MB but was 7× slower
(950 ms) on this CPU, a negative result. It is not deployed.

### B. Detection performance (PENDING – dataset access)
**Table III. In-domain (FF++ c23 test) and cross-dataset (Celeb-DF v2, 518 videos) results, mean ± std over three seeds.**

| Approach | Backbone / head | Val AUC | Test AUC [95 % CI] | Test EER | ECE | Coverage @ band | Celeb-DF AUC |
|---|---|---|---|---|---|---|---|
| A | B0 / frame mean | — | — | — | — | — | — |
| B | ResNeXt50 / LSTM (baseline) | — | — | — | — | — | — |
| B | B0 / best temporal head | — | — | — | — | — | — |
| C | B0 / tri-stream gated | — | — | — | — | — | — |
| C | MBV3-L / tri-stream gated | — | — | — | — | — | — |
| D | B0 fine-tuned / attention | — | — | — | — | — | — |

**Table IV. Stream and fusion ablations (tri-stream, B0).** Rows: a, m, f, am, af, mf, amf; concat,
equal, learned, gated; without modality dropout; without auxiliary losses. Columns as in Table III. *Pending.*

**Table V. Calibration and abstention.** ECE and Brier score before and after Platt scaling, and the
risk–coverage curve on the test set at the validation band. *Pending.*

## VI. Discussion
*To be written after Tables III–V exist.* The questions that the results must answer are fixed in
advance: (RQ1) the accuracy cost of the 11× MAC reduction; (RQ2) temporal versus frame-level
aggregation; (RQ3) whether difference and frequency streams add information beyond appearance (Table IV);
(RQ4) whether FF++ → Celeb-DF generalisation improves; (RQ5) whether calibration and abstention reduce
ECE and selective risk; (RQ6) whether fine-tuning is worth its cost. Possible negative outcomes, such
as frequency evidence acting as a compression shortcut or the gate collapsing onto appearance, will be
reported. Shortcut checks include frequency-only AUC on c23 versus c40, and gate entropy on validation.

## VII. Limitations and Ethics
The detector is video-level: it does not localise manipulated pixels or frames, and temporal attention
weights are not localisation. Only the most prominent tracked face is analysed. Latency was measured on
one shared virtual CPU. Absolute numbers will differ on other hardware, although the rankings were
stable across repeats. Results on FF++ and Celeb-DF may not transfer to newer generators. Datasets are
used under their research licences and are not redistributed. A consented synthetic test set is
planned under a written protocol that forbids impersonating non-consenting people. The deployed
application keeps uploads private, never sends them to third parties, presents results as statistical
evidence rather than proof, and refuses to output a decision without a validated, calibrated checkpoint.

## VIII. Conclusion
We described VeritasAI, a tri-stream deepfake video detector that takes appearance, temporal-difference
and frequency evidence from a single shared EfficientNet-B0. We measured 11.0× fewer MACs and 3.45× lower
CPU latency than a ResNeXt50-BiLSTM baseline, with the frequency stream costing about 10 % of network
latency. The evaluation protocol, ablations and decision policy are fixed in advance and implemented
end to end. Whether the efficiency comes at an acceptable accuracy cost, and whether the design
generalises better, remains to be shown on FaceForensics++ and Celeb-DF v2.

## Acknowledgment
`<ACKNOWLEDGEMENTS – guide, department, compute providers>`

## References
Only references whose metadata was verified via Crossref or the arXiv API (`results/literature/`) are
cited, except [PLATT] (book chapter without DOI).

- [S1] K. Ravikanth and Hyma J, "A systematic review on methods for detection of deep fake audio, video and image contents using machine learning," in *Proc. RASEFT*, 2024, pp. 29–34, doi: 10.1109/RASEFT61414.2024.00015.
- [S2] R. Singh, D. K. Sharma, and P. K. Jain, "Efficient net-based deep learning: A deep-fake image detection," in *Proc. CCIS*, 2024, pp. 1–3, doi: 10.1109/CCIS63231.2024.10931956.
- [S3] E. F. Ayetiran and Ö. Özgöbek, "A review of deep learning techniques for multimodal fake news and harmful languages detection," *IEEE Access*, vol. 12, pp. 76133–76153, 2024, doi: 10.1109/ACCESS.2024.3406258.
- [S4] D. Li, X. Nie, R. Gong, X. Lin, and H. Yu, "Multi-branch GAN-based abnormal events detection via context learning in surveillance videos," *IEEE Trans. Circuits Syst. Video Technol.*, vol. 34, pp. 3439–3450, 2024, doi: 10.1109/TCSVT.2023.3325451.
- [S5] F. Alrowais *et al.*, "Boosting deep feature fusion-based detection model for fake faces generated by GANs for consumer space environment," *IEEE Access*, vol. 12, pp. 147680–147693, 2024, doi: 10.1109/ACCESS.2024.3470128.
- [S6] A. Mahar, P. Verma, and A. Singh, "Development of fake network for detection of deep fake images and videos with advanced computational intelligence," in *Proc. CE2CT*, 2025, pp. 626–631, doi: 10.1109/CE2CT64011.2025.10939586.
- [S7] V. C. Handaragall and J. S. Metan, "Comprehensive analysis of deep fake detection techniques for images and videos using deep learning," in *Proc. ICICKE*, 2025, pp. 1–5, doi: 10.1109/ICICKE65317.2025.11136286.
- [S8] B. Subburaj and R. Ragavendra, "Deepfake detection using spatio-temporal-structural anomaly learning and fuzzy system-based decision fusion," *IEEE Access*, vol. 13, pp. 82747–82758, 2025, doi: 10.1109/ACCESS.2025.3567523.
- [S9] F. G. Hussain *et al.*, "Fake news detection landscape: Datasets, data modalities, AI approaches, their challenges, and future perspectives," *IEEE Access*, vol. 13, pp. 54757–54778, 2025, doi: 10.1109/ACCESS.2025.3553909.
- [S10] M. Xing, L. He, M. Deng, and R. Lu, "AMONet: Alternating modality optimization network for multimodal rumor detection," *IEEE Trans. Autom. Sci. Eng.*, vol. 23, pp. 11387–11400, 2026, doi: 10.1109/TASE.2026.3700288.
- [S11] Ariyabalan S. A. and S. Sudha, "Multi-modal deep learning framework for fake news, image manipulation and deepfake video detection," in *Proc. IEEE ACROSET*, 2026, pp. 1–6, doi: 10.1109/ACROSET70960.2026.11742565.
- [FFPP] A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Nießner, "FaceForensics++: Learning to detect manipulated facial images," in *Proc. ICCV*, 2019, arXiv:1901.08971.
- [CDF] Y. Li, X. Yang, P. Sun, H. Qi, and S. Lyu, "Celeb-DF: A large-scale challenging dataset for DeepFake forensics," in *Proc. CVPR*, 2020, arXiv:1909.12962.
- [DFDC] B. Dolhansky *et al.*, "The DeepFake Detection Challenge (DFDC) dataset," arXiv:2006.07397, 2020.
- [GUERA] D. Güera and E. J. Delp, "Deepfake video detection using recurrent neural networks," in *Proc. AVSS*, 2018, doi: 10.1109/AVSS.2018.8639163.
- [RESNEXT] S. Xie, R. Girshick, P. Dollár, Z. Tu, and K. He, "Aggregated residual transformations for deep neural networks," in *Proc. CVPR*, 2017, arXiv:1611.05431.
- [EFFNET] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019, arXiv:1905.11946.
- [MBV3] A. Howard *et al.*, "Searching for MobileNetV3," in *Proc. ICCV*, 2019, arXiv:1905.02244.
- [SHUFFLE] N. Ma, X. Zhang, H.-T. Zheng, and J. Sun, "ShuffleNet V2: Practical guidelines for efficient CNN architecture design," in *Proc. ECCV*, 2018, arXiv:1807.11164.
- [YUNET] W. Wu, H. Peng, and S. Yu, "YuNet: A tiny millisecond-level face detector," *Mach. Intell. Res.*, 2023, doi: 10.1007/s11633-023-1423-y.
- [DURALL] R. Durall, M. Keuper, and J. Keuper, "Watch your up-convolution: CNN based generative deep neural networks are failing to reproduce spectral distributions," in *Proc. CVPR*, 2020, arXiv:2003.01826.
- [FRANK] J. Frank *et al.*, "Leveraging frequency analysis for deep fake image recognition," in *Proc. ICML*, 2020, arXiv:2003.08685.
- [F3NET] Y. Qian *et al.*, "Thinking in frequency: Face forgery detection by mining frequency-aware clues," in *Proc. ECCV*, 2020, arXiv:2007.09355.
- [LIPS] A. Haliassos *et al.*, "Lips don't lie: A generalisable and robust approach to face forgery detection," in *Proc. CVPR*, 2021, arXiv:2012.07657.
- [MAT] H. Zhao *et al.*, "Multi-attentional deepfake detection," in *Proc. CVPR*, 2021, arXiv:2103.02406.
- [MTL] H. H. Nguyen *et al.*, "Multi-task learning for detecting and segmenting manipulated facial images and videos," in *Proc. BTAS*, 2019, arXiv:1906.06876.
- [OGM] X. Peng *et al.*, "Balanced multimodal learning via on-the-fly gradient modulation," in *Proc. CVPR*, 2022, arXiv:2203.15332.
- [GUO] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017, arXiv:1706.04599.
- [GEIF] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in *Proc. NeurIPS*, 2017, arXiv:1705.08500.
- [PLATT] J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*. Cambridge, MA, USA: MIT Press, 1999.
