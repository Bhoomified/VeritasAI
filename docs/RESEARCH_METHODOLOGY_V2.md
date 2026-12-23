# Can complementary evidence improve detection on unseen sources?

The historical portrait task conflates class, source and generator family. An authentic foreground with a generated background may evade a facial crop. We test whether full-image, face, frequency, residual and patch information can reduce that gap with a shared encoder.

Hypotheses to test separately are improved transfer with diverse generators, fewer missed edits with complementary crops, incremental value from residual and frequency statistics, fewer false negatives at a fixed false-alarm rate after calibration, and lower selective risk at reduced coverage. None has been established by fixture tests.

Fit standardized features with class-balanced regularised logistic regression. For each component use z = W((x − mean)/scale) + b. The stack uses concatenated component logits and indicators, and reports softmax(stack/T). Train and calibrate on disjoint groups. See GENERALIZATION_EXPERIMENTS.md and EVALUATION_METRICS.md for evaluation. Report measured effect sizes and uncertainty rather than anticipated wins. Future comparisons should test alternative embeddings, explicit out-of-domain rejection and localized editing with verified masks.

Relevant work includes [Zhu et al., GenImage, arXiv 2306.08571](https://arxiv.org/abs/2306.08571) for cross-generator evaluation and [Guo et al., On Calibration of Modern Neural Networks, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) for temperature scaling. Neither validates this implementation. Obtain consent for identifiable edits, evaluate subgroup errors and permit human appeal. Do not make punitive decisions from a detector score.
