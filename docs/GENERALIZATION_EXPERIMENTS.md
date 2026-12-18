# Generalisation protocol

Predeclare dataset and generator holdouts using HOLDOUT. Group originals, edits and identities before fitting. Confirm there is no shared group across splits. Run separate frozen and tuned experiments with identical seed, input inventory and caps. Full mode fits leave-one-component-out stacks. The robustness rows use JPEG 60, Gaussian blur and 128-square resizing, capped at 256 test examples outside full mode. Compare those rows on the matching subset only. Record compression, source and generator distributions.

Reserve new external data for final replication after freezing choices. Repeat independent training seeds and bootstrap by source group for uncertainty. Include class-specific false negatives and camera false positives. Do not use test failures to choose the next threshold on that same set. Cross-generator results, confidence intervals and real robustness comparisons remain pending.
