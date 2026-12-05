# Dataset D – Consented Synthetic Manipulations (protocol)

**Status: BLOCKED BY EXTERNAL ACCESS / TEAM DECISION (B5).** No synthetic videos have been generated.
This document fixes the protocol in advance, so the dataset can be built without changing the
evaluation code, and so it cannot be built in a way that harms anyone.

## Purpose
An additional **out-of-distribution test set**, never used for training, model selection or
calibration, to probe RQ4 (generalisation) on manipulation pipelines that are newer than or different
from those in FF++. It complements, and does not replace, Celeb-DF v2 and the DFDC sample.

## Ethical constraints (non-negotiable)
1. **Consent.** Only footage of team members or volunteers who have signed a written consent form
   that names the purpose (research on deepfake detection), the manipulations performed, storage,
   retention and withdrawal. Each person may withdraw. Their videos and every derived fake are then
   deleted, and the manifest is regenerated.
2. **No impersonation of real third parties.** No celebrities, public figures, or anyone who has not
   consented, whether as source or target. No generated speech or audio. No content that is sexual,
   defamatory, political or misleading.
3. **Containment.** Videos stay in private storage (private Kaggle dataset or university drive). They
   are never committed, published or uploaded to third-party services. Every generated file carries
   the visible watermark `SYNTHETIC – VERITASAI RESEARCH` in a corner. The detector sees only the
   central face crop, so the watermark does not leak the label (to be checked; see below).
4. **Approval.** The project guide (Amit Kachavimath) approves the consent form and this protocol
   before any generation starts. Record the approval date here: `<DATE>`.

## Generation (candidates, to be confirmed by the team)
Use only open-source tools whose licence permits research use, run on Colab or Kaggle:

| Family | Candidate (verify licence and weights before use) | Manipulation |
|---|---|---|
| Face reenactment | First Order Motion Model (Siarohin et al., NeurIPS 2019) | Expression/pose transfer between two consenting participants |
| Face swap | SimSwap (Chen et al., ACM MM 2020) | Identity swap between two consenting participants |

The final choice, versions, commit hashes and weight checksums go in the provenance file. These
tools were not downloaded or run in Phase 2: the container cannot reach the release hosts (B5).

## Folder layout (parsed by `ml.datasets.rows_folders`)
```
dataset_d/
  real/  <personId>_<clipNo>.mp4                    e.g. p01_003.mp4
  fake/  <targetId>+<sourceId>_<method>_<n>.mp4      e.g. p01+p02_simswap_0.mp4
  provenance.jsonl
```
Every person a video involves is listed before the first `_`, joined with `+`. Union-find grouping
then puts all of a person's real and fake videos in one group (unit test
`FolderLayoutTests`). Dataset D is test-only, so this mainly prevents a person from appearing in both
the FF++-calibrated model's validation material and Dataset D if the team later trains on it.

```bash
python -m ml.prepare manifest --layout folders --root dataset_d --dataset synthD --out data/synthD --test-only
```

## Provenance record (one JSON line per generated video)
```json
{"file": "fake/p01+p02_simswap_0.mp4", "sha256": "…", "method": "simswap",
 "tool_version": "<git commit>", "weights_sha256": "…", "source_video": "real/p02_001.mp4",
 "target_video": "real/p01_004.mp4", "consent_ids": ["C-01", "C-02"], "generated_utc": "…",
 "operator": "<initials>", "params": {"resolution": 512}, "watermarked": true}
```

## Quality checks before use
* YuNet face ratio ≥ 0.5 on every video (otherwise the video is excluded and the count reported).
* Matching compression: re-encode real and fake with the same codec and CRF (e.g. H.264, CRF 23) so
  the compression level cannot act as a label shortcut. Record the ffmpeg command line.
* Watermark leakage check: verify that the face crop (margin 1.3) never contains the watermark
  region. Report frequency-only AUC separately as a shortcut indicator.
* Size target: about 50 real and 100 fake clips of 5–10 s (2 methods). Report the exact numbers obtained.

## Reporting
Dataset D results are reported as a separate column, with the number of participants and clips and
the bootstrap CI. Given the small number of identities, these results are explicitly exploratory.
