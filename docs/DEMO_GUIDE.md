# Four-minute demonstration

1. Run `python3.12 demo.py --video` with the private portrait weights, or add `--bundle checkpoints/veritasai_v3/current` after installing an eligible image release. Meso4 is downloaded once at setup and checked before loading. Open http://127.0.0.1:3000/. The project stays on loopback.
2. Register a local account. Under **Notification agent**, enable updates and save preferences. Open **Demo inbox**, refresh after three seconds, click **Confirm alerts** and confirm on the next page. If the server restarts, previews disappear. Request another confirmation after a minute when needed.
3. Select **Analyse media**. Upload an approved frontal portrait and show the decision, model scope and PDF. Try another image without a face. Detailed mode can score a scene, while the original model requires a face. Inspect the spectrum and activation map, explaining that texture alone cannot identify edited pixels.
4. Upload a short MP4 showing a consenting participant. Show usable frame count, raw scores and the review queue. All scored Meso4 clips require review. A second registered account can claim a case after `python3.12 demo.py --reviewer NAME`. A reviewer may leave it inconclusive. Never assign the same uploader to their own case.
5. Open **Demo inbox** again and show the pending and review messages. The latest status is on the dashboard. Download the PDF or JSON from history. Delete the media to remove access to original and derived views.

## Examples for the v3 portrait pilot

Use **Detailed** or **Research** with the supplied CPU pilot. These examples were selected to illustrate different outcomes from the existing held-out pool. They are unsuitable for a new accuracy estimate. Save the original files without re-encoding.

| Original image | Observed outcome |
| --- | --- |
| [FFHQ 69001](https://raw.githubusercontent.com/bhunakit/HeadshotClassification/d9c8a26912a5a1f866855801ac319f365855b8ee/data_crossval/real/69001.png) | Likely camera-captured |
| [FFHQ 69000](https://raw.githubusercontent.com/bhunakit/HeadshotClassification/d9c8a26912a5a1f866855801ac319f365855b8ee/data_crossval/real/69000.png) | Inconclusive because the branches disagree |
| [StyleGAN2 f0](https://raw.githubusercontent.com/bhunakit/HeadshotClassification/d9c8a26912a5a1f866855801ac319f365855b8ee/data_crossval/fake/f0.jpg) | AI involvement suspected, subtype undetermined, sent for review |

The Quick mode uses the separate earlier Colab model. It can return different outcomes on the same file.

## Real Gmail delivery

Stop the preview server. Run `python3.12 demo.py --video --gmail`. Use your own sending Gmail address and a Google [App Password](https://support.google.com/accounts/answer/185833) at the hidden prompt. This requires two-step verification and a Google account that permits app passwords. Keep credentials out of Git, chats, screenshots and command lines. Gmail uses TLS on port 587. The launcher checks authentication before starting. The real-mail demo uses `demo-gmail.sqlite3` and `media/demo-gmail`, separate from preview accounts and queued jobs.

Register using an address you control. Enable alerts, open the verification email in that same Mac browser while signed in and confirm. Upload a new file. No attachment is sent. Mail includes the filename, result and local report URL, so use non-sensitive filenames. The localhost links only open on the machine running the app. Gmail acceptance does not guarantee inbox placement. Check the delivery status, sender policy and spam folder if a message is missing. Use the preview if a managed account blocks SMTP. Review permissions in Gmail mode use `--gmail --reviewer NAME`.

## Historical Phase 2 video-only walkthrough

Goal: show a working, honest system in about 10 minutes. Two demo modes exist, and the presenter must
say which one is running.

| Mode | When | What the audience sees |
|---|---|---|
| **A – No trained model** | No `MODEL_CHECKPOINT_PATH` set | Real server-side upload validation (size, type, magic bytes) and privacy controls. Every analysis stops at the model-loading stage with **Model Unavailable**, before any face processing. The research page shows measured efficiency and "Accuracy: Pending". |
| **B – Trained model** (available now) | `MODEL_CHECKPOINT_PATH` points to the WildDeepfake checkpoint `…_frame_prob_cv-A.pt` (Approach A, RD-20) | Calibrated probability, threshold and inconclusive band, frame timeline. Most clips will be **Inconclusive**: the band is wide because the model reaches about 0.8 AUC. Approach A has no gate weights. |

Never present Mode A as a detector. Never use a fixture-trained checkpoint: inference refuses it.

## Preparation (the day before)
```bash
source .venv/bin/activate
```
```bash
python manage.py test tests
```
```bash
python manage.py migrate
```
```bash
python manage.py createsuperuser
```
* Mode B only: rebuild or copy the deployed checkpoint (it is not in git; see `FINAL_IMPLEMENTATION_REPORT.md` §6), set `MODEL_CHECKPOINT_PATH` in `.env` and confirm `/dashboard/` shows the checkpoint card
  (version, backbone/head, calibration, test AUC).
* Prepare 3–4 short clips **you have the right to use**: the team's own consented recordings, plus
  videos from the test split of a licensed dataset (shown locally only, never uploaded elsewhere).
  Include one clip without a visible face, to demonstrate Insufficient Facial Evidence.
* Prepare one renamed non-video file (e.g. `notes.txt` renamed to `clip.mp4`) to demonstrate rejection.
* Set `ANALYSIS_ASYNC=True` so the live stage tracker is visible.

## Script
1. **Landing page (1 min).** The three evidence streams on one shared encoder. The efficiency tiles
   are read from `results/benchmarks/*.json`. "Accuracy: Pending" is deliberate until benchmark data
   access is granted.
2. **Research page (2 min).** The backbone latency chart (hover for p95 and GMACs). Point out the 11×
   MAC reduction but only ~2.9× backbone latency reduction (RD-02). The ONNX fp32 speed-up and the
   negative INT8 result. The decision states.
3. **Upload (2 min).** Drag a clip. The preview plays locally and nothing is sent until you press
   Analyse. The progress bar shows real bytes uploaded. Then upload the renamed text file: the server
   rejects it from its magic bytes.
4. **Live analysis (1 min).** The stage tracker updates from the server. In Mode B: Loading model →
   Validating → Face tracking → Running detector → Calibrating, with measured timings. In Mode A the
   job ends at Loading model, and the tracker shows exactly that.
5. **Result (2 min).**
   * Mode A: Model Unavailable, with the reason. No face processing or score happens without a model.
   * Mode B: the verdict, the calibrated probability, the meter with the validation threshold and the
     inconclusive band, gate weights ("model weighting, not explanation"), the frame timeline
     ("attention is not localisation"), metadata (detector, face coverage, SHA-256), timings and limitations.
6. **Privacy (1 min).** Delete the uploaded video and keep the report. Show that `/media/...` returns
   404 and that another account gets 404 on this analysis.
7. **History and settings (1 min).** Search and filter. Delete all videos. Account deletion requires
   the password.

## Likely questions during the demo
* *"How accurate is it?"* On WildDeepfake's official test split, test AUC is 0.81 for the deployed model, and it decides
  only about 8 % of videos at the chosen error target. FF++/Celeb-DF results are pending access. Never quote fixture runs.
* *"Why is the demo model not the tri-stream model?"* On WildDeepfake the extra streams did not beat frame averaging,
  and the pre-registered rule picked the cheapest model among equals (RD-20).
* *"Is 91 % confidence the probability it is fake?"* Only when the checkpoint carries a validation
  calibration map. Otherwise the UI says "uncalibrated model score" and shows no confidence.
* *"Can it tell which frames were manipulated?"* No. It is a video-level detector, and the timeline
  shows usable faces and temporal attention, not localisation.

## Fallback
If the live demo fails (projector, network, laptop), use screenshots you took during rehearsal **in the
mode you will present**, plus the test-suite output. Never use screenshots of mocked outcomes. The
layout check described in `FINAL_IMPLEMENTATION_REPORT.md` used mocked results and is not demo material.

## Whole-image research route

Follow MODEL_INSTALLATION.md. Start with an approved camera photo, then a documented generated sample, an edited pair if supported, and a low-detail input. Compare votes and original metadata indicators. Open the 3×3 residual grid and explain its limitations. Export PDF and JSON. Demonstrate review with a separate authorised reviewer. If no eligible checkpoint exists show the unavailable state and use scripts/smoke_v3.py for wiring only.
