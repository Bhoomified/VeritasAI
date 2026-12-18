# Phase 3 development and operations

Run from the repository root with Python 3.12. Follow [installation](INSTALL.md)
using requirements.txt (including ReportLab). The old lock records Phase 2 only.
In the cloud checkout activate the prepared environment with the following commands.

~~~bash
source .venv/bin/activate
export DJANGO_DEBUG=True ANALYSIS_ASYNC=False OMP_NUM_THREADS=4
export TORCH_HOME=/workspace/.torch MPLCONFIGDIR=/tmp/veritas-mpl
python manage.py migrate --noinput
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test tests
python manage.py runserver 127.0.0.1:8000 --noreload
~~~

Use debug mode only on loopback. Production requires a strong DJANGO_SECRET_KEY,
HTTPS, allowed hosts and secure cookies. Limit request bodies at the reverse proxy.
Keep private media outside the web root. Schedule purge_media for retention and
process_outbox every minute in a separate process with the same environment.
The existing asynchronous analysis executor is process-local. Monitor stale jobs
and use durable workers before scaling to multiple hosts.

## Data and decisions

Migration 0003 defaults prior records to video. Both formats use the original
private file field. PNG and JPEG are decoded, oriented and re-encoded without
metadata. MAX_IMAGE_MB defaults to 12 and MAX_IMAGE_PIXELS to 16 million.
SHA-256 identifies the stored copy. JPEG re-encoding can change forensic signals.
Match that transformation in evaluation. Videos retain MAX_UPLOAD_SIZE_MB and
container checks plus first and last frame decoding. This sampling cannot rule
out damage in every intermediate frame. Quotas, deletion and cancellation remain.

Set IMAGE_CHECKPOINT_PATH for a trusted veritas-image-v1 artifact and
MODEL_CHECKPOINT_PATH for a compatible trained video artifact. Restart after
replacement. Check hashes against a separately trusted release manifest first.
Metadata and strict weight loading alone cannot prove training provenance.
No checkpoint is distributed. OpenCV 4 provides Haar locally. Both YuNet sources
returned HTTP 403 here. Allow media.githubusercontent.com or huggingface.co
and run the checksum-verified downloader in INSTALL.md for YuNet deployments.

The forensic workflow selects the largest suitable face for RGB spatial B0
inference, or the existing sampled, tracked video pipeline for temporal and
frame models. A missing model produces no score. Calibration, threshold and
band come from the checkpoint. Inside the open band the detector abstains.
At the edge it decides using the threshold. Only calibrated results include
complementary authenticity probability. Neither score establishes correctness.

## Review and delivery

Migration 0004 adds Review, ReviewEvent, MailPreference, Delivery and AgentRun.
Migration 0005 blocks updates and deletes of audit events in SQLite. Back up the
ledger and restrict database administration. Audit references survive record
erasure. Review notes and original evidence remain separate from model output.

Grant analysis.verify_media via Django groups to designated reviewers only.
An inconclusive result opens one pending case. Reviewers claim cases in the
dashboard queue. Only an assigned independent reviewer can stream evidence
during review. The owner retains report access. Reviewers must provide notes
to resolve the case as authentic, manipulated or uncertain. The queue flags
overdue cases. The worker recovers missing cases and releases assignments
after 48 hours. If evidence has been removed, review cannot proceed.

Users opt in on the dashboard and confirm a signed link while logged in.
Use a trusted PUBLIC_ORIGIN and protect access logs containing confirmation
URLs. Only verification mail goes to unconfirmed accounts. In-app results
remain available regardless of preferences. The default console backend is
local only. For SMTP set EMAIL_BACKEND to django.core.mail.backends.smtp.EmailBackend,
EMAIL_HOST, EMAIL_PORT, EMAIL_USE_TLS, EMAIL_HOST_USER, EMAIL_HOST_PASSWORD and
DEFAULT_FROM_EMAIL securely. No live delivery was attempted. Test mail uses memory.

Delivery keys deduplicate transitions. The worker claims due jobs atomically,
checks the current address and preferences again, and retries failures up to
five attempts. Inspect failed and stuck sending rows against provider logs
before requeueing. SMTP cannot guarantee exactly-once delivery after an
ambiguous acceptance. Logs store error classes and timestamps. No media is attached.

## Execution and explanations

Four deterministic workflows perform forensic routing, review coordination,
notification delivery and report generation. Staff see actual run counts,
latency, errors and queue depth. DISABLED_AGENTS accepts comma-separated
forensic,review,notification,report names. PDF generation is on demand with
no background queue. The owner can download a private PDF from the result page.
The HTML report supplies accessible evidence and limitations.

No Astra integration was found. Provider identity, API, authentication, rates,
tools, structured output support and cost remain unknown. The local explanation
template is sufficient for the recorded facts. A future adapter may expose
`summarise(facts: dict) -> list[str]` on a redacted numerical allowlist.
Validate schema, numbers and unchanged state with ml.explain.verify, reject
extra claims and fall back to grounded_explanation on any error. Never pass
files or account data, expose decision tools or let generated text change state.

## Reproduction

See [model audit](PHASE3_MODEL_AUDIT.md). Run notebooks 05–10 in order.
Use a kernel with requirements.txt. Set VERITAS_DATA and VERITAS_OUT as
described in the notebooks. Review release.json before configuring a model.

Use system Python with Playwright and Chromium for the browser check. On an
isolated empty test account supply SESSIONID securely from a local Django test
client. Run `python scripts/phase3_browser.py /tmp/before` on the base version,
then `python scripts/phase3_browser.py /tmp/after --baseline /tmp/before` on
this branch with the same account and browser. The second run uploads a canvas
fixture and checks PDF download. The landing, research and history pages matched
exactly. Dashboard and upload have approved functional additions and are excluded
from byte equality. No CSS or base navigation changes were made.
