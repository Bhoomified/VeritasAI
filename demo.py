"""Run the local VeritasAI image, video and notification demo."""

import argparse
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import secrets
import smtplib
import ssl
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints/colab/fine_tuned.pt"
RESULT = ROOT / "results/portrait-pilot/20261218-075451-5d7e65/metrics.json"
URL = "http://127.0.0.1:3000/"
TORCH = ["torch==2.8.0", "torchvision==0.23.0"]


def connect_gmail(settings, get_connection):
    """Keep the successful secure transport for subsequent outbox deliveries."""
    for port in (465, 587):
        settings.EMAIL_PORT = port
        settings.EMAIL_USE_SSL = port == 465
        settings.EMAIL_USE_TLS = port == 587
        try:
            with get_connection():
                pass
        except smtplib.SMTPAuthenticationError as exc:
            sys.exit(
                f"Gmail rejected login (SMTP {exc.smtp_code}). Check that the "
                "App Password belongs to the sender and the account allows SMTP."
            )
        except ssl.SSLCertVerificationError:
            sys.exit("Gmail certificate verification failed. Check system time and network trust.")
        except OSError as exc:
            print(f"Gmail port {port} failed ({type(exc).__name__}).")
            continue
        print(f"Gmail authenticated on port {port}. Confirm your email once to receive results automatically.")
        return
    sys.exit("Both secure Gmail connections failed. Try a phone hotspot or omit --gmail for local preview.")


def verify_weights():
    if not CHECKPOINT.is_file():
        sys.exit(f"Copy the Colab fine_tuned.pt to {CHECKPOINT} and try again.")
    expected = json.loads(RESULT.read_text())["models"]["fine_tuned"][
        "checkpoint_sha256"
    ]
    with CHECKPOINT.open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != expected:
            sys.exit(
                "Checkpoint differs from the published Colab run. Check fine_tuned.pt."
            )


def demo_python():
    folder = ROOT / ".venv-demo"
    python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    requirements = ROOT / "requirements-demo.txt"
    stamp = folder / ".installed"
    digest = hashlib.sha256(requirements.read_bytes() + str(TORCH).encode()).hexdigest()
    if not python.exists():
        venv.create(folder, with_pip=True)
    elif stamp.exists() and stamp.read_text() == digest:
        return python
    pip = [str(python), "-m", "pip", "install"]
    index = (
        []
        if sys.platform == "darwin"
        else ["--index-url", "https://download.pytorch.org/whl/cpu"]
    )
    subprocess.run(pip + TORCH + index, check=True)
    subprocess.run(pip + ["-r", str(requirements)], check=True)
    stamp.write_text(digest)
    return python


def open_when_ready():
    for _ in range(60):
        try:
            with urllib.request.urlopen(URL, timeout=5):
                webbrowser.open(URL)
                return
        except OSError:
            time.sleep(0.5)


def local_mail():
    """Deliver due alerts on the same process as the local server."""
    from django.core.management import call_command
    from django.db import OperationalError, close_old_connections
    from analysis.models import Delivery
    from django.utils import timezone

    while True:
        time.sleep(3)
        try:
            if Delivery.objects.filter(
                status="pending", due__lte=timezone.now()
            ).exists():
                call_command("process_outbox")
        except OperationalError:
            print("Demo database busy. Retrying mail shortly.", flush=True)
        finally:
            close_old_connections()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--current-env", action="store_true", help="Use existing dependencies"
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--reviewer",
        metavar="USERNAME",
        help="Grant review access to an existing local demo account and exit",
    )
    parser.add_argument(
        "--gmail",
        action="store_true",
        help="Use Gmail over TLS with a separate local demo database",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Install the pinned experimental Meso4 frame screen",
    )
    parser.add_argument(
        "--video-checkpoint",
        type=Path,
        help="Existing trained VeritasAI video checkpoint",
    )
    parser.add_argument(
        "--bundle", type=Path, help="Installed multi-evidence release directory"
    )
    args = parser.parse_args()
    if sys.version_info[:2] not in ((3, 11), (3, 12), (3, 13)):
        sys.exit(
            f"Python {sys.version.split()[0]} detected. Try python3.12 demo.py (3.11–3.13 supported)."
        )
    if not args.current_env:
        python = str(demo_python())
        os.execv(
            python, [python, str(ROOT / "demo.py"), "--current-env", *sys.argv[1:]]
        )
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    bundle = args.bundle or os.getenv("VERITAS_MODEL_DIR")
    if bundle:
        os.environ["VERITAS_MODEL_DIR"] = str(Path(bundle).resolve())
    elif not args.reviewer:
        verify_weights()
    if args.video_checkpoint and args.video:
        parser.error("Select a native video checkpoint or the experimental screen")
    if args.video_checkpoint:
        os.environ["MODEL_CHECKPOINT_PATH"] = str(args.video_checkpoint.resolve())
    elif args.video:
        from ml.meso import setup

        path = ROOT / "checkpoints/video/Meso4_DF.h5"
        try:
            setup(path)
        except (OSError, ValueError) as error:
            sys.exit(
                f"Cannot install the pinned Meso4 model ({type(error).__name__}). See docs/mesonet/README.md."
            )
        os.environ["MODEL_CHECKPOINT_PATH"] = str(path)
    database = "demo-gmail.sqlite3" if args.gmail else "demo.sqlite3"
    os.environ.update(
        DJANGO_SETTINGS_MODULE="veritasai.settings",
        DJANGO_DEBUG="True",
        DJANGO_SECRET_KEY=secrets.token_urlsafe(48),
        DJANGO_ALLOWED_HOSTS="127.0.0.1,localhost",
        DJANGO_CSRF_TRUSTED_ORIGINS="",
        IMAGE_CHECKPOINT_PATH=str(CHECKPOINT),
        SQLITE_NAME=database,
        MEDIA_ROOT=str(ROOT / "media" / Path(database).stem),
        VERITAS_DEMO_MAIL="gmail" if args.gmail else "preview",
        EMAIL_BACKEND=(
            "django.core.mail.backends.smtp.EmailBackend"
            if args.gmail
            else "django.core.mail.backends.dummy.EmailBackend"
        ),
        PUBLIC_ORIGIN=URL.rstrip("/"),
        ANALYSIS_ASYNC="False",
        OMP_NUM_THREADS="4",
    )
    import django
    from django.conf import settings
    from django.core.management import call_command

    django.setup()
    if args.reviewer:
        from django.contrib.auth.models import Permission, User

        user = User.objects.filter(username=args.reviewer).first()
        if user is None:
            sys.exit("Register this second account in the demo first.")
        user.user_permissions.add(
            Permission.objects.get(
                content_type__app_label="analysis", codename="verify_media"
            )
        )
        print(f"Review access granted to {user.username} in {database}.")
        return
    if args.gmail:
        from django.core.mail import get_connection
        from django.core.validators import validate_email
        from django.core.exceptions import ValidationError

        mailbox = input("Gmail sender address: ").strip()
        try:
            validate_email(mailbox)
        except ValidationError:
            sys.exit("Invalid sender address")
        settings.EMAIL_HOST = "smtp.gmail.com"
        settings.DEFAULT_FROM_EMAIL = settings.EMAIL_HOST_USER = mailbox
        settings.EMAIL_HOST_PASSWORD = getpass(
            "Google App Password (hidden): "
        ).replace(" ", "")
        if not settings.EMAIL_HOST_PASSWORD:
            sys.exit("A Google App Password is required.")
        connect_gmail(settings, get_connection)
    else:
        print("Local preview only. Open Demo inbox on your dashboard.")
    call_command("migrate", interactive=False)
    call_command("verify_models")
    if settings.MODEL_CHECKPOINT_PATH:
        from analysis.model_registry import active_model

        if not active_model()["available"]:
            sys.exit("Video checkpoint failed validation. Check MODEL_CHECKPOINT_PATH.")
    threading.Thread(target=local_mail, daemon=True).start()
    print(f"Open {URL}  •  Stop with Ctrl+C", flush=True)
    if not args.no_browser:
        threading.Thread(target=open_when_ready, daemon=True).start()
    call_command("runserver", "127.0.0.1:3000", use_reloader=False)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
