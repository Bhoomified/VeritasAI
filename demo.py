"""Start the local portrait demo with the verified Colab checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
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


def verify_weights():
    if not CHECKPOINT.is_file():
        sys.exit(f"Copy the Colab fine_tuned.pt to {CHECKPOINT} and try again.")
    expected = json.loads(RESULT.read_text())["models"]["fine_tuned"]["checkpoint_sha256"]
    with CHECKPOINT.open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != expected:
            sys.exit("Checkpoint differs from the published Colab run. Check fine_tuned.pt.")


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
    index = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/cpu"]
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
    """Send queued messages only to this terminal, using the server's signing key."""
    from django.core.management import call_command
    from django.db import OperationalError, close_old_connections
    from analysis.models import Delivery
    while True:
        time.sleep(3)
        try:
            if Delivery.objects.filter(status="pending").exists():
                call_command("process_outbox")
        except OperationalError:
            print("Demo database busy. Retrying mail shortly.", flush=True)
        finally:
            close_old_connections()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-env", action="store_true", help="Use existing dependencies")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--reviewer", metavar="USERNAME", help="Grant review access to an existing local demo account and exit")
    args = parser.parse_args()
    if sys.version_info[:2] not in ((3, 11), (3, 12), (3, 13)):
        sys.exit("Please run demo.py with Python 3.11 or 3.12.")
    verify_weights()
    if not args.current_env:
        python = str(demo_python())
        os.execv(python, [python, str(ROOT / "demo.py"), "--current-env", *sys.argv[1:]])
    os.environ.update(
        DJANGO_SETTINGS_MODULE="veritasai.settings", DJANGO_DEBUG="True", DJANGO_SECRET_KEY=secrets.token_urlsafe(48),
        DJANGO_ALLOWED_HOSTS="127.0.0.1,localhost", DJANGO_CSRF_TRUSTED_ORIGINS="",
        IMAGE_CHECKPOINT_PATH=str(CHECKPOINT), MODEL_CHECKPOINT_PATH="",
        SQLITE_NAME="demo.sqlite3", MEDIA_ROOT=str(ROOT / "media/demo"),
        EMAIL_BACKEND="django.core.mail.backends.console.EmailBackend",
        PUBLIC_ORIGIN=URL.rstrip("/"), ANALYSIS_ASYNC="False", OMP_NUM_THREADS="4",
    )
    import django
    from django.core.management import call_command
    django.setup()
    if args.reviewer:
        from django.contrib.auth.models import Permission, User
        user = User.objects.filter(username=args.reviewer).first()
        if user is None:
            sys.exit("Register this second account in the demo first.")
        user.user_permissions.add(Permission.objects.get(content_type__app_label="analysis", codename="verify_media"))
        print(f"Review access granted to {user.username} in demo.sqlite3.")
        return
    call_command("migrate", interactive=False)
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
