import os
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def env_bool(name, default="False"):
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


DEBUG = env_bool("DJANGO_DEBUG", "False")
_INSECURE_KEY = "dev-only-change-me"
SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", _INSECURE_KEY if DEBUG else "")
if not DEBUG and (not SECRET_KEY or SECRET_KEY in {_INSECURE_KEY, "replace-with-your-local-secret"}):
    raise ImproperlyConfigured("Set a strong DJANGO_SECRET_KEY when DJANGO_DEBUG is False.")
ALLOWED_HOSTS = [h.strip() for h in os.getenv("DJANGO_ALLOWED_HOSTS", "127.0.0.1,localhost").split(",") if h.strip()]
CSRF_TRUSTED_ORIGINS = [o.strip() for o in os.getenv("DJANGO_CSRF_TRUSTED_ORIGINS", "").split(",") if o.strip()]

INSTALLED_APPS = [
    "django.contrib.admin", "django.contrib.auth", "django.contrib.contenttypes",
    "django.contrib.sessions", "django.contrib.messages", "django.contrib.staticfiles",
    "django.contrib.humanize",
    "accounts", "analysis",
]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "veritasai.middleware.SecurityHeadersMiddleware",
]
ROOT_URLCONF = "veritasai.urls"
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "DIRS": [BASE_DIR / "templates"], "APP_DIRS": True,
    "OPTIONS": {"context_processors": [
        "django.template.context_processors.debug", "django.template.context_processors.request",
        "django.contrib.auth.context_processors.auth", "django.contrib.messages.context_processors.messages",
    ]},
}]
WSGI_APPLICATION = "veritasai.wsgi.application"
DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": BASE_DIR / os.getenv("SQLITE_NAME", "db.sqlite3"),
                         "OPTIONS": {"timeout": 20}}}
CACHES = {"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache", "LOCATION": "veritasai"}}
AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator", "OPTIONS": {"min_length": 10}},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]
LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True
STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"
MEDIA_URL = "media/"                # never routed publicly; see veritasai/urls.py
MEDIA_ROOT = Path(os.getenv("MEDIA_ROOT", BASE_DIR / "media"))
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
LOGIN_URL = "accounts:login"
LOGIN_REDIRECT_URL = "analysis:dashboard"
LOGOUT_REDIRECT_URL = "analysis:landing"

# ---- uploads & resource limits
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "100"))
FILE_UPLOAD_MAX_MEMORY_SIZE = 5 * 1024 * 1024          # larger uploads stream to a temp file
DATA_UPLOAD_MAX_MEMORY_SIZE = 5 * 1024 * 1024          # non-file POST body cap
FILE_UPLOAD_PERMISSIONS = 0o600
FILE_UPLOAD_DIRECTORY_PERMISSIONS = 0o700
UPLOADS_PER_HOUR = int(os.getenv("UPLOADS_PER_HOUR", "20"))
MAX_ACTIVE_ANALYSES = int(os.getenv("MAX_ACTIVE_ANALYSES", "1"))
VIDEO_RETENTION_DAYS = int(os.getenv("VIDEO_RETENTION_DAYS", "7"))
LOGIN_FAILURE_LIMIT = int(os.getenv("LOGIN_FAILURE_LIMIT", "5"))

# ---- model / analysis
MODEL_CHECKPOINT_PATH = os.getenv("MODEL_CHECKPOINT_PATH", "")
MIN_FACE_RATIO = float(os.getenv("MIN_FACE_RATIO", "0.5"))
ANALYSIS_ASYNC = env_bool("ANALYSIS_ASYNC", "True")
ANALYSIS_WORKERS = int(os.getenv("ANALYSIS_WORKERS", "1"))
# Phase-1 settings kept for compatibility (inference now reads frames/version from the checkpoint)
MODEL_VERSION = os.getenv("MODEL_VERSION", "")
SAMPLED_FRAMES = int(os.getenv("SAMPLED_FRAMES", "16"))
USE_IMAGENET_WEIGHTS = env_bool("USE_IMAGENET_WEIGHTS", "False")

# ---- security headers / cookies
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
SESSION_COOKIE_AGE = 60 * 60 * 8
CSRF_COOKIE_HTTPONLY = True
CSRF_COOKIE_SAMESITE = "Lax"
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"
SECURE_CROSS_ORIGIN_OPENER_POLICY = "same-origin"
X_FRAME_OPTIONS = "DENY"
if not DEBUG:
    SESSION_COOKIE_SECURE = env_bool("DJANGO_SECURE_COOKIES", "True")
    CSRF_COOKIE_SECURE = SESSION_COOKIE_SECURE
    SECURE_SSL_REDIRECT = env_bool("DJANGO_SSL_REDIRECT", "False")     # enable behind HTTPS
    SECURE_HSTS_SECONDS = int(os.getenv("DJANGO_HSTS_SECONDS", "0"))
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https") if env_bool("DJANGO_BEHIND_PROXY") else None

LOGGING = {
    "version": 1, "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "loggers": {"veritasai": {"handlers": ["console"], "level": os.getenv("LOG_LEVEL", "INFO")}},
}

MAX_IMAGE_MB = int(os.getenv("MAX_IMAGE_MB", "100"))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "50000000"))
IMAGE_CHECKPOINT_PATH = os.getenv("IMAGE_CHECKPOINT_PATH", "")
DISABLED_AGENTS = os.getenv("DISABLED_AGENTS", "").split(",")
PUBLIC_ORIGIN = os.getenv("PUBLIC_ORIGIN", "http://127.0.0.1:8000").rstrip("/")
EMAIL_BACKEND = os.getenv("EMAIL_BACKEND", "django.core.mail.backends.console.EmailBackend")
EMAIL_HOST = os.getenv("EMAIL_HOST", "localhost")
EMAIL_PORT = int(os.getenv("EMAIL_PORT", "587"))
EMAIL_USE_TLS = env_bool("EMAIL_USE_TLS", "True")
EMAIL_HOST_USER = os.getenv("EMAIL_HOST_USER", "")
EMAIL_HOST_PASSWORD = os.getenv("EMAIL_HOST_PASSWORD", "")
DEFAULT_FROM_EMAIL = os.getenv("DEFAULT_FROM_EMAIL", "noreply@localhost")
EMAIL_TIMEOUT = 20

# Explicit opt-in keeps legacy deployments independent of research bundles.
VERITAS_MODEL_DIR = os.getenv("VERITAS_MODEL_DIR","")
VERITAS_DEVICE = os.getenv("VERITAS_DEVICE","cpu")
VERITAS_C2PA = env_bool("VERITAS_C2PA")

# A local preview can never expose a live verification token.
DEMO_MAIL = os.getenv("VERITAS_DEMO_MAIL", "") if DEBUG else ""
if DEMO_MAIL == "preview" and EMAIL_BACKEND != "django.core.mail.backends.dummy.EmailBackend":
    raise ValueError("Preview requires the dummy backend")
