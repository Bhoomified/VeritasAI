# Apple Silicon local development

From the source directory in Terminal with Python 3.12 installed, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export DJANGO_DEBUG=True
export DJANGO_SECRET_KEY="$(python -c 'import secrets;print(secrets.token_hex(32))')"
python manage.py migrate
python manage.py check
python manage.py test tests
python manage.py runserver 127.0.0.1:8000
```

Open http://127.0.0.1:8000/ and register a local account. A missing checkpoint is expected to show unavailable. Stop with Control-C before following MODEL_INSTALLATION.md, then restart from the same shell. No new migration is needed. CPU is the default. Use VERITAS_DEVICE=mps only after checking device support and parity. Keep debug off and follow SECURITY.md outside local development. Optional offline provenance uses pip install c2pa-python==0.39.1 and VERITAS_C2PA=True. No online trust or revocation service is required by this workflow.
