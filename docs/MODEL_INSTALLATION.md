# Install a trusted experiment

After [environment setup](DEPLOYMENT_GUIDE.md), review model provenance, permissions, confusion matrix, class coverage, false alarms and external results. Built-in checks are necessary but cannot establish deployment suitability. Use only a ZIP you trust. Internal hashes alone cannot authenticate a sender.

```sh
read -r -p "Trusted SHA-256 from training output: " HASH
python scripts/install_model_bundle.py --bundle "$HOME/Downloads/VeritasAI_Trained_Models.zip" --sha256 "$HASH"
export VERITAS_MODEL_DIR="$PWD/checkpoints/veritasai_v3/current"
export VERITAS_DEVICE=cpu
python manage.py verify_models
python manage.py runserver 127.0.0.1:8000
```

On macOS zsh, use `read "HASH?Trusted SHA-256 from training output: "` in place of the Bash read line. The installer restricts filenames and sizes, checks hashes, loads tensor weights with weights_only=True, checks schema and performs CPU inference before switching a local symlink. The previous release is retained. Run one installer at a time. After two successful installations roll back with `python scripts/install_model_bundle.py --rollback` then verify and restart workers. For the old portrait path unset VERITAS_MODEL_DIR and set IMAGE_CHECKPOINT_PATH to the approved portrait file. A configured invalid release fails closed.
