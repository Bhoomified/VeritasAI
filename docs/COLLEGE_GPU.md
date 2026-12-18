# Run training on the college NVIDIA machine

The GPU is needed for training speed only. The same code runs on CPU. Use a 64-bit Python 3.11 or 3.12 environment. Open a terminal on the college computer, extract the package and change to its directory. All paths below are examples. Keep datasets and caches private.

## Existing CUDA environment

Activate the college PyTorch environment first. On Windows use PowerShell or Anaconda Prompt. On Linux use a terminal.

```sh
nvidia-smi
python -m pip install -r requirements-training.txt
python scripts/train_v3.py --check --require-cuda
```

The last command must print the GPU name, free VRAM and a kernel check of 2.0. A successful nvidia-smi alone only confirms the driver. If PyTorch is absent or CPU-only, create an isolated environment and use the official [PyTorch installer](https://pytorch.org/get-started/locally/) for the host driver, OS and CUDA build. Install matching torch and torchvision together. Avoid replacing centrally managed drivers. If the GPU is shared, follow your lab's scheduling rules.

## Prepare the inputs

Use [approved inputs](DATASET_REGISTRY_V2.md) only. The minimum private input tree is images/camera and images/generated. Include images/edited only with reliable edit labels. For paired photos, use the manifest and shared IDs. A folder with model weights is not a training set. For an optional repeat of the limited portrait experiment, review the collection terms and run the following with Git installed.

```sh
python scripts/prepare_portrait_v3.py data/headshots data/matched
```

This fetches pinned image blobs and produces matched images with a manifest. It preserves the upstream data_crossval folder as external. Substitute data/matched for images in the commands below. To supply official ImageNet weights offline append --weights PATH_TO_FILE to the training commands.

## Run

```sh
python -u scripts/train_v3.py --data images --work runs/check --mode smoke --require-cuda
python -u scripts/train_v3.py --data images --work runs/balanced --mode balanced --require-cuda --batch 16
```

On Windows the equivalent commands are `scripts\college_gpu.bat images runs\check smoke` and `scripts\college_gpu.bat images runs\balanced balanced`. Use the Python commands if the shell does not support batch files.

Smoke verifies wiring only. Balanced runs three tuning epochs. Full uses all images, 15 epochs and additional ablations. Use a new work folder for each different experiment. Add --holdout NAME before training for an excluded generator or dataset. To inspect early stages use --stage prepare, tune or features, followed by --stage all in the same work folder. Reuse identical arguments to resume from cached features or the last completed epoch. Lower --batch to 4 after memory errors. Keep the work folder outside images. The folder cache can be removed after export if no resume is needed.

A successful release gate writes VeritasAI_Trained_Models.zip in the work folder. Check status.json in veritasai_outputs and keep the printed SHA-256 separately. Copy the ZIP to your Mac. Follow [installation](MODEL_INSTALLATION.md). If calibration fails, retain the metrics as research only. Never upload private images, cached embeddings or credentials to GitHub.

## Combined B0 and CLIP experiment

After the CUDA check, use a directory named images with multiple approved generator families and external camera references. Follow the [holdout protocol](KAGGLE_TRAINING_GUIDE.md#clip-and-unseen-generators). Replace Midjourney with the exact name in your dataset.

```sh
python -u scripts/train_v3.py --data images --work runs/clip-fold1 --mode balanced --batch 8 --require-cuda --clip --holdout Midjourney
```

If the model host is unavailable, set VERITAS_CLIP_WEIGHTS to the official ViT-B-32.pt path before training. In PowerShell use `$env:VERITAS_CLIP_WEIGHTS="C:\models\ViT-B-32.pt"`. On Linux use `export VERITAS_CLIP_WEIGHTS=/path/to/ViT-B-32.pt`. Omit --clip and choose a different work directory to compare B0 on the same split.
