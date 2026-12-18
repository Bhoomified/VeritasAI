# VeritasAI
VeritasAI is a Django research app for comparing image-origin evidence and examining faces in video. The image models answer different questions. A portrait score covers the largest face. A multi-evidence release also looks at the background and the rest of the photograph.

[Demo](#run-the-demo) · [College GPU](docs/COLLEGE_GPU.md) · [Kaggle notebook](notebooks/VeritasAI_Complete_Training_Kaggle.ipynb) · [Install a release](docs/MODEL_INSTALLATION.md) · [Research limits](docs/RESEARCH_LIMITATIONS.md)

[CPU pilot](results/v3-portrait-cpu/) · [Colab notebook](https://colab.research.google.com/github/Bhoomified/VeritasAI/blob/7bf62f7e7cc54e8f7eec0a7ec4378811bf83595f/notebooks/11_portrait_finetune_colab.ipynb) · [One-page results](results/portrait-pilot/20261218-075451-5d7e65/VeritasAI-Colab-results.pdf) · [Video research](docs/EXPERIMENT_REGISTRY.md)

## Run the demo

Use `python3.12 demo.py --video` to add the [experimental Meso4 screen](docs/mesonet/README.md). It checks up to 16 tracked faces in a clip. Video results from this screen require review. To run a calibrated in-house video model instead, supply `--video-checkpoint PATH_TO_VERITAS_VIDEO.pt`. Both options are independent of the portrait classifier.

For a whole-image experiment, install a verified release and run `python3.12 demo.py --bundle checkpoints/veritasai_v3/current --video`. With the optional legacy weights present you can switch between **Quick**, **Detailed** and **Research**. The comparison never changes the detailed verdict. See the [presentation walkthrough](docs/DEMO_GUIDE.md).

Use Python 3.11 or 3.12. The first launch needs internet access to install dependencies. In a Git checkout, put the trusted Colab file at `checkpoints/colab/fine_tuned.pt`. The private demo bundle already includes it. The [expected SHA-256](results/portrait-pilot/20261218-075451-5d7e65/metrics.json) identifies the exact run below.

```sh
python3 demo.py
```

On Windows, use `py -3.12 demo.py`. The launcher prepares a virtual environment and SQLite database, checks the weights, and opens [the local app](http://127.0.0.1:3000/).

1. Create a local account with a throwaway address such as `demo@example.test`. Choose **Analyse media**.
2. Select a JPG or PNG with one clear, frontal face. Check the preview, then press **Analyse media**. Images are limited to 12 MB and 16 megapixels.
3. Read the score against the shaded review band. Download the forensic PDF or reopen the result from **History**.
4. Try a photo without a face. The app should explain why it cannot give a score.

Stop with **Ctrl+C**. The demo keeps accounts and reports in `demo.sqlite3` and uploads in `media/demo/`. Delete uploads from the report page. Email stays local and a human review requires a separate reviewer account. Use only images you have permission to process.

<details>
<summary>Try three test portraits and the review workflow</summary>

Save these original files from the held-out collection. They illustrate the three paths and are already part of the reported test set.

| Example | Observed demo score | Outcome |
| --- | ---: | --- |
| [FFHQ portrait](https://raw.githubusercontent.com/bhunakit/HeadshotClassification/d9c8a26912a5a1f866855801ac319f365855b8ee/data_crossval/real/69000.png) | 1.5% | Likely authentic |
| [StyleGAN2 portrait](https://raw.githubusercontent.com/bhunakit/HeadshotClassification/d9c8a26912a5a1f866855801ac319f365855b8ee/data_crossval/fake/f0.jpg) | 97.7% | Likely manipulated |
| [Borderline StyleGAN2 portrait](https://raw.githubusercontent.com/bhunakit/HeadshotClassification/d9c8a26912a5a1f866855801ac319f365855b8ee/data_crossval/fake/f12.jpg) | 58.5% | Inconclusive |

To test review, register a second trusted local account in a private window. In a second terminal run `python3 demo.py --reviewer USERNAME` with that account’s username. Refresh its dashboard, open **Review queue**, claim a case and record the supporting evidence. Reviewers cannot decide their own uploads.

To preview notifications, enable updates and save preferences on the dashboard. Open **Demo inbox**, refresh after a few seconds and confirm the link. Upload the next file. The preview stays local. Add `--gmail` for real delivery with a Google App Password entered privately at the prompt. Live mode uses a separate database and requires a new registration and confirmation.

![The upload page with portrait scoring enabled](docs/portrait-upload.png)

</details>

## Architecture

The [Kaggle notebook](notebooks/VeritasAI_Complete_Training_Kaggle.ipynb) enables a separate CLIP branch. Follow the [unseen generator protocol](docs/KAGGLE_TRAINING_GUIDE.md#clip-and-unseen-generators) or use the [college GPU commands](docs/COLLEGE_GPU.md). Published portrait results cover the earlier B0 pipeline only.

```mermaid
flowchart TD
    U[Signed-in upload] --> D{Django file checks}
    D -->|Detailed image| B[Full scene, faces, FFT, residuals and patches]
    B --> CL[Optional frozen CLIP ViT-B/32 full image]
    CL --> L
    B --> L[Logistic fusion and temperature scaling]
    L -->|Insufficient or conflicting evidence| R
    L -->|Supported decision| S
    D -->|Portrait| I[Largest usable face · RGB 224 × 224]
    D -->|Video| V[Sample frames and track a face]
    D -->|Invalid| X[Reject upload]
    I --> P[Portrait EfficientNet-B0]
    V -->|Native| T[Separate video checkpoint]
    V -->|Experimental| M[Meso4 frame scores]
    M --> R
    P --> C[Apply checkpoint calibration and threshold]
    T --> C
    I -->|No face| N[Report without a score]
    V -->|Insufficient evidence or missing model| N
    C -->|Outside band| A[Likely authentic or likely manipulated]
    C -->|Inside band| R[Inconclusive]
    R --> H[Human review queue]
    A --> S[(Account history)]
    R --> S
    H --> S
    N --> S
    S --> F[Report and PDF]
```

The default demo uses the portrait classifier. The video options load independent weights. The [video pipeline](docs/ml_pipeline.md) studies facial appearance, changes between frames and frequency patterns. Its results are separate from the portrait experiment.

## What changed after fine-tuning?

We trained a linear classifier on frozen ImageNet features, then unfroze the final two encoder stages. Fine-tuning gave **77 more correct predictions** on 1,934 held-out portraits at the fitted binary thresholds.

| Colab run | Accuracy | ROC-AUC | F1 | Sent to review |
| --- | ---: | ---: | ---: | ---: |
| Frozen EfficientNet-B0 | 80.92% | 0.8853 | 0.8147 | 727 |
| Fine-tuned EfficientNet-B0 | **84.90%** | **0.9279** | **0.8543** | **499** |

![Validation curves and confusion matrices for the two portrait models](results/portrait-pilot/20261218-075451-5d7e65/comparison.png)

**What happens at 0.50?** The fine-tuned model estimates the probability of a generated face. Its fitted threshold is 0.4873 with a margin of 0.23 on each side. A score of 0.50 falls inside that band, so the result is *Inconclusive*. With this policy, 1,435 portraits received automatic decisions and 115 of those decisions were wrong. The accuracy column above covers all 1,934 portraits before applying the band.

### Data and limits

The [source collection](https://github.com/bhunakit/HeadshotClassification/tree/d9c8a26912a5a1f866855801ac319f365855b8ee) pairs FFHQ photographs with StyleGAN2 faces. From 6,000 images we excluded 15 near-duplicates and 152 without a usable face. Training used 2,925 portraits, validation used 487 for model selection, and a separate 487 set the calibration and review policy. The remaining 1,934 came from the held-out test folder.

Identity overlap is possible. The experiment matched JPEG compression across classes, while the app processes user uploads in their submitted formats. Performance on phone photos, other generators, face swaps and videos remains a separate question. The score alone cannot prove how an image was made.

[Full results and split counts](results/portrait-pilot/20261218-075451-5d7e65/) · [Training code](ml/portrait_pilot.py) · [Image inference](ml/image.py) · [Review and reporting](docs/PHASE3_ARCHITECTURE.md) · [Developer setup](docs/INSTALL.md) · [Security](docs/SECURITY.md)

---

Bhoomi Bankapur, Sneha Shettar, Soumya Patil and Subham Mishra · Guided by Amit Kachavimath
