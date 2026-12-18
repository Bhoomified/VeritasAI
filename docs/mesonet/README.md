# Experimental video screen

Afchar et al., *MesoNet: a Compact Facial Video Forgery Detection Network*, WIFS 2018. [Paper](https://arxiv.org/abs/1809.00888) · [source, sample images and original Keras model](https://github.com/DariusAf/MesoNet/tree/2144d56a30e48cdcac1976ff13a1c5cdc86376c6). See LICENSE and NOTICE for attribution.

The PyTorch inference port in ml/meso.py verifies the pinned Meso4_DF HDF5 file before parsing. It transposes Keras kernels and flatten order, uses the saved batch statistics, disables dropout and reverses the original real-class sigmoid. We use Haar tracking and average only usable RGB face crops. The original alignment, training protocol and video dataset differ. A mean raw score is descriptive. Every scored video goes to review until an independently calibrated video checkpoint is installed. No accuracy claim transfers from the paper.

This screen cannot verify full synthetic scenes, audio or temporal consistency. It is distinct from the native video models. Never use an image model or an example-only checkpoint as a video release.
