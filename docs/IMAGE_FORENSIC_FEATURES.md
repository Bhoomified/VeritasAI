# Reading the evidence

Every image is resized to 224 square and JPEG-normalised at quality 90 for visual analysis. This reduces some codec variation without reversing earlier compression. The web app re-encodes uploads before this step. Evaluate this difference on target media before release.

* EfficientNet-B0 produces 1,280 features for the full frame. Up to four Haar frontal crops share the encoder. Their mean feeds a separate head when enough faces exist. Averaging can hide one unusual face.
* A Hann window suppresses edge discontinuities before FFT. Radial log magnitudes, bands, entropy, direction, slope and peaks describe texture. DCT statistics describe spatial frequency coefficients. Regular textures and codecs can create similar patterns.
* Subtracting a Gaussian blur exposes high-pass residuals. Dispersion, upper tail, adjacent products and Laplacian variance describe texture and noise. This is not sensor identification.
* A 2×2 and 3×3 grid pools local statistics by mean, spread and maxima. The displayed nine residual values correspond to the finer grid. Fine-grained regions can be missed. No segmentation mask is inferred.
* Sharpness below 12 or minimum side below 96 triggers a conservative experimental review rule. These cutoffs require domain validation.
* EXIF and XMP presence have zero classifier weight. Optional C2PA distinguishes trusted supported creation or composite actions, valid but untrusted, invalid, absent and unverified results. A trusted assertion conflicting with a multiclass decision triggers review. A signature concerns an assertion, not truth. Unsupported actions, unavailable verification and stripped metadata do not establish origin. Signed sample validation remains pending.
