# Phase 3 baseline at 481868b

The authenticated video flow already has private storage, quotas, asynchronous stages,
cancellation, deletion and owner checks. A magic header alone can pass validation
without a decodable video. The application has no image classifier, case queue,
verified delivery outbox, run ledger or downloadable report. No Astra or GPT client,
model ID, credentials contract, pricing or tool interface appears in the Python sources.

The registry reads experiment summaries separately from deployment. No active checkpoint,
training data or face strips are present here. No scores can be reproduced from the CSV
alone. The default OpenCV 5 build also lacks the Haar fallback when YuNet is unreachable.
Use OpenCV 4 for offline development. Never substitute Haar for a YuNet-trained model.

Playwright captured the authenticated desktop baseline before edits at 1280×720.
SHA-256 hashes follow for the full-page PNGs.

~~~text
5e8800b898a5bef3a54a03bcec14dcb438753b771b53f6138f0d1af97ae486d7  dashboard.png
fc3cf74c07ddfa8980d0558f292374526fe840ed7c23620d0422972284de488c  history.png
0ab9fb9bd7adb1b86f422c5f1171d628e8e605b042c55b9e1fad34d56cc5c3c9  home.png
feb78fd9ad5eb986a63b9dfb02bada126e341d2ebd33621db0e50ca306a59e78  research.png
d2e875d71d0629788f1d7a75016a86e07e35aa2cd6a9fe3730dccf391ed5d506  upload.png
~~~
