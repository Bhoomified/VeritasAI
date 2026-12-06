| Backbone | Params (M) | GMACs/video | Mean ms | p95 ms | MAC reduction |
|---|---|---|---|---|---|
| mobilenet_v3_small | 0.93 | 0.88 | 36.7 | 40.1 | 77.0× |
| mobilenet_v3_large | 2.97 | 3.43 | 103.7 | 118.9 | 19.8× |
| shufflenet_v2_x1_0 | 1.25 | 2.30 | 45.9 | 57.6 | 29.4× |
| efficientnet_b0 | 4.01 | 6.15 | 179.4 | 195.3 | 11.0× |
| efficientnet_b4 | 17.55 | 24.03 | 543.0 | 579.0 | 2.8× |
| resnext50_32x4d | 22.98 | 67.65 | 511.3 | 615.9 | 1.0× |

| Detector | Params (M) | GMACs/video | Mean ms | p95 ms |
|---|---|---|---|---|
| ResNeXt50-BiLSTM (Phase-1 baseline) | 29.28 | 67.65 | 702.2 | 753.9 |
| EfficientNet-B0 + GRU (Approach B) | 4.25 | 6.16 | 198.2 | 211.0 |
| EfficientNet-B0 tri-stream gated fusion (Approach C) | 4.61 | 6.16 | 192.0 | 207.7 |
| MobileNetV3-Large tri-stream gated fusion (Approach C, light) | 3.49 | 3.43 | 101.4 | 115.9 |

Measured on Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads, PyTorch 2.15.0+cu132, 16 frames at 224 px.
