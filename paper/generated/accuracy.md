| Approach | Backbone | Head | Train data | Val AUC | Test AUC | Test EER | Test ECE | Coverage | Cross AUC | GMACs |
|---|---|---|---|---|---|---|---|---|---|---|
| A | efficientnet_b0 | frame_prob | wilddeepfake_efficientnet_b0 | 0.8068 | 0.8055±0.0070 | 0.2668±0.0098 | 0.1227±0.0026 | 0.0955 | -- | 6.15 |
| A | efficientnet_b0 | frame_logit | wilddeepfake_efficientnet_b0 | 0.8114 | 0.7987±0.0036 | 0.2808±0.0050 | 0.1218±0.0072 | 0.134 | -- | 6.15 |
| B | efficientnet_b0 | gru | wilddeepfake_efficientnet_b0 | 0.8355 | 0.7693±0.0306 | 0.2973±0.0296 | 0.1317±0.0248 | 0.1613 | -- | 6.16 |
| C | efficientnet_b0 | fusion-amf-gated-md0.2-aux0.3-signed | wilddeepfake_efficientnet_b0 | 0.8422 | 0.7758±0.0038 | 0.2899±0.0169 | 0.1170±0.0063 | 0.3958 | -- | 6.16 |
| B | resnext50_32x4d | lstm [phase1_baseline] | wilddeepfake_resnext50_32x4d | 0.8054 | 0.7167±0.0151 | 0.3424±0.0136 | 0.0826±0.0030 | 0.2581 | -- | 67.66 |
| C | efficientnet_b0 | fusion-a-gated-md0.2-aux0.3-signed | wilddeepfake_efficientnet_b0 | 0.8401 | 0.7695±0.0063 | 0.2961±0.0048 | 0.0981±0.0211 | 0.129 | -- | -- |
| C | efficientnet_b0 | fusion-m-gated-md0.2-aux0.3-signed | wilddeepfake_efficientnet_b0 | 0.8086 | 0.7240±0.0116 | 0.3404±0.0142 | 0.1067±0.0043 | 0.3002 | -- | -- |
| C | efficientnet_b0 | fusion-f-gated-md0.2-aux0.3-signed | wilddeepfake_efficientnet_b0 | 0.6126 | 0.5719±0.0030 | 0.4454±0.0096 | 0.0534±0.0109 | 0.0558 | -- | -- |
| C | efficientnet_b0 | fusion-am-gated-md0.2-aux0.3-signed | wilddeepfake_efficientnet_b0 | 0.8422 | 0.7926±0.0103 | 0.2676±0.0108 | 0.1316±0.0132 | 0.1749 | -- | -- |
| C | efficientnet_b0 | fusion-af-gated-md0.2-aux0.3-signed | wilddeepfake_efficientnet_b0 | 0.8404 | 0.7803±0.0123 | 0.2982±0.0156 | 0.1122±0.0116 | 0.2159 | -- | -- |
| C | efficientnet_b0 | fusion-mf-gated-md0.2-aux0.3-signed | wilddeepfake_efficientnet_b0 | 0.8139 | 0.7768±0.0160 | 0.2820±0.0136 | 0.1146±0.0040 | 0.1514 | -- | -- |
| C | efficientnet_b0 | fusion-amf-concat-md0.2-aux0.3-signed | wilddeepfake_efficientnet_b0 | 0.8388 | 0.7919±0.0073 | 0.2920±0.0050 | 0.1296±0.0131 | 0.3325 | -- | -- |
| C | efficientnet_b0 | fusion-amf-equal-md0.2-aux0.3-signed | wilddeepfake_efficientnet_b0 | 0.8428 | 0.7995±0.0175 | 0.2663±0.0127 | 0.1170±0.0100 | 0.1911 | -- | -- |
| C | efficientnet_b0 | fusion-amf-learned-md0.2-aux0.3-signed | wilddeepfake_efficientnet_b0 | 0.8453 | 0.7944±0.0190 | 0.2713±0.0153 | 0.1271±0.0048 | 0.2829 | -- | -- |
| C | efficientnet_b0 | fusion-amf-gated-md0.0-aux0.3-signed [nomoddrop] | wilddeepfake_efficientnet_b0 | 0.8322 | 0.7520±0.0310 | 0.3110±0.0242 | 0.1131±0.0186 | 0.1402 | -- | -- |
| C | efficientnet_b0 | fusion-amf-gated-md0.2-aux0.0-signed [noaux] | wilddeepfake_efficientnet_b0 | 0.8393 | 0.7741±0.0174 | 0.2866±0.0188 | 0.1172±0.0045 | 0.1675 | -- | -- |
| C | efficientnet_b0 | fusion-amf-gated-md0.2-aux0.3-signed [8 frames] | wilddeepfake_efficientnet_b0 | 0.8161 | 0.7648±0.0214 | 0.2990±0.0221 | 0.1060±0.0088 | 0.2804 | -- | -- |
| C | efficientnet_b0 | fusion-amf-gated-md0.2-aux0.3-signed [tempscale] | wilddeepfake_efficientnet_b0 | 0.8422 | 0.7758±0.0038 | 0.2899±0.0169 | 0.0854±0.0432 | 0.3685 | -- | -- |
| A | efficientnet_b0 | frame_prob [cv-A] | wilddeepfake_efficientnet_b0 | 0.8021 | 0.8064±0.0012 | 0.2659±0.0006 | 0.1215±0.0009 | 0.0757 | -- | 6.15 |
| B | efficientnet_b0 | gru [cv-B] | wilddeepfake_efficientnet_b0 | 0.8285 | 0.7921±0.0052 | 0.2759±0.0061 | 0.0975±0.0097 | 0.2047 | -- | 6.15 |
| C | efficientnet_b0 | fusion-amf-gated-md0.2-aux0.3-signed [cv-C] | wilddeepfake_efficientnet_b0 | 0.8272 | 0.7894±0.0154 | 0.2783±0.0162 | 0.1132±0.0033 | 0.2109 | -- | 6.16 |
