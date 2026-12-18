# Image evidence architecture on version3/bhoomi

```mermaid
flowchart TD
 A[Validated upload] --> B[Offline provenance]
 A --> C[Oriented sanitised copy]
 C --> D[Whole frame and faces]
 C --> E[Spectrum and residual tiles]
 D --> F[Standardised linear heads]
 E --> F
 F --> G[Logistic stack and temperature]
 B --> H[Review policy]
 G --> H
 H --> I[Private report and reviewer]
```

Image scoring is opt-in via VERITAS_MODEL_DIR. The registry loads a checked release keyed by resolved path and checksum file. The orchestrator records real progress and reuses existing state values. Class details live in the JSON snapshot. Scores stay separate from the old binary probability field. Video inference and legacy portrait weights remain independent. Only original tag presence and a coarse verification status survive metadata inspection. The whole-image route does not require a face. A missing required runtime face capability forces review when detected. The browser polls existing record stages and renders the stored result. PDF and JSON downloads use owner checks.

On-demand views use only the retained sanitized image. The whole-image CAM also checks the active configuration identifier. No visual overlay is stored after a request. The saved report retains non-image measures and face coordinates. The largest-face baseline can run separately or alongside v3. A second score never overwrites the stack. SMTP mode uses a separate database. The experimental video model is a distinct frame classifier and sends scored clips to manual review.
