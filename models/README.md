# Local model directory

Place each complete Diffusers model directly under `models/`, or in any nested folder below it. No pipeline-specific subdirectory is required.

```text
models/
├── FLUX.1-Kontext-dev/
│   └── model_index.json
├── FLUX.2-klein-4B/
│   └── model_index.json
└── LongCat-Image-Edit/
    └── model_index.json
```

The applications discover every directory below `models/` that contains `model_index.json` and show all of them in one model selector. The RCDrag pipeline implementation is selected separately in the **Pipeline** field.

You may also enter an absolute or relative local model path outside `models/`, or a Hugging Face model ID, in **Model ID or local path**. Explicit local paths take priority and are loaded with `local_files_only=True`.

Model weights are intentionally excluded from the repository.
