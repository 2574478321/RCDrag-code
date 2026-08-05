# RCDrag

RCDrag is a training-free and optimization-free framework for drag-based image editing with reference-conditioned diffusion models. This repository provides one shared implementation and two Gradio entry points:

- `drag_mask_app_research.py`: research interface with optional DragBench-style dataset browsing.
- `drag_mask_app_user.py`: upload-only interface for public demos and ordinary users.

The custom pipeline implementations are:

- `RCdrag_kontext_pipeline.py` — FLUX.1-Kontext-style pipeline.
- `RCdrag_klein_pipeline.py` — FLUX.2-Klein 4B/9B and Base 4B/9B pipeline.
- `RCdrag_longcat_pipeline.py` — LongCat-Image-Edit pipeline.

The Gradio interface deliberately separates **Pipeline** from **Model ID or local path**. The pipeline selector chooses the Python pipeline class; the model selector independently chooses a detected local Diffusers directory, an arbitrary local path, or a Hugging Face model ID.

RCDrag exposes two control methods:

- **LIC**: positional correspondence control. `ref_shift=False` uses target-side index shifting and corresponds to **copy mode**; `ref_shift=True` uses reference-side index shifting and corresponds to **move mode**.
- **RRD**: explicit reference transformation during early denoising followed by restoration at `recover_step`.

## Installation

Python 3.10–3.12 is recommended.

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

The package requires `diffusers>=0.37.0`. Install the CUDA-compatible PyTorch build for your machine before installing the remaining dependencies when necessary.

Some online model repositories require accepting their license and authenticating with Hugging Face:

```bash
huggingface-cli login
```

## Built-in model choices and defaults

These entries are included in the shared model selector. They do not lock or automatically determine the selected pipeline.

| Model | Default model ID | Steps | Recovery | Guidance |
|---|---|---:|---:|---:|
| FLUX.1-Kontext | `black-forest-labs/FLUX.1-Kontext-dev` | 28 | 10 | 2.5 |
| FLUX.2-Klein-9B | `black-forest-labs/FLUX.2-klein-9B` | 4 | 1 | 1.0 |
| FLUX.2-Klein-4B | `black-forest-labs/FLUX.2-klein-4B` | 4 | 1 | 1.0 |
| FLUX.2-Klein-Base-9B | `black-forest-labs/FLUX.2-klein-base-9B` | 28 | 10 | 4.0 |
| FLUX.2-Klein-Base-4B | `black-forest-labs/FLUX.2-klein-base-4B` | 28 | 10 | 4.0 |
| LongCat-Image-Edit | `meituan-longcat/LongCat-Image-Edit` | 28 | 10 | 4.5 |

Selecting a recognized model updates its recommended inference settings. Changing the pipeline does not change the selected model.

## Bundled command-line demos

Three examples are included under `demo/` and can be run without using Gradio:

```bash
python examples/run_rcdrag.py --demo lion
python examples/run_rcdrag.py --demo light
python examples/run_rcdrag.py --demo boy
```

Each demo contains `original_image.png` and `meta_data_rcdrag.json`. You may still select a different pipeline, model, LIC mode, or inference settings through the normal command-line options.

## Local models

Place complete Diffusers model folders directly under `models/`. Each selectable folder only needs to contain `model_index.json`:

```text
models/
├── FLUX.1-Kontext-dev/
│   └── model_index.json
├── FLUX.2-klein-4B/
│   └── model_index.json
├── FLUX.2-klein-base-9B/
│   └── model_index.json
└── LongCat-Image-Edit/
    └── model_index.json
```

Nested folders are also scanned. No `models/kontext`, `models/klein`, or `models/longcat` classification is required.

The model selector accepts:

- any detected directory under `models/` containing `model_index.json`;
- any absolute local directory;
- any relative local directory;
- any Hugging Face model ID.

An explicitly entered local path takes priority and is preserved when the model list is refreshed. Local models are loaded with `local_files_only=True`.

## Launch

Research interface:

```bash
python drag_mask_app_research.py \
  --dataset-root /path/to/DragBench \
  --models-dir models \
  --output-dir outputs \
  --device auto
```

User interface:

```bash
python drag_mask_app_user.py \
  --models-dir models \
  --output-dir outputs \
  --device auto
```

After installation:

```bash
rcdrag-research --dataset-root /path/to/DragBench
rcdrag-user
```

See [USAGE.md](USAGE.md) for model selection, local paths, CLI inference, and the complete editing workflow.

## Saving behavior

Upload-based runs are saved as:

```text
outputs/YYYYMMDD-HHMMSS-xxxxxx/
├── input.png
├── mappings.json
├── reference_preview.png
└── result.png
```

Research mode can write into the selected dataset sample and additionally maintains `refer_image.png` and `rcdrag.png` for compatibility.

## Development checks

```bash
python -m pytest
ruff check .
python -m compileall .
python -m build
```

Only one large pipeline/model pair is kept resident. Changing either the pipeline type or model source unloads the previous pair before loading the new one.

## Security and data handling

- User-mode files are written only under the configured output directory.
- Research mode can read trusted legacy pickle metadata; never open untrusted pickle files.
- Enable Gradio `--share` only when external access is intended.
- Do not commit model weights, access tokens, private datasets, or generated sensitive data.

## License

The source code is released under Apache-2.0. Third-party model weights, datasets, and libraries retain their original licenses and usage restrictions.
