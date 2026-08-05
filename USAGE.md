# RCDrag usage guide

## 1. Install

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

`diffusers>=0.37.0` is required.

## 2. Pipeline and model selection

The two selectors are independent:

- **Pipeline** chooses one implementation: `kontext`, `klein`, or `longcat`.
- **Model ID or local path** chooses the actual model source.

The application does not infer or restrict the pipeline from the selected model. Choose a compatible pair yourself.

Known model sources provide recommended defaults:

| Model | Default model ID | Steps | Recovery | Guidance |
|---|---|---:|---:|---:|
| FLUX.1-Kontext | `black-forest-labs/FLUX.1-Kontext-dev` | 28 | 10 | 2.5 |
| FLUX.2-Klein-9B | `black-forest-labs/FLUX.2-klein-9B` | 4 | 1 | 1.0 |
| FLUX.2-Klein-4B | `black-forest-labs/FLUX.2-klein-4B` | 4 | 1 | 1.0 |
| FLUX.2-Klein-Base-9B | `black-forest-labs/FLUX.2-klein-base-9B` | 28 | 10 | 4.0 |
| FLUX.2-Klein-Base-4B | `black-forest-labs/FLUX.2-klein-base-4B` | 28 | 10 | 4.0 |
| LongCat-Image-Edit | `meituan-longcat/LongCat-Image-Edit` | 28 | 10 | 4.5 |

Selecting a recognized model source updates these settings. Selecting a custom model keeps the current values so they can be configured manually.

The default prompt is `reconstruct the image`, and the default seed is `0`.

## 3. Prepare local models

Place complete Diffusers model directories directly below `models/`, or anywhere nested below it:

```text
models/
├── FLUX.1-Kontext-dev/
│   └── model_index.json
├── FLUX.2-klein-9B/
│   └── model_index.json
├── FLUX.2-klein-base-4B/
│   └── model_index.json
└── LongCat-Image-Edit/
    └── model_index.json
```

No pipeline-specific subdirectories are needed. The scanner lists every folder containing `model_index.json` in one shared model dropdown.

The same field also accepts paths outside `models/` and Hub IDs:

```text
/data/checkpoints/FLUX.2-klein-4B
../shared_models/FLUX.2-klein-base-9B
black-forest-labs/FLUX.2-klein-4B
```

Resolution priority is:

1. an explicitly entered existing absolute or relative local directory;
2. a matching relative directory under `models/`;
3. the value as a Hugging Face model ID.

Explicit custom paths are preserved when **Refresh local models** is clicked. Local paths are loaded with `local_files_only=True`.

## 4. Launch an interface

Research interface:

```bash
python drag_mask_app_research.py \
  --dataset-root /path/to/DragBench \
  --models-dir models \
  --output-dir outputs \
  --device auto \
  --server-port 7860
```

User interface:

```bash
python drag_mask_app_user.py \
  --models-dir models \
  --output-dir outputs \
  --device auto \
  --server-port 7860
```

Shared options:

```text
--models-dir PATH       Shared local model root; default: models
--output-dir PATH       Output root; default: outputs
--device DEVICE         auto, cuda, cuda:1, mps, or cpu
--no-cpu-offload        Keep the selected pipeline on the target device
--server-name HOST      Default: 0.0.0.0
--server-port PORT      Default: 7860
--share                 Enable a Gradio share link
```

## 5. Editing workflow

1. Select a dataset item in research mode or upload an image.
2. Move, resize, or rotate the solid source box and dashed target box.
3. Add more mapping pairs when required.
4. Click **Generate preview and save**.
5. Select the compatible **Pipeline** implementation.
6. Select a detected local model, enter another local path, or enter a Hugging Face model ID.
7. Choose `LIC` or `RRD`.
8. For LIC, leave **Reference-side index shift**  for target-side shifting (**copy mode**), or enable it for reference-side shifting (**move mode**).
9. Review or manually edit steps, recovery step, guidance, and prompt. The initial prompt is `reconstruct the image`, the seed is `0`, and recognized models use their official recommended guidance values.
10. Click **Run RCDrag inference**.

`recover_step=0` restores the original correspondence before the first denoising iteration. A value equal to or greater than the total inference steps keeps transformed correspondence throughout sampling.

## 6. Command-line inference

Run the three bundled demos directly:

```bash
python examples/run_rcdrag.py --demo lion
python examples/run_rcdrag.py --demo light
python examples/run_rcdrag.py --demo boy
```

The bundled demos use the default Kontext pipeline and model unless overridden. For example, run the `lion` sample with reference-side index shifting (move mode):

```bash
python examples/run_rcdrag.py \
  --demo lion \
  --pipeline kontext \
  --method LIC \
  --ref-shift
```

Run a custom image and mapping file:

```bash
python examples/run_rcdrag.py \
  --image input.png \
  --mappings mappings.json \
  --pipeline kontext \
  --method LIC
```

Klein pipeline with a local model outside `models/`:

```bash
python examples/run_rcdrag.py \
  --demo light \
  --pipeline klein \
  --model-id /data/checkpoints/FLUX.2-klein-4B \
  --method LIC \
  --ref-shift
```

LongCat pipeline with a Hub model:

```bash
python examples/run_rcdrag.py \
  --demo boy \
  --pipeline longcat \
  --model-id meituan-longcat/LongCat-Image-Edit \
  --method RRD
```

The legacy `.pkl` mappings bundled with these trusted examples are loaded locally. Do not load pickle files obtained from untrusted sources.

## 7. Environment variables

```text
RCDRAG_DATASET_ROOT=/path/to/DragBench
RCDRAG_MODELS_DIR=models
RCDRAG_OUTPUT_DIR=outputs
RCDRAG_DEVICE=auto
RCDRAG_KONTEXT_MODEL=black-forest-labs/FLUX.1-Kontext-dev
RCDRAG_KLEIN_MODEL=black-forest-labs/FLUX.2-klein-9B
RCDRAG_KLEIN_9B_MODEL=black-forest-labs/FLUX.2-klein-9B
RCDRAG_KLEIN_4B_MODEL=black-forest-labs/FLUX.2-klein-4B
RCDRAG_KLEIN_BASE_9B_MODEL=black-forest-labs/FLUX.2-klein-base-9B
RCDRAG_KLEIN_BASE_4B_MODEL=black-forest-labs/FLUX.2-klein-base-4B
RCDRAG_LONGCAT_MODEL=meituan-longcat/LongCat-Image-Edit
```

Each model variable may contain a Hub ID or a local directory, including one outside `models/`.

## 8. Troubleshooting

**CUDA out of memory:** keep CPU offload enabled, use a smaller compatible model, reduce concurrent use, or select another GPU with `--device cuda:1`.

**Local model is not listed:** verify that the model is anywhere below `models/` and that its root contains `model_index.json`, then click **Refresh local models**.

**External local path is replaced:** enter the path directly in **Model ID or local path**. Refreshing preserves any non-empty custom value.

**Local model path is rejected:** pass the complete Diffusers pipeline directory, not a single `.safetensors` file.

**Pipeline/model mismatch:** select the RCDrag pipeline implementation compatible with the model architecture. The application intentionally does not force this mapping.

**Editor area is blank:** the browser must be able to load Fabric.js from jsDelivr. Model inference itself does not depend on Fabric.js.

**Model access denied:** accept the repository terms and authenticate with `huggingface-cli login`.
