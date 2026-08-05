from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Literal

import gradio as gr
from PIL import Image

from .config import (
    DEFAULT_MODEL_KEY,
    DEFAULT_PIPELINE_KEY,
    MODEL_SPECS,
    PIPELINE_SPECS,
    model_choices,
    model_spec_for_source,
    preferred_model_source,
    resolve_models_root,
)
from .editor import EDITOR_HTML, build_editor_head
from .geometry import decode_editor_payload, image_to_data_url, load_mappings
from .model_manager import PipelineManager
from .runtime import build_preview, run_edit

AppMode = Literal["research", "user"]


def scan_dataset(root: str | Path | None) -> list[tuple[str, str]]:
    """Find DragBench-style samples below ``root`` without assuming a fixed path."""
    if not root:
        return []
    root_path = Path(root).expanduser()
    if not root_path.is_dir():
        return []

    items: list[tuple[str, str]] = []
    for original_path in root_path.rglob("original_image.png"):
        directory = original_path.parent
        label = directory.relative_to(root_path).as_posix()
        items.append((label, str(directory)))
    return sorted(items)


def requested_model_source(
    models_root: str | Path,
    current_value: str | None,
) -> str:
    """Preserve an explicitly entered model ID or local path during rescans.

    This intentionally keeps arbitrary local paths outside ``models/``. Empty
    values fall back to the default model, preferring an exact detected local
    copy when available.
    """
    value = str(current_value or "").strip()
    return value or preferred_model_source(models_root, DEFAULT_MODEL_KEY)


def _load_rgb(path: Path) -> Image.Image | None:
    return Image.open(path).convert("RGB") if path.is_file() else None


def _blocks_kwargs() -> dict[str, str]:
    if "head" in inspect.signature(gr.Blocks).parameters:
        return {"head": build_editor_head()}
    return {}


def _attach_launch_head(demo: gr.Blocks, blocks_kwargs: dict[str, str]) -> None:
    if "head" not in blocks_kwargs and "head" in inspect.signature(demo.launch).parameters:
        demo._rcdrag_head = build_editor_head()  # type: ignore[attr-defined]


def create_demo(
    *,
    mode: AppMode,
    output_root: str | Path,
    device: str,
    cpu_offload: bool,
    dataset_root: str | Path | None = None,
    models_root: str | Path = "models",
) -> gr.Blocks:
    """Create either the research or public-user RCDrag interface."""
    if mode not in {"research", "user"}:
        raise ValueError(f"Unsupported RCDrag app mode: {mode}")

    research_mode = mode == "research"
    models_root_path = resolve_models_root(models_root)
    manager = PipelineManager(
        device=device,
        cpu_offload=cpu_offload,
        models_root=models_root_path,
    )
    dataset_lookup = dict(scan_dataset(dataset_root)) if research_mode else {}

    def refresh_dataset_choices():
        nonlocal dataset_lookup
        dataset_lookup = dict(scan_dataset(dataset_root))
        return gr.Dropdown(choices=list(dataset_lookup), value=None)

    def load_dataset_selection(selection: str):
        if not selection or selection not in dataset_lookup:
            return None, None, "", "", None, None, "", "", ""
        directory = Path(dataset_lookup[selection])
        original = _load_rgb(directory / "original_image.png")
        drag_visualization = _load_rgb(directory / "user_drag_i4p.png")
        preview = _load_rgb(directory / "reference_preview.png") or _load_rgb(directory / "refer_image.png")
        result = _load_rgb(directory / "result.png") or _load_rgb(directory / "rcdrag.png")
        mappings = load_mappings(directory)
        mappings_json = json.dumps(mappings)
        return (
            original,
            drag_visualization,
            image_to_data_url(original),
            str(directory),
            preview,
            result,
            mappings_json,
            mappings_json,
            str(directory),
        )

    def load_research_upload(image: Image.Image | None):
        if image is None:
            return None, None, "", "", None, None, "", "", ""
        image = image.convert("RGB")
        return image, None, image_to_data_url(image), "", None, None, "", "", ""

    def load_user_upload(image: Image.Image | None):
        if image is None:
            return None, "", None, None, "", "", "", ""
        image = image.convert("RGB")
        return image, image_to_data_url(image), None, None, "", "", "", ""

    def preview_callback(payload: str, selected_dir_value: str):
        preview, mappings_json, work_dir_value = build_preview(
            payload,
            output_root,
            dataset_dir=selected_dir_value or None,
        )
        return (
            preview,
            mappings_json,
            work_dir_value,
            f"Preview and mappings saved to `{work_dir_value}`.",
        )

    def inference_callback(
        pipeline_type_value: str,
        model_id_value: str,
        method_value: str,
        original: Image.Image | None,
        editor_payload_value: str,
        preview: Image.Image | None,
        mappings_json_value: str,
        prompt_value: str,
        guidance_value: float,
        steps_value: int,
        recover_value: int,
        seed_value: int,
        ref_shift_value: bool,
        selected_dir_value: str,
        work_dir_value: str,
    ):
        if editor_payload_value:
            original, _ = decode_editor_payload(editor_payload_value)
        result, result_path_value = run_edit(
            manager,
            pipeline_type=pipeline_type_value,
            model_id=model_id_value,
            control_method=method_value,
            original_image=original,
            reference_preview=preview,
            mappings_json=mappings_json_value,
            prompt=prompt_value,
            guidance_scale=guidance_value,
            num_inference_steps=steps_value,
            recover_step=recover_value,
            seed=seed_value,
            ref_shift=ref_shift_value,
            output_root=output_root,
            dataset_dir=selected_dir_value or None,
            work_dir=work_dir_value or None,
        )
        return result, result_path_value, f"Inference complete. Result saved to `{result_path_value}`."

    def model_source_defaults(
        model_source_value: str,
        steps_value: int,
        recover_value: int,
        guidance_value: float,
        prompt_value: str,
    ):
        spec = model_spec_for_source(model_source_value)
        if spec is None:
            return steps_value, recover_value, guidance_value, prompt_value
        return (
            spec.default_steps,
            spec.default_recover_step,
            spec.default_guidance,
            spec.default_prompt,
        )

    def refresh_model_choices(current_value: str):
        choices = model_choices(models_root_path)
        value = requested_model_source(models_root_path, current_value)
        return (
            gr.Dropdown(choices=choices, value=value, allow_custom_value=True),
            f"Local model scan complete: `{models_root_path}`. Custom paths are preserved.",
        )

    def method_defaults(selected_method: str):
        is_lic = selected_method.upper() == "LIC"
        return gr.Checkbox(value=False, interactive=is_lic)

    default_pipeline_key = DEFAULT_PIPELINE_KEY
    default_model_key = DEFAULT_MODEL_KEY
    default_spec = MODEL_SPECS[default_model_key]
    blocks_kwargs = _blocks_kwargs()
    with gr.Blocks(**blocks_kwargs) as demo:
        if research_mode:
            gr.Markdown("# RCDrag Research Interface")
            gr.Markdown(
                "Browse DragBench-style datasets or upload an image. Dataset paths are supplied at launch, "
                "and no machine-specific path is embedded in the source code."
            )
        else:
            gr.Markdown("# RCDrag User Interface")
            gr.Markdown(
                "Upload an image, define source-target regions, preview the transformation, and run RCDrag. "
                "Each edit is saved in an isolated local output directory."
            )

        if research_mode:
            with gr.Row():
                dataset_select = gr.Dropdown(
                    label="DragBench item",
                    choices=list(dataset_lookup),
                    interactive=True,
                )
                refresh_button = gr.Button("Refresh dataset")
                upload_image = gr.Image(label="Upload external image", type="pil")
            with gr.Row():
                original_image = gr.Image(label="Input image", type="pil")
                drag_view = gr.Image(label="Dataset drag annotation (optional)", type="pil")
            selected_dir = gr.Textbox(label="Dataset directory", interactive=False)
        else:
            upload_image = gr.Image(label="Upload image", type="pil")
            original_image = gr.State()
            selected_dir = gr.State("")

        work_dir = gr.Textbox(label="Current save directory", interactive=False)

        with gr.Row():
            with gr.Column(scale=2):
                gr.HTML(EDITOR_HTML)
                editor_payload = gr.Textbox(elem_id="fabric-data", visible=True)
                source_input = gr.Textbox(elem_id="fabric-source", visible=True)
                mappings_input = gr.Textbox(elem_id="fabric-mappings", visible=True)
                preview_button = gr.Button("Generate preview and save", variant="primary")
            with gr.Column(scale=1):
                reference_preview = gr.Image(
                    label="Structural preview / RRD reference",
                    type="pil",
                    elem_id="drag-output",
                )
                mappings_json = gr.Textbox(label="Mapping JSON", lines=6)

        gr.Markdown(
            f"Local model directory: `{models_root_path}`. "
            "Every folder containing `model_index.json` appears in one shared selector. "
            "Pipeline type and model source are selected independently, and you may also enter "
            "any local path outside this directory or any Hugging Face model ID."
        )
        with gr.Row():
            pipeline_type = gr.Dropdown(
                label="Pipeline",
                choices=[(spec.label, key) for key, spec in PIPELINE_SPECS.items()],
                value=default_pipeline_key,
                info="Choose the RCDrag pipeline implementation independently from the model source.",
            )
            model_id = gr.Dropdown(
                label="Model ID or local path",
                choices=model_choices(models_root_path),
                value=preferred_model_source(models_root_path, default_model_key),
                allow_custom_value=True,
                info=(
                    "Select a detected model or enter a Hugging Face ID, absolute local path, "
                    "or relative local path. An explicitly entered local path takes priority."
                ),
            )
            refresh_models_button = gr.Button("Refresh local models")
            method = gr.Radio(label="RCDrag method", choices=["LIC", "RRD"], value="LIC")
            ref_shift = gr.Checkbox(
                label="Reference-side index shift",
                value=False,
                info=(
                    "Enabled: reference-side index shift, equivalent to move mode. "
                    "Disabled: target-side index shift, equivalent to copy mode."
                ),
            )

        with gr.Row():
            prompt = gr.Textbox(label="Prompt", value=default_spec.default_prompt)
            guidance = gr.Slider(
                0.0,
                10.0,
                value=default_spec.default_guidance,
                step=0.1,
                label="Guidance",
            )
            steps = gr.Slider(
                1,
                100,
                value=default_spec.default_steps,
                step=1,
                label="Inference steps",
            )
            recover = gr.Slider(
                0,
                100,
                value=default_spec.default_recover_step,
                step=1,
                label="Recovery step",
            )
            seed = gr.Number(value=0, precision=0, label="Seed")

        inference_button = gr.Button("Run RCDrag inference", variant="primary")
        final_output = gr.Image(label="Edited result", type="pil", elem_id="final-output")
        result_path = gr.Textbox(label="Result file", interactive=False)
        status = gr.Markdown()

        if research_mode:
            dataset_select.change(
                load_dataset_selection,
                inputs=dataset_select,
                outputs=[
                    original_image,
                    drag_view,
                    source_input,
                    selected_dir,
                    reference_preview,
                    final_output,
                    mappings_input,
                    mappings_json,
                    work_dir,
                ],
            )
            upload_image.change(
                load_research_upload,
                inputs=upload_image,
                outputs=[
                    original_image,
                    drag_view,
                    source_input,
                    selected_dir,
                    reference_preview,
                    final_output,
                    mappings_input,
                    mappings_json,
                    work_dir,
                ],
            )
            refresh_button.click(refresh_dataset_choices, outputs=dataset_select)
        else:
            upload_image.change(
                load_user_upload,
                inputs=upload_image,
                outputs=[
                    original_image,
                    source_input,
                    reference_preview,
                    final_output,
                    mappings_input,
                    mappings_json,
                    selected_dir,
                    work_dir,
                ],
            )

        preview_button.click(
            preview_callback,
            inputs=[editor_payload, selected_dir],
            outputs=[reference_preview, mappings_json, work_dir, status],
        )
        model_id.change(
            model_source_defaults,
            inputs=[model_id, steps, recover, guidance, prompt],
            outputs=[steps, recover, guidance, prompt],
        )
        refresh_models_button.click(
            refresh_model_choices,
            inputs=model_id,
            outputs=[model_id, status],
        )
        method.change(method_defaults, inputs=method, outputs=ref_shift)
        inference_button.click(
            inference_callback,
            inputs=[
                pipeline_type,
                model_id,
                method,
                original_image,
                editor_payload,
                reference_preview,
                mappings_json,
                prompt,
                guidance,
                steps,
                recover,
                seed,
                ref_shift,
                selected_dir,
                work_dir,
            ],
            outputs=[final_output, result_path, status],
            concurrency_limit=1,
        )

    _attach_launch_head(demo, blocks_kwargs)
    return demo
