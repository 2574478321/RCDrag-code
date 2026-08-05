from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import torch
from PIL import Image

from .config import get_pipeline_spec, model_spec_for_source, resolve_output_root
from .geometry import decode_editor_payload, load_mappings, save_mappings, warp_reference_image
from .model_manager import PipelineManager


def create_run_dir(output_root: str | Path, dataset_dir: str | None = None) -> Path:
    if dataset_dir:
        target = Path(dataset_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        return target
    root = resolve_output_root(output_root)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = root / f"{stamp}-{uuid4().hex[:6]}"
    target.mkdir(parents=True, exist_ok=False)
    return target


def build_preview(
    editor_payload: str | dict,
    output_root: str | Path,
    dataset_dir: str | None = None,
) -> tuple[Image.Image, str, str]:
    image, mappings = decode_editor_payload(editor_payload)
    preview = warp_reference_image(image, mappings)
    run_dir = create_run_dir(output_root, dataset_dir)
    save_mappings(mappings, run_dir)
    image.save(run_dir / "input.png")
    preview.save(run_dir / "reference_preview.png")
    if dataset_dir:
        preview.save(run_dir / "refer_image.png")
    return preview, json.dumps(mappings), str(run_dir)


def run_edit(
    manager: PipelineManager,
    *,
    pipeline_type: str,
    model_id: str,
    control_method: str,
    original_image: Image.Image,
    reference_preview: Image.Image | None,
    mappings_json: str,
    prompt: str,
    guidance_scale: float,
    num_inference_steps: int,
    recover_step: int,
    seed: int,
    ref_shift: bool,
    output_root: str | Path,
    dataset_dir: str | None = None,
    work_dir: str | None = None,
) -> tuple[Image.Image, str]:
    if original_image is None:
        raise ValueError("Upload or select an input image first.")
    mappings = load_mappings(json.loads(mappings_json or "[]"))
    if not mappings:
        raise ValueError("Create at least one valid source-target mapping pair.")

    method = control_method.upper()
    if method not in {"LIC", "RRD"}:
        raise ValueError(f"Unsupported control method: {control_method}")
    if method == "RRD" and reference_preview is None:
        reference_preview = warp_reference_image(original_image, mappings)

    get_pipeline_spec(pipeline_type)
    model_spec = model_spec_for_source(model_id)
    pipeline = manager.get(pipeline_type, model_id)
    generator = torch.Generator(manager.generator_device).manual_seed(int(seed))
    call_kwargs = {
        "image": original_image.convert("RGB"),
        "prompt": prompt or (model_spec.default_prompt if model_spec is not None else "reconstruct the image"),
        "guidance_scale": float(guidance_scale),
        "num_inference_steps": int(num_inference_steps),
        "generator": generator,
        "recover_step": int(recover_step),
        "mappings": mappings if method == "LIC" else None,
        "refer_image": reference_preview if method == "RRD" else None,
        "ref_shift": bool(ref_shift) if method == "LIC" else False,
    }
    if pipeline_type in {"kontext", "klein"}:
        call_kwargs.update(height=original_image.height, width=original_image.width)

    result = pipeline(**call_kwargs).images[0]
    run_dir = Path(work_dir).expanduser() if work_dir else create_run_dir(output_root, dataset_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_mappings(mappings, run_dir)
    original_image.save(run_dir / "input.png")
    if reference_preview is not None:
        reference_preview.save(run_dir / "reference_preview.png")
    result_path = run_dir / "result.png"
    result.save(result_path)
    if dataset_dir:
        result.save(run_dir / "rcdrag.png")
    return result, str(result_path)
