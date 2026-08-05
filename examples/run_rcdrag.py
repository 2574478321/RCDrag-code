from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from rcdrag.config import (
    DEFAULT_MODEL_KEY,
    DEFAULT_PIPELINE_KEY,
    PIPELINE_SPECS,
    get_model_spec,
    model_spec_for_source,
    preferred_model_source,
)
from rcdrag.geometry import load_mappings, warp_reference_image
from rcdrag.model_manager import PipelineManager
from rcdrag.runtime import run_edit

DEMO_NAMES = ("lion", "light", "boy")
DEMO_ROOT = PROJECT_ROOT / "demo"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RCDrag without Gradio.")
    parser.add_argument(
        "--demo",
        choices=DEMO_NAMES,
        help="Run one bundled command-line demo: lion, light, or boy.",
    )
    parser.add_argument("--image", help="Input image path for a custom run.")
    parser.add_argument(
        "--mappings",
        help="JSON/pickle mapping file or directory for a custom run.",
    )
    parser.add_argument(
        "--pipeline",
        choices=PIPELINE_SPECS,
        default=DEFAULT_PIPELINE_KEY,
        help="RCDrag pipeline implementation, selected independently from the model source.",
    )
    parser.add_argument(
        "--model-id",
        help="Hugging Face model ID or local Diffusers pipeline path. Defaults to FLUX.1-Kontext.",
    )
    parser.add_argument("--method", choices=["LIC", "RRD"], default="LIC")
    parser.add_argument("--ref-shift", action="store_true")
    parser.add_argument("--prompt")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--recover-step", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-cpu-offload", action="store_true")
    args = parser.parse_args()

    if args.demo:
        if args.image or args.mappings:
            parser.error("--demo cannot be combined with --image or --mappings.")
    elif not (args.image and args.mappings):
        parser.error("Provide --demo, or provide both --image and --mappings.")

    return args


def resolve_inputs(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.demo:
        demo_dir = DEMO_ROOT / args.demo
        image_path = demo_dir / "original_image.png"
        mappings_path = demo_dir / "meta_data_rcdrag.pkl"
    else:
        image_path = Path(args.image).expanduser()
        mappings_path = Path(args.mappings).expanduser()

    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not mappings_path.exists():
        raise FileNotFoundError(f"Mapping input not found: {mappings_path}")
    return image_path, mappings_path


def main() -> None:
    args = parse_args()
    image_path, mappings_path = resolve_inputs(args)

    default_spec = get_model_spec(DEFAULT_MODEL_KEY)
    model_id = args.model_id or preferred_model_source(args.models_dir, DEFAULT_MODEL_KEY)
    selected_spec = model_spec_for_source(model_id) or default_spec

    image = Image.open(image_path).convert("RGB")
    mappings = load_mappings(mappings_path)
    preview = warp_reference_image(image, mappings)
    manager = PipelineManager(
        args.device,
        cpu_offload=not args.no_cpu_offload,
        models_root=args.models_dir,
    )
    _, path = run_edit(
        manager,
        pipeline_type=args.pipeline,
        model_id=model_id,
        control_method=args.method,
        original_image=image,
        reference_preview=preview,
        mappings_json=json.dumps(mappings),
        prompt=args.prompt if args.prompt is not None else selected_spec.default_prompt,
        guidance_scale=(
            args.guidance if args.guidance is not None else selected_spec.default_guidance
        ),
        num_inference_steps=(
            args.steps if args.steps is not None else selected_spec.default_steps
        ),
        recover_step=(
            args.recover_step
            if args.recover_step is not None
            else selected_spec.default_recover_step
        ),
        seed=args.seed,
        ref_shift=args.ref_shift,
        output_root=args.output_dir,
    )
    print(path)


if __name__ == "__main__":
    main()
