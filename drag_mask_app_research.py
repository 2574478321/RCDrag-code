"""Research interface with optional DragBench browsing."""

from __future__ import annotations

import argparse
import os

from rcdrag.app import create_demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RCDrag research Gradio interface.")
    parser.add_argument("--dataset-root", default=os.getenv("RCDRAG_DATASET_ROOT"))
    parser.add_argument("--output-dir", default=os.getenv("RCDRAG_OUTPUT_DIR", "outputs"))
    parser.add_argument("--models-dir", default=os.getenv("RCDRAG_MODELS_DIR", "models"))
    parser.add_argument("--device", default=os.getenv("RCDRAG_DEVICE", "auto"))
    parser.add_argument("--no-cpu-offload", action="store_true")
    parser.add_argument("--server-name", default="0.0.0.0")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    demo = create_demo(
        mode="research",
        dataset_root=args.dataset_root,
        output_root=args.output_dir,
        models_root=args.models_dir,
        device=args.device,
        cpu_offload=not args.no_cpu_offload,
    )
    launch_kwargs = {
        "server_name": args.server_name,
        "server_port": args.server_port,
        "share": args.share,
    }
    head = getattr(demo, "_rcdrag_head", None)
    if head is not None:
        launch_kwargs["head"] = head
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
