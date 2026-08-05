#!/usr/bin/env python3
"""
Compute LPIPS-derived image-fidelity metrics for drag-based editing:

    IF_bg  = 1 - masked LPIPS(original, edited) on the common unedited region
    IF_s2t = 1 - masked LPIPS(original source,
                              edited target warped back to source coordinates)

Expected metadata schema:
{
    "mappings": [
        {
            "rect":   {"cx": ..., "cy": ..., "w": ..., "h": ..., "angle": ...},
            "target": {"cx": ..., "cy": ..., "w": ..., "h": ..., "angle": ...}
        },
        ...
    ]
}

`rect` is the source region and `target` is the target region.
Coordinates are in pixels. Angles are in degrees.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    import lpips
except ImportError as exc:
    raise SystemExit(
        "The `lpips` package is required. Install dependencies with:\n"
        "  pip install lpips torch torchvision pillow opencv-python numpy"
    ) from exc


SCRIPT_VERSION = "2.1.0-auto-resize"

Rect = Dict[str, float]


class RestrictedUnpickler(pickle.Unpickler):
    """Load only basic pickle data and reject arbitrary global objects."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(
            f"Global object loading is disabled: {module}.{name}"
        )


def safe_load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return RestrictedUnpickler(f).load()


def validate_rect(obj: Mapping[str, Any], name: str) -> Rect:
    required = ("cx", "cy", "w", "h", "angle")
    missing = [key for key in required if key not in obj]
    if missing:
        raise ValueError(f"{name} is missing keys: {missing}")

    rect = {key: float(obj[key]) for key in required}
    if rect["w"] <= 0 or rect["h"] <= 0:
        raise ValueError(f"{name} must have positive width and height: {rect}")
    return rect


def load_mappings(path: Path) -> List[Tuple[Rect, Rect]]:
    metadata = safe_load_pickle(path)
    if not isinstance(metadata, dict) or "mappings" not in metadata:
        raise ValueError("Metadata must be a dict containing a `mappings` list.")
    if not isinstance(metadata["mappings"], list):
        raise ValueError("`metadata['mappings']` must be a list.")

    mappings: List[Tuple[Rect, Rect]] = []
    for index, item in enumerate(metadata["mappings"]):
        if not isinstance(item, dict):
            raise ValueError(f"mappings[{index}] must be a dict.")
        if "rect" not in item or "target" not in item:
            raise ValueError(
                f"mappings[{index}] must contain `rect` and `target`."
            )
        source = validate_rect(item["rect"], f"mappings[{index}]['rect']")
        target = validate_rect(item["target"], f"mappings[{index}]['target']")
        mappings.append((source, target))

    if not mappings:
        raise ValueError("No mappings were found in the metadata.")
    return mappings


def load_rgb_image(path: Path) -> Image.Image:
    """Load an RGB image and detach it from the underlying file handle."""
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def pil_to_tensor(image: Image.Image) -> Tuple[torch.Tensor, np.ndarray]:
    """Convert a PIL RGB image to an LPIPS tensor in [-1, 1]."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor * 2.0 - 1.0
    return tensor, array


def oriented_rect_mask(height: int, width: int, rect: Rect) -> np.ndarray:
    """Rasterize a possibly rotated rectangle into a binary HxW mask."""
    box = cv2.boxPoints(
        (
            (float(rect["cx"]), float(rect["cy"])),
            (float(rect["w"]), float(rect["h"])),
            float(rect["angle"]),
        )
    )
    polygon = np.round(box).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon, 1)
    return mask


def dilate_binary_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    kernel_size = 2 * radius + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)


def erode_binary_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    kernel_size = 2 * radius + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel, iterations=1)


def rotation_matrix_image(angle_deg: float) -> np.ndarray:
    """
    Rotation matrix in image coordinates (x right, y down).

    With image coordinates, a positive angle appears clockwise on screen,
    matching common canvas/OpenCV rectangle conventions.
    """
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def source_to_target_affine(source: Rect, target: Rect) -> np.ndarray:
    """
    Return a 2x3 affine matrix F mapping source coordinates to target coordinates:

        p_target = A @ p_source + b

    The transform accounts for translation, anisotropic scale, and rotation.
    """
    source_center = np.array([source["cx"], source["cy"]], dtype=np.float64)
    target_center = np.array([target["cx"], target["cy"]], dtype=np.float64)

    source_rotation = rotation_matrix_image(source["angle"])
    target_rotation = rotation_matrix_image(target["angle"])
    scale = np.diag(
        [target["w"] / source["w"], target["h"] / source["h"]]
    )

    # source global -> source local -> scaled target local -> target global
    linear = target_rotation @ scale @ source_rotation.T
    offset = target_center - linear @ source_center
    return np.concatenate([linear, offset[:, None]], axis=1)


def make_sampling_grid(
    affine_source_to_target: np.ndarray,
    height: int,
    width: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Construct a grid for pulling target content back to the source canvas.

    For each output/source coordinate p_s, grid_sample reads the edited image at
    p_t = F(p_s). This produces the edited target content aligned to source space.
    """
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device),
        torch.arange(width, dtype=torch.float32, device=device),
        indexing="ij",
    )
    ones = torch.ones_like(xs)
    homogeneous = torch.stack([xs, ys, ones], dim=-1)  # H,W,3

    matrix = torch.as_tensor(
        affine_source_to_target, dtype=torch.float32, device=device
    )  # 2,3
    target_xy = homogeneous @ matrix.T  # H,W,2
    target_x = target_xy[..., 0]
    target_y = target_xy[..., 1]

    if width > 1:
        norm_x = 2.0 * target_x / (width - 1) - 1.0
    else:
        norm_x = torch.zeros_like(target_x)
    if height > 1:
        norm_y = 2.0 * target_y / (height - 1) - 1.0
    else:
        norm_y = torch.zeros_like(target_y)

    grid = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(0)
    valid = (
        (target_x >= 0.0)
        & (target_x <= width - 1)
        & (target_y >= 0.0)
        & (target_y <= height - 1)
    )
    return grid, valid.float().unsqueeze(0).unsqueeze(0)


def masked_lpips_distance(
    model: torch.nn.Module,
    image_a: torch.Tensor,
    image_b: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    """
    Average a spatial LPIPS distance map only over mask==1 locations.
    """
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError("Mask must have shape [N, 1, H, W].")

    with torch.no_grad():
        distance_map = model(image_a, image_b, normalize=False)

    if distance_map.shape[-2:] != mask.shape[-2:]:
        mask = F.interpolate(mask, size=distance_map.shape[-2:], mode="nearest")

    denominator = mask.sum()
    if denominator.item() <= 0:
        raise ValueError("The evaluation mask is empty.")

    distance = (distance_map * mask).sum() / denominator
    return float(distance.item())


def build_masks(
    mappings: Iterable[Tuple[Rect, Rect]],
    height: int,
    width: int,
    background_exclusion_margin: int,
    source_erosion_margin: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    source_union = np.zeros((height, width), dtype=np.uint8)
    target_union = np.zeros((height, width), dtype=np.uint8)

    for source, target in mappings:
        source_union |= oriented_rect_mask(height, width, source)
        target_union |= oriented_rect_mask(height, width, target)

    # The common unedited background excludes both the original source support
    # and the edited target support.
    edited_union = source_union | target_union
    edited_union = dilate_binary_mask(
        edited_union, background_exclusion_margin
    )
    background_mask = 1 - np.clip(edited_union, 0, 1)

    source_eval_mask = erode_binary_mask(
        source_union, source_erosion_margin
    )
    return source_union, target_union, background_mask.astype(np.uint8), source_eval_mask


def align_edited_targets_to_sources(
    original: torch.Tensor,
    edited: torch.Tensor,
    mappings: List[Tuple[Rect, Rect]],
    height: int,
    width: int,
    device: torch.device,
    source_erosion_margin: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Composite all edited target regions back into source coordinates.

    Mappings are applied in list order; later mappings take precedence in
    overlapping source regions, matching common compositing behavior.
    """
    aligned = original.clone()
    source_union = torch.zeros(
        (1, 1, height, width), dtype=torch.float32, device=device
    )

    for source, target in mappings:
        source_mask_np = oriented_rect_mask(height, width, source)
        source_mask_np = erode_binary_mask(
            source_mask_np, source_erosion_margin
        )
        target_mask_np = oriented_rect_mask(height, width, target)

        source_mask = torch.from_numpy(source_mask_np).to(
            device=device, dtype=torch.float32
        )[None, None]
        target_mask = torch.from_numpy(target_mask_np).to(
            device=device, dtype=torch.float32
        )[None, None]

        affine = source_to_target_affine(source, target)
        grid, valid = make_sampling_grid(
            affine, height, width, device=device
        )

        warped_edited = F.grid_sample(
            edited,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        warped_target_mask = F.grid_sample(
            target_mask,
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )

        current_mask = (
            source_mask
            * (warped_target_mask > 0.5).float()
            * valid
        )
        aligned = aligned * (1.0 - current_mask) + warped_edited * current_mask
        source_union = torch.maximum(source_union, current_mask)

    if source_union.sum().item() <= 0:
        raise ValueError(
            "No valid source-to-target pixels remain after alignment."
        )
    return aligned, source_union


def tensor_to_uint8_rgb(tensor: torch.Tensor) -> np.ndarray:
    array = tensor.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    array = np.clip((array + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return array


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute IF_bg and IF_s2t using spatially masked LPIPS."
    )
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--edited", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument(
        "--net",
        choices=("alex", "vgg", "squeeze"),
        default="alex",
        help="LPIPS backbone (default: alex).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--bg-margin",
        type=int,
        default=0,
        help=(
            "Dilate source/target exclusion regions by this many pixels "
            "before computing IF_bg (default: 0)."
        ),
    )
    parser.add_argument(
        "--s2t-erode",
        type=int,
        default=0,
        help=(
            "Erode source masks by this many pixels before computing "
            "IF_s2t (default: 0)."
        ),
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Optional directory for masks and the aligned target image.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path for saving the numerical results as JSON.",
    )
    parser.add_argument(
        "--resize-edited",
        action="store_true",
        help=(
            "Deprecated compatibility flag. Edited images are now always "
            "resized automatically to the original-image resolution when needed."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    print(f"[Info] compute_if_rcdrag.py version: {SCRIPT_VERSION}", flush=True)

    mappings = load_mappings(args.metadata)

    # Resize at PIL-image level before any tensor or mask computation. This
    # removes every resolution-mismatch code path and ensures that metadata,
    # masks, RGB tensors, and LPIPS maps all use the original-image coordinate
    # system.
    original_image = load_rgb_image(args.original)
    edited_image = load_rgb_image(args.edited)

    original_width, original_height = original_image.size
    edited_width, edited_height = edited_image.size
    edited_was_resized = edited_image.size != original_image.size

    if edited_was_resized:
        print(
            "[Info] Resolution mismatch detected; automatically resizing "
            f"edited image from {(edited_width, edited_height)} to "
            f"{(original_width, original_height)} before evaluation.",
            flush=True,
        )
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        edited_image = edited_image.resize(
            (original_width, original_height),
            resample=resampling,
        )

    original, _ = pil_to_tensor(original_image)
    edited, _ = pil_to_tensor(edited_image)

    # Defensive assertion: this version must never continue with mismatched
    # tensor sizes. Unlike the old script, it does not raise an instruction to
    # pass --resize-edited; it has already resized automatically above.
    if original.shape[-2:] != edited.shape[-2:]:
        raise RuntimeError(
            "Internal auto-resize failure: "
            f"original tensor={tuple(original.shape[-2:])}, "
            f"edited tensor={tuple(edited.shape[-2:])}."
        )

    original = original.to(device)
    edited = edited.to(device)

    source_union, target_union, background_mask_np, _ = build_masks(
        mappings,
        original_height,
        original_width,
        background_exclusion_margin=args.bg_margin,
        source_erosion_margin=args.s2t_erode,
    )

    background_mask = torch.from_numpy(background_mask_np).to(
        device=device, dtype=torch.float32
    )[None, None]

    model = lpips.LPIPS(net=args.net, spatial=True).to(device).eval()

    lpips_bg = masked_lpips_distance(
        model, original, edited, background_mask
    )
    if_bg = 1.0 - lpips_bg

    aligned_target, source_eval_mask = align_edited_targets_to_sources(
        original=original,
        edited=edited,
        mappings=mappings,
        height=original_height,
        width=original_width,
        device=device,
        source_erosion_margin=args.s2t_erode,
    )
    lpips_s2t = masked_lpips_distance(
        model, original, aligned_target, source_eval_mask
    )
    if_s2t = 1.0 - lpips_s2t

    result = {
        "num_mappings": len(mappings),
        "lpips_bg": lpips_bg,
        "IF_bg": if_bg,
        "lpips_s2t": lpips_s2t,
        "IF_s2t": if_s2t,
        "lpips_backbone": args.net,
        "background_exclusion_margin_px": args.bg_margin,
        "source_erosion_margin_px": args.s2t_erode,
        "original_size_wh": [original_width, original_height],
        "edited_input_size_wh": [edited_width, edited_height],
        "edited_was_resized": edited_was_resized,
        "evaluation_size_wh": [original_width, original_height],
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if args.debug_dir is not None:
        args.debug_dir.mkdir(parents=True, exist_ok=True)
        if edited_was_resized:
            edited_image.save(args.debug_dir / "edited_resized_to_original.png")
        save_mask(args.debug_dir / "source_mask.png", source_union)
        save_mask(args.debug_dir / "target_mask.png", target_union)
        save_mask(args.debug_dir / "background_mask.png", background_mask_np)
        save_mask(
            args.debug_dir / "source_eval_mask.png",
            source_eval_mask.squeeze().detach().cpu().numpy() > 0.5,
        )
        Image.fromarray(
            tensor_to_uint8_rgb(aligned_target), mode="RGB"
        ).save(args.debug_dir / "aligned_target_to_source.png")


if __name__ == "__main__":
    main()
