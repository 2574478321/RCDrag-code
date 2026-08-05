from __future__ import annotations

import base64
import io
import json
import pickle
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

Mapping = dict[str, dict[str, float]]


def get_image_size(image: Any) -> tuple[int, int]:
    """Return ``(width, height)`` for a supported image input.

    RCDrag mappings are expressed in source-image pixel coordinates. This
    helper accepts PIL images, NumPy arrays, PyTorch tensors, and one-element
    image lists while rejecting latent tensors whose pixel size is ambiguous.
    """
    value = image[0] if isinstance(image, (list, tuple)) and image else image
    if isinstance(value, Image.Image):
        return value.size
    if isinstance(value, np.ndarray):
        if value.ndim == 4:
            value = value[0]
        if value.ndim != 3:
            raise ValueError(f"Expected a 3D/4D image array, received shape {value.shape}.")
        if value.shape[-1] in (1, 3, 4):
            height, width = value.shape[:2]
        elif value.shape[0] in (1, 3, 4):
            height, width = value.shape[-2:]
        else:
            raise ValueError(f"Cannot infer image channels from shape {value.shape}.")
        return int(width), int(height)
    if isinstance(value, torch.Tensor):
        tensor = value[0] if value.ndim == 4 else value
        if tensor.ndim != 3:
            raise ValueError(f"Expected a 3D/4D image tensor, received shape {tuple(value.shape)}.")
        if tensor.shape[0] in (1, 3, 4):
            height, width = tensor.shape[-2:]
        elif tensor.shape[-1] in (1, 3, 4):
            height, width = tensor.shape[:2]
        else:
            raise ValueError(
                "Cannot infer pixel dimensions from a latent tensor. Pass a PIL/NumPy image "
                "when using RCDrag mappings."
            )
        return int(width), int(height)
    raise TypeError(f"Unsupported image input type: {type(value).__name__}.")


def rotated_rect_corners(rect: dict[str, Any]) -> tuple[np.ndarray, float, float]:
    """Convert a rectangle payload to clockwise corners: TL, TR, BR, BL."""
    width = float(rect.get("w", 0.0))
    height = float(rect.get("h", 0.0))
    angle = float(rect.get("angle", 0.0))

    if "cx" in rect and "cy" in rect:
        center_x = float(rect["cx"])
        center_y = float(rect["cy"])
    else:
        center_x = float(rect.get("x", 0.0)) + width / 2.0
        center_y = float(rect.get("y", 0.0)) + height / 2.0

    local = np.array(
        [
            [-width / 2.0, -height / 2.0],
            [width / 2.0, -height / 2.0],
            [width / 2.0, height / 2.0],
            [-width / 2.0, height / 2.0],
        ],
        dtype=np.float32,
    )
    theta = np.deg2rad(angle)
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float32,
    )
    corners = local @ rotation.T
    corners[:, 0] += center_x
    corners[:, 1] += center_y
    return corners.astype(np.float32), width, height


def validate_mappings(mappings: Iterable[Any]) -> list[Mapping]:
    valid: list[Mapping] = []
    for index, item in enumerate(mappings):
        if not isinstance(item, dict) or "rect" not in item or "target" not in item:
            warnings.warn(f"Ignoring invalid mapping at index {index}.", stacklevel=2)
            continue
        _, source_width, source_height = rotated_rect_corners(item["rect"])
        _, target_width, target_height = rotated_rect_corners(item["target"])
        if min(source_width, source_height, target_width, target_height) <= 1.0:
            warnings.warn(f"Ignoring degenerate mapping at index {index}.", stacklevel=2)
            continue
        valid.append(item)
    return valid


def load_mappings(source: Any) -> list[Mapping]:
    """Load mappings from a list, payload dict, JSON path, legacy pickle, or directory."""
    if source is None:
        return []
    if isinstance(source, list):
        return validate_mappings(source)
    if isinstance(source, dict):
        raw = source.get("mappings", source)
        return validate_mappings(raw if isinstance(raw, list) else [])

    path = Path(source).expanduser()
    if path.is_dir():
        json_path = path / "mappings.json"
        legacy_path = path / "meta_data_rcdrag.pkl"
        path = json_path if json_path.exists() else legacy_path
    if not path.exists():
        return []

    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() in {".pkl", ".pickle"}:
        warnings.warn(
            "Loading pickle data is unsafe for untrusted files. Only use trusted legacy datasets.",
            RuntimeWarning,
            stacklevel=2,
        )
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    else:
        raise ValueError(f"Unsupported mapping file: {path}")

    raw = payload.get("mappings", payload) if isinstance(payload, dict) else payload
    return validate_mappings(raw if isinstance(raw, list) else [])


def save_mappings(mappings: Sequence[Mapping], path: str | Path) -> Path:
    target = Path(path).expanduser()
    if target.suffix.lower() != ".json":
        target = target / "mappings.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"mappings": list(mappings)}, indent=2), encoding="utf-8")
    return target


def _warp_grid(
    grid: np.ndarray,
    mappings: Sequence[Mapping],
    *,
    grid_height: int,
    grid_width: int,
    image_height: int,
    image_width: int,
    forward: bool,
) -> np.ndarray:
    if grid.shape[:2] != (grid_height, grid_width):
        raise ValueError(f"Grid shape {grid.shape[:2]} does not match ({grid_height}, {grid_width}).")
    if image_height <= 0 or image_width <= 0:
        raise ValueError("Image dimensions must be positive.")

    output = grid.copy()
    source_key, destination_key = ("target", "rect") if forward else ("rect", "target")
    scale_x = grid_width / float(image_width)
    scale_y = grid_height / float(image_height)

    for mapping in mappings:
        source_points, _, _ = rotated_rect_corners(mapping[source_key])
        destination_points, _, _ = rotated_rect_corners(mapping[destination_key])
        source_points[:, 0] *= scale_x
        source_points[:, 1] *= scale_y
        destination_points[:, 0] *= scale_x
        destination_points[:, 1] *= scale_y

        matrix = cv2.getPerspectiveTransform(source_points, destination_points)
        warped = cv2.warpPerspective(
            grid,
            matrix,
            (grid_width, grid_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        mask = np.zeros((grid_height, grid_width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(destination_points).astype(np.int32), 255)
        output[mask == 255] = warped[mask == 255]
    return output


def warp_position_ids(
    position_ids: torch.Tensor,
    mappings: Any,
    *,
    grid_height: int,
    grid_width: int,
    image_height: int,
    image_width: int,
    forward: bool,
    spatial_axes: tuple[int, int] = (1, 2),
) -> torch.Tensor:
    """Warp only the two spatial coordinate channels of RoPE position IDs.

    The tensor may be shaped ``(N, C)`` or ``(B, N, C)``. Non-spatial axes are
    copied exactly, which is required for modality/time/layer coordinates.
    """
    normalized = load_mappings(mappings)
    if not normalized:
        return position_ids.clone()

    if position_ids.ndim not in (2, 3):
        raise ValueError("Position IDs must have shape (N, C) or (B, N, C).")
    expected_tokens = grid_height * grid_width
    if position_ids.shape[-2] != expected_tokens:
        raise ValueError(
            f"Expected {expected_tokens} position IDs for a {grid_height}x{grid_width} grid, "
            f"received {position_ids.shape[-2]}."
        )
    if max(spatial_axes) >= position_ids.shape[-1]:
        raise ValueError("spatial_axes exceed the position-ID channel count.")

    original_device = position_ids.device
    original_dtype = position_ids.dtype
    batches = position_ids.unsqueeze(0) if position_ids.ndim == 2 else position_ids
    outputs: list[torch.Tensor] = []

    for batch in batches:
        batch_np = batch.detach().to(torch.float32).cpu().numpy().copy()
        spatial_grid = batch_np[:, spatial_axes].reshape(grid_height, grid_width, 2)
        warped_spatial = _warp_grid(
            spatial_grid,
            normalized,
            grid_height=grid_height,
            grid_width=grid_width,
            image_height=image_height,
            image_width=image_width,
            forward=forward,
        ).reshape(expected_tokens, 2)
        batch_np[:, spatial_axes] = warped_spatial
        outputs.append(torch.from_numpy(batch_np))

    result = torch.stack(outputs).to(device=original_device, dtype=original_dtype)
    return result.squeeze(0) if position_ids.ndim == 2 else result


def warp_reference_image(image: Image.Image, mappings: Any) -> Image.Image:
    normalized = load_mappings(mappings)
    if not normalized:
        return image.convert("RGB").copy()

    base = np.asarray(image.convert("RGB"))
    output = base.copy()
    height, width = base.shape[:2]
    for mapping in normalized:
        source_points, _, _ = rotated_rect_corners(mapping["rect"])
        destination_points, _, _ = rotated_rect_corners(mapping["target"])
        matrix = cv2.getPerspectiveTransform(source_points, destination_points)
        warped = cv2.warpPerspective(
            base,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(destination_points).astype(np.int32), 255)
        output[mask == 255] = warped[mask == 255]
    return Image.fromarray(output)


def decode_editor_payload(payload: str | dict[str, Any]) -> tuple[Image.Image, list[Mapping]]:
    data = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(data, dict) or "image" not in data:
        raise ValueError("Editor payload must contain an image data URL.")
    image_value = str(data["image"])
    if "," not in image_value:
        raise ValueError("Invalid image data URL.")
    image_bytes = base64.b64decode(image_value.split(",", 1)[1])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return image, load_mappings(data.get("mappings", []))


def image_to_data_url(image: Image.Image | None) -> str:
    if image is None:
        return ""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
