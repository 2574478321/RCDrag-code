from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineSpec:
    key: str
    label: str


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    model_id: str
    default_steps: int
    default_recover_step: int
    default_guidance: float
    default_prompt: str


PIPELINE_SPECS: dict[str, PipelineSpec] = {
    "kontext": PipelineSpec(key="kontext", label="FLUX.1-Kontext pipeline"),
    "klein": PipelineSpec(key="klein", label="FLUX.2-Klein pipeline"),
    "longcat": PipelineSpec(key="longcat", label="LongCat-Image-Edit pipeline"),
}

MODEL_SPECS: dict[str, ModelSpec] = {
    "kontext": ModelSpec(
        key="kontext",
        label="FLUX.1-Kontext",
        model_id=os.getenv("RCDRAG_KONTEXT_MODEL", "black-forest-labs/FLUX.1-Kontext-dev"),
        default_steps=28,
        default_recover_step=10,
        default_guidance=2.5,
        default_prompt="reconstruct the image",
    ),
    "klein-9b": ModelSpec(
        key="klein-9b",
        label="FLUX.2-Klein-9B",
        model_id=os.getenv(
            "RCDRAG_KLEIN_9B_MODEL",
            os.getenv("RCDRAG_KLEIN_MODEL", "black-forest-labs/FLUX.2-klein-9B"),
        ),
        default_steps=4,
        default_recover_step=1,
        default_guidance=1.0,
        default_prompt="reconstruct the image",
    ),
    "klein-4b": ModelSpec(
        key="klein-4b",
        label="FLUX.2-Klein-4B",
        model_id=os.getenv("RCDRAG_KLEIN_4B_MODEL", "black-forest-labs/FLUX.2-klein-4B"),
        default_steps=4,
        default_recover_step=1,
        default_guidance=1.0,
        default_prompt="reconstruct the image",
    ),
    "klein-base-9b": ModelSpec(
        key="klein-base-9b",
        label="FLUX.2-Klein-Base-9B",
        model_id=os.getenv(
            "RCDRAG_KLEIN_BASE_9B_MODEL",
            "black-forest-labs/FLUX.2-klein-base-9B",
        ),
        default_steps=28,
        default_recover_step=10,
        default_guidance=4.0,
        default_prompt="reconstruct the image",
    ),
    "klein-base-4b": ModelSpec(
        key="klein-base-4b",
        label="FLUX.2-Klein-Base-4B",
        model_id=os.getenv(
            "RCDRAG_KLEIN_BASE_4B_MODEL",
            "black-forest-labs/FLUX.2-klein-base-4B",
        ),
        default_steps=28,
        default_recover_step=10,
        default_guidance=4.0,
        default_prompt="reconstruct the image",
    ),
    "longcat": ModelSpec(
        key="longcat",
        label="LongCat-Image-Edit",
        model_id=os.getenv("RCDRAG_LONGCAT_MODEL", "meituan-longcat/LongCat-Image-Edit"),
        default_steps=28,
        default_recover_step=10,
        default_guidance=4.5,
        default_prompt="reconstruct the image",
    ),
}

DEFAULT_PIPELINE_KEY = "kontext"
DEFAULT_MODEL_KEY = "kontext"


def get_pipeline_spec(pipeline_key: str) -> PipelineSpec:
    try:
        return PIPELINE_SPECS[pipeline_key]
    except KeyError as error:
        raise ValueError(f"Unsupported pipeline: {pipeline_key}") from error


def get_model_spec(model_key: str) -> ModelSpec:
    try:
        return MODEL_SPECS[model_key]
    except KeyError as error:
        raise ValueError(f"Unsupported model preset: {model_key}") from error


def resolve_output_root(value: str | Path | None = None) -> Path:
    root = Path(value or os.getenv("RCDRAG_OUTPUT_DIR", "outputs")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_models_root(value: str | Path | None = None) -> Path:
    """Return the shared local model root and create it when necessary."""
    root = Path(value or os.getenv("RCDRAG_MODELS_DIR", "models")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def discover_local_models(models_root: str | Path) -> list[Path]:
    """Find every complete Diffusers pipeline below the shared ``models/`` root.

    Model folders are intentionally not grouped by pipeline type. Any directory
    containing ``model_index.json`` is selectable, and the user independently
    chooses which RCDrag pipeline class should load it.
    """
    root = resolve_models_root(models_root)
    candidates: set[Path] = set()
    if (root / "model_index.json").is_file():
        candidates.add(root.resolve())
    for model_index in root.rglob("model_index.json"):
        candidates.add(model_index.parent.resolve())
    return sorted(candidates, key=lambda path: path.as_posix().lower())


def _source_name(value: str | Path) -> str:
    return Path(str(value).rstrip("/\\")).name.lower()


def model_spec_for_source(model_source: str | Path | None) -> ModelSpec | None:
    """Infer known defaults from a Hub ID or local model directory name."""
    value = str(model_source or "").strip()
    if not value:
        return None
    source_name = _source_name(value)
    for spec in MODEL_SPECS.values():
        if value == spec.model_id or source_name == _source_name(spec.model_id):
            return spec
    return None


def _matching_local_model(models_root: str | Path, spec: ModelSpec) -> Path | None:
    expected_name = _source_name(spec.model_id)
    for path in discover_local_models(models_root):
        if path.name.lower() == expected_name:
            return path
    return None


def model_choices(models_root: str | Path) -> list[tuple[str, str]]:
    """Return one pipeline-independent list of local and configured Hub models."""
    root = resolve_models_root(models_root)
    choices: list[tuple[str, str]] = []
    seen: set[str] = set()

    for path in discover_local_models(root):
        try:
            relative = path.relative_to(root.resolve()).as_posix()
        except ValueError:
            relative = path.as_posix()
        value = str(path)
        choices.append((f"Local: {relative}", value))
        seen.add(value)

    for spec in MODEL_SPECS.values():
        if spec.model_id not in seen:
            choices.append((f"Hub preset: {spec.label} — {spec.model_id}", spec.model_id))
            seen.add(spec.model_id)
    return choices


def preferred_model_source(
    models_root: str | Path,
    model_key: str = DEFAULT_MODEL_KEY,
) -> str:
    """Prefer a matching local copy, otherwise return the configured Hub ID."""
    spec = get_model_spec(model_key)
    configured_path = Path(spec.model_id).expanduser()
    if configured_path.is_dir():
        return str(configured_path.resolve())
    local_match = _matching_local_model(models_root, spec)
    return str(local_match) if local_match is not None else spec.model_id
