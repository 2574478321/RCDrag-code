from __future__ import annotations

import gc
import inspect
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import torch

from .config import get_pipeline_spec, resolve_models_root


@dataclass
class LoadedPipeline:
    pipeline_type: str
    model_source: str
    pipeline: object


def _pipeline_class(pipeline_type: str):
    get_pipeline_spec(pipeline_type)
    if pipeline_type == "kontext":
        from RCdrag_kontext_pipeline import RCDragKontextPipeline

        return RCDragKontextPipeline
    if pipeline_type == "klein":
        from RCdrag_klein_pipeline import RCDragFlux2KleinPipeline

        return RCDragFlux2KleinPipeline
    if pipeline_type == "longcat":
        from RCdrag_longcat_pipeline import RCDragLongCatImageEditPipeline

        return RCDragLongCatImageEditPipeline
    raise ValueError(f"Unsupported pipeline: {pipeline_type}")


class PipelineManager:
    """Load one independently selected pipeline/model pair at a time."""

    def __init__(
        self,
        device: str = "auto",
        cpu_offload: bool = True,
        models_root: str | Path = "models",
    ) -> None:
        self.device = self._resolve_device(device)
        self.cpu_offload = cpu_offload
        self.models_root = resolve_models_root(models_root)
        self._loaded: LoadedPipeline | None = None
        self._lock = RLock()

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            resolved = torch.device(device)
            if resolved.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
            if resolved.type == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("MPS was requested but is unavailable.")
            return str(resolved)
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @property
    def generator_device(self) -> str:
        return self.device if self.device.startswith("cuda") else "cpu"

    def unload(self) -> None:
        with self._lock:
            if self._loaded is not None:
                del self._loaded
                self._loaded = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _load_dtype(self) -> torch.dtype:
        if self.device == "cpu":
            return torch.float32
        if self.device.startswith("mps"):
            return torch.float16
        return torch.bfloat16

    def _enable_cpu_offload(self, pipeline: object) -> None:
        method = pipeline.enable_model_cpu_offload
        parameters = inspect.signature(method).parameters
        kwargs: dict[str, object] = {}
        cuda_device = torch.device(self.device)
        if "gpu_id" in parameters:
            kwargs["gpu_id"] = cuda_device.index or 0
        if "device" in parameters:
            kwargs["device"] = "cuda"
        method(**kwargs)

    def resolve_model_source(self, model_source: str) -> tuple[str, bool]:
        """Resolve an input as a local Diffusers directory or a Hub model ID.

        Relative paths are checked first against the current working directory
        and then against the shared ``models/`` directory. No pipeline-specific
        subdirectory is assumed. Existing local directories must contain
        ``model_index.json``.
        """
        value = str(model_source).strip()
        if not value:
            raise ValueError("Model ID or local model path cannot be empty.")

        raw_path = Path(value).expanduser()
        candidates = [raw_path]
        if not raw_path.is_absolute():
            candidates.append(self.models_root / raw_path)

        for candidate in candidates:
            if candidate.is_dir():
                resolved = candidate.resolve()
                if not (resolved / "model_index.json").is_file():
                    raise ValueError(
                        f"Local model directory is incomplete: {resolved}. "
                        "A Diffusers pipeline directory must contain model_index.json."
                    )
                return str(resolved), True

        looks_like_path = (
            raw_path.is_absolute()
            or value.startswith(("./", "../", "~/", "models/", "models\\"))
            or (len(value) > 2 and value[1] == ":" and value[2] in {"/", "\\"})
        )
        if looks_like_path:
            raise FileNotFoundError(f"Local model directory does not exist: {value}")
        return value, False

    def get(self, pipeline_type: str, model_source: str):
        with self._lock:
            resolved_source, is_local = self.resolve_model_source(model_source)
            if (
                self._loaded is not None
                and self._loaded.pipeline_type == pipeline_type
                and self._loaded.model_source == resolved_source
            ):
                return self._loaded.pipeline

            self.unload()
            pipeline_class = _pipeline_class(pipeline_type)
            load_kwargs: dict[str, object] = {"torch_dtype": self._load_dtype()}
            if is_local:
                load_kwargs["local_files_only"] = True
            pipeline = pipeline_class.from_pretrained(resolved_source, **load_kwargs)
            if self.cpu_offload and self.device.startswith("cuda"):
                self._enable_cpu_offload(pipeline)
            else:
                pipeline.to(self.device)
            self._loaded = LoadedPipeline(pipeline_type, resolved_source, pipeline)
            return pipeline
