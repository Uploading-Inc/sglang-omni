# SPDX-License-Identifier: Apache-2.0
"""Per-request activation steering of the Qwen3-TTS Base talker, off unless the server has a steer config."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from sglang_omni.serve.protocol import SUPPORTED_TTS_LANGUAGES

STEER_CONFIG_SCHEMA = "uploading.qwen3_tts.steer.v1"
STEER_CONFIG_KEYS = frozenset({"schema", "vectors", "vectors_sha256", "layer", "targets", "note"})
STEER_NORM_FLOOR = 1e-6
SHA256_HEX_LENGTH = 64
FILE_READ_BLOCK_BYTES = 1 << 20


class SteerConfigError(ValueError):
    """A steer config or vector file the server refuses to start with."""


@dataclass(frozen=True, kw_only=True)
class SteerSpec:
    """A parsed steer config: the vector file, its pinned sha256, the layer, and per target a strength and the languages it serves."""

    config_path: str
    vectors_path: str
    vectors_sha256: str
    layer_index: int
    target_strengths: dict[str, float]
    target_languages: dict[str, tuple[str, ...]]

    @property
    def targets(self) -> tuple[str, ...]:
        return tuple(sorted(self.target_strengths))


def read_steer_spec(config_path: str) -> SteerSpec:
    """Parse and check a steer config without loading any tensor."""
    try:
        raw_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SteerConfigError(f"steer config {config_path}: {exc}") from exc
    if not isinstance(raw_config, dict) or raw_config.get("schema") != STEER_CONFIG_SCHEMA:
        raise SteerConfigError(f"steer config {config_path}: schema must be {STEER_CONFIG_SCHEMA}")
    else:
        pass
    unknown_keys = sorted(set(raw_config) - STEER_CONFIG_KEYS)
    vectors_path = raw_config.get("vectors")
    vectors_sha256 = raw_config.get("vectors_sha256")
    layer_index = raw_config.get("layer")
    raw_targets = raw_config.get("targets")
    if unknown_keys:
        raise SteerConfigError(f"steer config {config_path}: unknown keys {unknown_keys}")
    elif not isinstance(vectors_path, str) or not vectors_path:
        raise SteerConfigError(f"steer config {config_path}: vectors must be a file path")
    elif not isinstance(vectors_sha256, str) or len(vectors_sha256) != SHA256_HEX_LENGTH or vectors_sha256.strip("0123456789abcdef"):
        raise SteerConfigError(f"steer config {config_path}: vectors_sha256 must be 64 lowercase hex characters")
    elif isinstance(layer_index, bool) or not isinstance(layer_index, int) or layer_index < 0:
        raise SteerConfigError(f"steer config {config_path}: layer must be a non-negative integer")
    elif not isinstance(raw_targets, dict) or not raw_targets:
        raise SteerConfigError(f"steer config {config_path}: targets must name at least one target")
    else:
        pass
    target_strengths: dict[str, float] = {}
    target_languages: dict[str, tuple[str, ...]] = {}
    for target, raw_target in raw_targets.items():
        is_entry = isinstance(raw_target, dict) and set(raw_target) == {"s", "languages"}
        strength = raw_target["s"] if is_entry else None
        languages = raw_target["languages"] if is_entry else None
        if not target or target != target.strip().lower():
            raise SteerConfigError(f"steer config {config_path}: target names are lowercase words, got {target!r}")
        elif isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0.0 < strength <= 1.0:
            raise SteerConfigError(f"steer config {config_path}: target {target} must be {{\"s\": <strength in (0, 1]>, \"languages\": [...]}}")
        elif not isinstance(languages, list) or not languages or any(language not in SUPPORTED_TTS_LANGUAGES - {"Auto"} for language in languages):
            raise SteerConfigError(f"steer config {config_path}: target {target} languages must name some of {sorted(SUPPORTED_TTS_LANGUAGES - {'Auto'})}")
        else:
            target_strengths[target] = float(strength)
            target_languages[target] = tuple(languages)
    resolved_vectors_path = Path(vectors_path) if Path(vectors_path).is_absolute() else Path(config_path).parent / vectors_path
    return SteerSpec(
        config_path=config_path,
        vectors_path=str(resolved_vectors_path),
        vectors_sha256=vectors_sha256,
        layer_index=layer_index,
        target_strengths=target_strengths,
        target_languages=target_languages,
    )


def sha256_of_file(file_path: str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(FILE_READ_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def steer_direction(vector: torch.Tensor, mean_hidden_norm: float, strength: float) -> torch.Tensor:
    """The added vector strength * mean_hidden_norm * unit(vector), in fp32 and in this order of operations."""
    vector = vector.float()
    return strength * mean_hidden_norm * vector / vector.norm()


def steer_rows(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    direction_table: torch.Tensor,
    row_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Steer the decode rows whose target index is above 0; every other row keeps its own tensors bit for bit."""
    is_steered = (row_targets > 0).unsqueeze(-1)
    x = (hidden_states + residual).float()
    norm_before = x.norm(dim=-1, keepdim=True)
    y = x + direction_table[row_targets]
    y = y * (norm_before / y.norm(dim=-1, keepdim=True).clamp_min(STEER_NORM_FLOOR))
    # note (uploading): the steered row hands on (y, 0), so the next layer's fused add-norm reads y as its residual stream.
    return (
        torch.where(is_steered, y.to(hidden_states.dtype), hidden_states),
        torch.where(is_steered, torch.zeros_like(residual), residual),
    )


class Steering:
    """The loaded steering module: the direction table (row 0 unsteered) and the per-row target index of a decode step."""

    def __init__(
        self,
        spec: SteerSpec,
        *,
        hidden_size: int,
        num_layers: int,
        max_batch_size: int,
        device: torch.device,
    ) -> None:
        vectors_sha256 = sha256_of_file(spec.vectors_path)
        if spec.layer_index >= num_layers:
            raise SteerConfigError(f"steer layer {spec.layer_index} is outside the talker's {num_layers} layers")
        elif vectors_sha256 != spec.vectors_sha256:
            raise SteerConfigError(f"steer vectors {spec.vectors_path}: sha256 {vectors_sha256} is not the configured {spec.vectors_sha256}")
        else:
            pass
        vector_file = torch.load(spec.vectors_path, map_location="cpu", weights_only=True)
        # note (uploading): a vector file keys its layers by int or by their decimal string; both name the same layer.
        layer_vectors = {int(layer): vectors for layer, vectors in vector_file["v"].items()}.get(spec.layer_index)
        mean_hidden_norms = {int(layer): float(norm) for layer, norm in vector_file["nbar"].items()}
        if layer_vectors is None or spec.layer_index not in mean_hidden_norms:
            raise SteerConfigError(f"steer vectors {spec.vectors_path}: no layer {spec.layer_index}")
        else:
            pass
        mean_hidden_norm = mean_hidden_norms[spec.layer_index]
        directions = [torch.zeros(hidden_size, dtype=torch.float32)]
        self.target_index: dict[str, int] = {}
        for target in spec.targets:
            vector = layer_vectors.get(target)
            if vector is None:
                raise SteerConfigError(f"steer vectors {spec.vectors_path}: no vector for {target} at layer {spec.layer_index}")
            elif tuple(vector.shape) != (hidden_size,):
                raise SteerConfigError(f"steer vector {target} has shape {tuple(vector.shape)}, the talker's hidden size is {hidden_size}")
            elif not bool(torch.isfinite(vector).all()) or float(vector.float().norm()) == 0.0:
                raise SteerConfigError(f"steer vector {target} is zero or not finite")
            else:
                self.target_index[target] = len(directions)
                directions.append(steer_direction(vector, mean_hidden_norm, spec.target_strengths[target]))
        self.spec = spec
        self.layer_index = spec.layer_index
        self.direction_table = torch.stack(directions).to(device)
        self.row_targets = torch.zeros(max_batch_size, dtype=torch.long, device=device)

    @property
    def targets(self) -> tuple[str, ...]:
        return self.spec.targets

    def index_of(self, target: str | None) -> int:
        if target is None:
            return 0
        elif target not in self.target_index:
            raise ValueError(f"steer_emotion must be one of: {', '.join(self.targets)}")
        else:
            return self.target_index[target]

    def stage(self, target_indices: list[int], pin_memory: bool = False) -> None:
        """Rows [0, n) take these targets; later rows (graph padding) none. One host-to-device copy of the whole buffer,
        from pinned memory and non-blocking when the device allows it, as the sampling buffers are staged."""
        capacity = self.row_targets.shape[0]
        if len(target_indices) > capacity:
            raise RuntimeError("Qwen3-TTS steering buffers are too small")
        else:
            pass
        padded = target_indices + [0] * (capacity - len(target_indices))
        self.row_targets.copy_(torch.tensor(padded, dtype=torch.long, pin_memory=pin_memory), non_blocking=pin_memory)

    def apply(self, hidden_states: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return steer_rows(hidden_states, residual, self.direction_table, self.row_targets[: hidden_states.shape[0]])
