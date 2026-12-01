# SPDX-License-Identifier: Apache-2.0
"""Per-request steering of the Qwen3-TTS talker: config checks, the decode-row update, and what an unsteered row keeps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from sglang_omni.models.qwen3_tts.config import Qwen3TTSPipelineConfig
from sglang_omni.models.qwen3_tts.steering import (
    STEER_CONFIG_SCHEMA,
    SteerConfigError,
    Steering,
    read_steer_spec,
    sha256_of_file,
    steer_direction,
    steer_rows,
)

HIDDEN_SIZE = 16
NUM_LAYERS = 4
LAYER_INDEX = 2
TARGETS = ("angry", "happy", "sad", "surprised")


def write_vectors(directory: Path, *, hidden_size: int = HIDDEN_SIZE, zero_target: str | None = None) -> Path:
    generator = torch.Generator().manual_seed(0)
    vectors = {target: torch.randn(hidden_size, generator=generator) for target in TARGETS}
    if zero_target is not None:
        vectors[zero_target] = torch.zeros(hidden_size)
    else:
        pass
    path = directory / "vec.pt"
    torch.save({"layers": [LAYER_INDEX], "v": {LAYER_INDEX: vectors}, "nbar": {LAYER_INDEX: 31.25}, "report": {"rows": 600}}, path)
    return path


def write_config(directory: Path, vectors_path: Path, **overrides: object) -> Path:
    config = {
        "schema": STEER_CONFIG_SCHEMA,
        "vectors": vectors_path.name,
        "vectors_sha256": sha256_of_file(str(vectors_path)),
        "layer": LAYER_INDEX,
        "targets": {
            "happy": {"s": 0.2, "languages": ["Chinese", "English"]},
            "sad": {"s": 0.15, "languages": ["Chinese"]},
            "angry": {"s": 0.25, "languages": ["Chinese"]},
            "surprised": {"s": 0.2, "languages": ["Chinese"]},
        },
    }
    config.update(overrides)
    path = directory / "steer.json"
    path.write_text(json.dumps(config))
    return path


def load_steering(directory: Path, max_batch_size: int = 4) -> Steering:
    spec = read_steer_spec(str(write_config(directory, write_vectors(directory))))
    return Steering(spec, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, max_batch_size=max_batch_size, device=torch.device("cpu"))


def reference_hook(layer_output: torch.Tensor, added: torch.Tensor) -> torch.Tensor:
    """The in-process reference: the decoder layer's full output, steered and renormalized per position in fp32."""
    x = layer_output.float()
    norm_before = x.norm(dim=-1, keepdim=True)
    y = x + added
    y = y * (norm_before / y.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    return y.to(layer_output.dtype)


def test_a_config_is_read_with_its_vector_path_beside_it(tmp_path: Path) -> None:
    vectors_path = write_vectors(tmp_path)
    spec = read_steer_spec(str(write_config(tmp_path, vectors_path)))
    assert spec.vectors_path == str(vectors_path)
    assert spec.layer_index == LAYER_INDEX
    assert spec.targets == TARGETS
    assert spec.target_strengths["sad"] == 0.15
    assert spec.target_languages["happy"] == ("Chinese", "English") and spec.target_languages["sad"] == ("Chinese",)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"schema": "other"}, "schema"),
        ({"extra": 1}, "unknown keys"),
        ({"vectors_sha256": "ABC"}, "64 lowercase hex"),
        ({"layer": -1}, "non-negative"),
        ({"layer": True}, "non-negative"),
        ({"targets": {}}, "at least one target"),
        ({"targets": {"Happy": {"s": 0.2, "languages": ["Chinese"]}}}, "lowercase"),
        ({"targets": {"happy": {"s": 0.0, "languages": ["Chinese"]}}}, "strength"),
        ({"targets": {"happy": {"s": 1.5, "languages": ["Chinese"]}}}, "strength"),
        ({"targets": {"happy": {"s": 0.2}}}, "strength"),
        ({"targets": {"happy": {"s": 0.2, "languages": ["Chinese"], "layer": 3}}}, "strength"),
        ({"targets": {"happy": {"s": 0.2, "languages": []}}}, "languages"),
        ({"targets": {"happy": {"s": 0.2, "languages": ["zh"]}}}, "languages"),
        ({"targets": {"happy": {"s": 0.2, "languages": ["Auto"]}}}, "languages"),
    ],
)
def test_a_bad_config_refuses(tmp_path: Path, override: dict[str, object], message: str) -> None:
    with pytest.raises(SteerConfigError, match=message):
        read_steer_spec(str(write_config(tmp_path, write_vectors(tmp_path), **override)))


def test_a_changed_vector_file_refuses_to_load(tmp_path: Path) -> None:
    vectors_path = write_vectors(tmp_path)
    spec = read_steer_spec(str(write_config(tmp_path, vectors_path)))
    write_vectors(tmp_path, hidden_size=HIDDEN_SIZE + 1)
    with pytest.raises(SteerConfigError, match="sha256"):
        Steering(spec, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, max_batch_size=2, device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("vector_kwargs", "load_kwargs", "message"),
    [
        ({"hidden_size": HIDDEN_SIZE + 1}, {}, "hidden size"),
        ({"zero_target": "sad"}, {}, "zero or not finite"),
        ({}, {"num_layers": LAYER_INDEX}, "outside"),
    ],
)
def test_vectors_that_do_not_fit_the_talker_refuse(
    tmp_path: Path, vector_kwargs: dict[str, object], load_kwargs: dict[str, int], message: str
) -> None:
    spec = read_steer_spec(str(write_config(tmp_path, write_vectors(tmp_path, **vector_kwargs))))
    arguments = {"hidden_size": HIDDEN_SIZE, "num_layers": NUM_LAYERS, "max_batch_size": 2, "device": torch.device("cpu"), **load_kwargs}
    with pytest.raises(SteerConfigError, match=message):
        Steering(spec, **arguments)


def test_a_target_without_a_vector_refuses(tmp_path: Path) -> None:
    targets = {"happy": {"s": 0.2, "languages": ["Chinese"]}, "neutral": {"s": 0.2, "languages": ["Chinese"]}}
    spec = read_steer_spec(str(write_config(tmp_path, write_vectors(tmp_path), targets=targets)))
    with pytest.raises(SteerConfigError, match="no vector for neutral"):
        Steering(spec, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, max_batch_size=2, device=torch.device("cpu"))


def test_the_direction_table_is_the_reference_vector_per_target(tmp_path: Path) -> None:
    steering = load_steering(tmp_path)
    vector_file = torch.load(tmp_path / "vec.pt", weights_only=True)
    assert torch.equal(steering.direction_table[0], torch.zeros(HIDDEN_SIZE))
    for target in TARGETS:
        vector = vector_file["v"][LAYER_INDEX][target].float()
        reference = steering.spec.target_strengths[target] * 31.25 * vector / vector.norm()
        assert torch.equal(steering.direction_table[steering.index_of(target)], reference)
        assert torch.equal(reference, steer_direction(vector, 31.25, steering.spec.target_strengths[target]))


def test_unknown_targets_are_refused_with_the_supported_set(tmp_path: Path) -> None:
    steering = load_steering(tmp_path)
    assert steering.index_of(None) == 0
    with pytest.raises(ValueError, match="must be one of: angry, happy, sad, surprised"):
        steering.index_of("neutral")


def test_a_steered_row_is_the_reference_hook_on_the_full_layer_output(tmp_path: Path) -> None:
    steering = load_steering(tmp_path)
    generator = torch.Generator().manual_seed(1)
    hidden_states = (torch.randn(3, HIDDEN_SIZE, generator=generator) * 4).to(torch.bfloat16)
    residual = (torch.randn(3, HIDDEN_SIZE, generator=generator) * 20).to(torch.bfloat16)
    steering.stage([steering.index_of("happy"), 0, steering.index_of("sad")])
    steered_hidden, steered_residual = steering.apply(hidden_states, residual)
    layer_output = hidden_states + residual
    for row, target in ((0, "happy"), (2, "sad")):
        expected = reference_hook(layer_output[row], steering.direction_table[steering.index_of(target)])
        assert torch.equal(steered_hidden[row], expected)
        assert torch.equal(steered_residual[row], torch.zeros(HIDDEN_SIZE, dtype=torch.bfloat16))
        assert torch.equal(steered_hidden[row] + steered_residual[row], expected)
        assert torch.allclose(expected.float().norm(), layer_output[row].float().norm(), rtol=1e-2)
    assert torch.equal(steered_hidden[1], hidden_states[1])
    assert torch.equal(steered_residual[1], residual[1])


def test_an_unsteered_batch_passes_through_bit_for_bit(tmp_path: Path) -> None:
    steering = load_steering(tmp_path)
    generator = torch.Generator().manual_seed(2)
    hidden_states = torch.randn(4, HIDDEN_SIZE, generator=generator).to(torch.bfloat16)
    residual = torch.randn(4, HIDDEN_SIZE, generator=generator).to(torch.bfloat16)
    steering.stage([0, 0, 0])
    steered_hidden, steered_residual = steering.apply(hidden_states, residual)
    assert torch.equal(steered_hidden, hidden_states) and torch.equal(steered_residual, residual)


def test_staging_clears_rows_past_the_batch_and_refuses_an_oversized_one(tmp_path: Path) -> None:
    steering = load_steering(tmp_path, max_batch_size=4)
    steering.stage([1, 2, 3, 4])
    steering.stage([0, 2])
    assert steering.row_targets.tolist() == [0, 2, 0, 0]
    with pytest.raises(RuntimeError, match="too small"):
        steering.stage([0] * 5)


def test_the_pipeline_config_hands_the_steer_config_to_the_engine_only(tmp_path: Path) -> None:
    config_path = str(write_config(tmp_path, write_vectors(tmp_path)))
    steered = Qwen3TTSPipelineConfig(model_path="model", steer_config=config_path)
    plain = Qwen3TTSPipelineConfig(model_path="model")
    assert steered.stage_factory_kwargs("tts_engine")["steer_config"] == config_path
    assert "steer_config" not in steered.stage_factory_kwargs("preprocessing")
    assert "steer_config" not in plain.stage_factory_kwargs("tts_engine")
    assert steered.resolve_steer_targets() == {"angry": ("Chinese",), "happy": ("Chinese", "English"), "sad": ("Chinese",), "surprised": ("Chinese",)}
    assert plain.resolve_steer_targets() is None


def test_a_vector_file_may_key_its_layers_by_string(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    path = tmp_path / "vec.pt"
    torch.save({"v": {str(LAYER_INDEX): {t: torch.randn(HIDDEN_SIZE, generator=generator) for t in TARGETS}}, "nbar": {str(LAYER_INDEX): 31.25}}, path)
    spec = read_steer_spec(str(write_config(tmp_path, path)))
    steering = Steering(spec, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, max_batch_size=2, device=torch.device("cpu"))
    assert steering.targets == TARGETS

