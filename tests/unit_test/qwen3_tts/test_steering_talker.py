# SPDX-License-Identifier: Apache-2.0
"""Steering inside the Qwen3-TTS talker: the decode forward, the per-row staging and the request's target index."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang_omni.models.qwen3_tts.request_builders import (
    Qwen3TTSSGLangRequestData,
    resolve_steer_target_index,
)
from sglang_omni.models.qwen3_tts.sglang_model import (
    Qwen3TTSTalker,
    Qwen3TTSTalkerTextModel,
)
from sglang_omni.models.qwen3_tts.steering import Steering, read_steer_spec
from tests.unit_test.qwen3_tts.test_steering import (
    HIDDEN_SIZE,
    LAYER_INDEX,
    NUM_LAYERS,
    write_config,
    write_vectors,
)


class ShiftLayer(nn.Module):
    """A decoder layer stand-in with SGLang's (hidden, residual) contract and a fused add at its input."""

    def __init__(self, layer_offset: float) -> None:
        super().__init__()
        self.layer_offset = layer_offset

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: SimpleNamespace,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states if residual is None else hidden_states + residual
        return residual * 0.5 + self.layer_offset, residual


class AddNorm(nn.Module):
    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if residual is None:
            return hidden_states
        else:
            return hidden_states + residual, residual


def make_text_model(steering: Steering | None) -> Qwen3TTSTalkerTextModel:
    model = Qwen3TTSTalkerTextModel.__new__(Qwen3TTSTalkerTextModel)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList([ShiftLayer(float(index)) for index in range(NUM_LAYERS)])
    model.start_layer, model.end_layer = 0, NUM_LAYERS
    model.norm = AddNorm()
    model.decode_feedback_embedding = nn.Embedding(4, HIDDEN_SIZE)
    model.steering = steering
    return model


def load_steering(directory: Path) -> Steering:
    spec = read_steer_spec(str(write_config(directory, write_vectors(directory))))
    return Steering(spec, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, max_batch_size=4, device=torch.device("cpu"))


def forward_batch(is_decode: bool) -> SimpleNamespace:
    return SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: is_decode))


def test_decode_steers_only_the_configured_layer_and_rows(tmp_path: Path) -> None:
    steering = load_steering(tmp_path)
    steering.stage([steering.index_of("happy"), 0])
    plain, steered = make_text_model(None), make_text_model(steering)
    steered.decode_feedback_embedding.weight.data.copy_(plain.decode_feedback_embedding.weight.data)
    row_ids = torch.tensor([0, 1])
    positions = torch.zeros(2, dtype=torch.long)
    with torch.no_grad():
        plain_output = plain(row_ids, positions, forward_batch(True))
        steered_output = steered(row_ids, positions, forward_batch(True))
        layer_input = plain.decode_feedback_embedding(row_ids)
        hidden_states, residual = None, None
        for index, layer in enumerate(plain.layers):
            hidden_states, residual = layer(positions, layer_input if hidden_states is None else hidden_states, None, residual)
            if index == LAYER_INDEX:
                hidden_states, residual = steering.apply(hidden_states, residual)
            else:
                pass
    assert torch.equal(steered_output[1], plain_output[1])
    assert torch.equal(steered_output[0], (hidden_states + residual)[0])
    assert not torch.equal(steered_output[0], plain_output[0])


def test_prefill_is_never_steered(tmp_path: Path) -> None:
    steering = load_steering(tmp_path)
    steering.stage([steering.index_of("sad"), steering.index_of("sad")])
    plain, steered = make_text_model(None), make_text_model(steering)
    input_embeds = torch.randn(5, HIDDEN_SIZE)
    positions = torch.arange(5)
    with torch.no_grad():
        assert torch.equal(
            steered(torch.zeros(5, dtype=torch.long), positions, forward_batch(False), input_embeds=input_embeds),
            plain(torch.zeros(5, dtype=torch.long), positions, forward_batch(False), input_embeds=input_embeds),
        )


def make_staging_talker(steering: Steering | None, max_batch_size: int = 4) -> Qwen3TTSTalker:
    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    nn.Module.__init__(talker)
    talker.config = SimpleNamespace(code_predictor_config=SimpleNamespace(vocab_size=2048))
    talker.steering = steering
    talker.decode_prep_rids, talker.decode_prep_epoch = None, 0
    talker.semantic_sampling_seed_tensor = torch.zeros(max_batch_size, dtype=torch.long)
    talker.sub_temperature_tensor = torch.zeros(max_batch_size)
    talker.sub_top_p_tensor = torch.ones(max_batch_size)
    talker.sub_top_k_tensor = torch.zeros(max_batch_size, dtype=torch.long)
    talker.sub_sampling_seed_tensor = torch.zeros(max_batch_size, dtype=torch.long)
    talker.sub_do_sample_tensor = torch.zeros(max_batch_size, dtype=torch.bool)
    return talker


def scheduler_requests(target_indices: list[int]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(request_id=f"r{row}", data=Qwen3TTSSGLangRequestData(req=None, steer_target_index=target_index))
        for row, target_index in enumerate(target_indices)
    ]


def test_decode_buffers_stage_each_rows_target(tmp_path: Path) -> None:
    steering = load_steering(tmp_path)
    talker = make_staging_talker(steering)
    talker.prepare_decode_buffers(scheduler_requests([0, steering.index_of("angry"), 0]))
    assert steering.row_targets.tolist() == [0, steering.index_of("angry"), 0, 0]
    talker.prepare_decode_buffers(scheduler_requests([0]))
    assert steering.row_targets.tolist() == [0, 0, 0, 0]


def test_a_server_without_steering_stages_nothing() -> None:
    talker = make_staging_talker(None)
    talker.prepare_decode_buffers(scheduler_requests([0, 0]))
    assert talker.steering is None


def test_a_request_target_resolves_against_the_engines_steering(tmp_path: Path) -> None:
    steering = load_steering(tmp_path)
    assert resolve_steer_target_index(SimpleNamespace(steering=steering), None) == 0
    assert resolve_steer_target_index(SimpleNamespace(steering=steering), "surprised") == steering.index_of("surprised")
    with pytest.raises(ValueError, match="must be one of"):
        resolve_steer_target_index(SimpleNamespace(steering=steering), "fearful")
    with pytest.raises(ValueError, match="steer config"):
        resolve_steer_target_index(SimpleNamespace(steering=None), "happy")
    assert resolve_steer_target_index(SimpleNamespace(steering=None), None) == 0
