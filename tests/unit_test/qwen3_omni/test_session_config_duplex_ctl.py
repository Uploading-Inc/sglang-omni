# SPDX-License-Identifier: Apache-2.0
"""Uploading-Inc fork: the duplex-controller Session profile is the Smart Turn A100 profile with one stage factory
changed, and the controller's own feedback edges."""

from pathlib import Path

from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import resolve_stage_typed_kwargs
from sglang_omni.models.qwen3_omni.config import (
    DUPLEX_CTL_FACTORY,
    Qwen3OmniDuplexCtlSessionPipelineConfig,
    Qwen3OmniSessionPipelineConfig,
)
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.proto.streams import SESSION_CONTROL

EXAMPLES = Path(__file__).resolve().parents[3] / "examples/qwen3_omni"


def load(name: str):
    return ConfigManager.from_file(str(EXAMPLES / name)).config


def stage(config, name: str):
    return next(s for s in config.stages if s.name == name)


def test_only_the_turn_detection_factory_differs_from_the_smart_turn_profile() -> None:
    ctl, semantic = load("session_a100_duplex_ctl.yaml"), load("session_a100_semantic.yaml")
    assert isinstance(ctl, Qwen3OmniDuplexCtlSessionPipelineConfig)
    assert stage(ctl, "turn_detection").factory_path == DUPLEX_CTL_FACTORY == "omni.serve.duplex_node.create_scheduler"
    assert stage(semantic, "turn_detection").factory_path != DUPLEX_CTL_FACTORY
    for name in ("vad", "thinker", "talker_ar", "code2wav", "dialog"):
        a, b = stage(ctl, name), stage(semantic, name)
        assert (a.factory_path, a.process, a.gpu) == (b.factory_path, b.process, b.gpu), name
    td_a, td_b = stage(ctl, "turn_detection"), stage(semantic, "turn_detection")
    assert (td_a.name, td_a.process, td_a.terminal) == (td_b.name, td_b.process, td_b.terminal)
    assert ctl.session_ports() == semantic.session_ports()


def test_the_controller_gets_only_its_own_fields_and_reads_the_reply_on_feedback_edges() -> None:
    ctl = load("session_a100_duplex_ctl.yaml")
    assert resolve_stage_typed_kwargs(stage(ctl, "turn_detection")) == {"device": "cuda", "hybrid": True}
    graph = ctl.session_graph()
    assert graph.reading_nodes("vad", SESSION_CONTROL) == ("turn_detection",)
    assert graph.reading_nodes("turn_detection", SESSION_CONTROL) == ("dialog",)
    assert "turn_detection" in graph.reading_nodes("qwen_omni", SESSION_CONTROL)    # turn.started / done / interrupted


def test_the_class_resolves_by_name_and_as_a_variant() -> None:
    by_name = PIPELINE_CONFIG_REGISTRY.get_config_cls_by_name("Qwen3OmniDuplexCtlSessionPipelineConfig")
    assert by_name is Qwen3OmniDuplexCtlSessionPipelineConfig
    assert issubclass(by_name, Qwen3OmniSessionPipelineConfig)
