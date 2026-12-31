# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch
from torch import nn

from vllm_ascend.models.minimax_m3 import minimax_m3_vl
from vllm_ascend.models.minimax_m3.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration


def _new_model_without_loading() -> MiniMaxM3SparseForConditionalGeneration:
    """Create a shell model so the QuaRot helpers can be tested on CPU."""
    model = MiniMaxM3SparseForConditionalGeneration.__new__(MiniMaxM3SparseForConditionalGeneration)
    nn.Module.__init__(model)
    model.vision_tower = nn.Module()
    model.vision_tower.multi_modal_projector = nn.Module()
    return model


def test_mm_rotation_detection_checks_projector_rot_proj() -> None:
    model = _new_model_without_loading()
    assert not model._mm_rotation_handled_by_model()

    model.vision_tower.multi_modal_projector.rot_proj = nn.Linear(2, 2, bias=False)
    assert model._mm_rotation_handled_by_model()


def test_load_quarot_rotation_skips_when_projector_already_rotates(monkeypatch) -> None:
    model = _new_model_without_loading()
    model.vision_tower.multi_modal_projector.rot_proj = nn.Linear(2, 2, bias=False)
    monkeypatch.setattr(minimax_m3_vl, "get_rotation_path", lambda vllm_config: "quarot.safetensors")

    def _unexpected_load(path):
        raise AssertionError("rotation matrix should not be loaded when the projector already rotates")

    monkeypatch.setattr(minimax_m3_vl, "get_rotation_matrix", _unexpected_load)
    assert model._load_quarot_rotation(object()) is None


def test_load_quarot_rotation_rotates_when_weights_not_rotated(monkeypatch) -> None:
    model = _new_model_without_loading()
    rotation = torch.eye(2)
    monkeypatch.setattr(minimax_m3_vl, "get_rotation_path", lambda vllm_config: "quarot.safetensors")
    monkeypatch.setattr(minimax_m3_vl, "get_rotation_matrix", lambda path: rotation)
    loaded = model._load_quarot_rotation(object())
    torch.testing.assert_close(loaded, rotation.float().contiguous())


def test_load_quarot_rotation_skips_unrotated_weights(monkeypatch) -> None:
    model = _new_model_without_loading()
    monkeypatch.setattr(minimax_m3_vl, "get_rotation_path", lambda vllm_config: None)

    def _unexpected_load(path):
        raise AssertionError("rotation matrix should not be loaded for an unrotated checkpoint")

    monkeypatch.setattr(minimax_m3_vl, "get_rotation_matrix", _unexpected_load)
    assert model._load_quarot_rotation(object()) is None


def test_apply_quarot_rotation_handles_nested_outputs() -> None:
    model = _new_model_without_loading()
    model._quarot_rotation = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    embeds = torch.tensor([[1.0, 2.0]])
    rotated = model._apply_quarot_rotation((embeds, [embeds]))
    torch.testing.assert_close(rotated[0], torch.tensor([[2.0, 1.0]]))
    torch.testing.assert_close(rotated[1][0], torch.tensor([[2.0, 1.0]]))
