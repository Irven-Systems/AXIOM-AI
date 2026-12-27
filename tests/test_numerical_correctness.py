from __future__ import annotations

import math

import pytest


def _runtime(torch):
    from kriya.core.native_engine import NativeLlamaConfig, NativeLlamaRuntime

    config = NativeLlamaConfig.from_mapping(
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 8,
            "intermediate_size": 12,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "vocab_size": 8,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000.0,
            "bos_token_id": 1,
            "tie_word_embeddings": False,
        }
    )
    weights = {"model.embed_tokens.weight": torch.zeros((8, 8))}
    return NativeLlamaRuntime(config, weights, torch, torch.device("cpu"))


def test_default_rope_is_norm_preserving_and_inverse_at_negative_positions() -> None:
    torch = pytest.importorskip("torch")
    runtime = _runtime(torch)
    generator = torch.Generator().manual_seed(2026)
    values = torch.randn((2, 3, 5, 4), generator=generator)
    positions = torch.tensor([0, 1, 7, 15, 31], dtype=torch.long)

    rotated = runtime._apply_rope(values, positions)
    restored = runtime._apply_rope(rotated, -positions)

    assert torch.isfinite(rotated).all().item()
    assert torch.allclose(
        torch.linalg.vector_norm(rotated, dim=-1),
        torch.linalg.vector_norm(values, dim=-1),
        atol=2e-6,
        rtol=2e-6,
    )
    assert torch.allclose(restored, values, atol=2e-6, rtol=2e-6)


def test_rms_norm_matches_independent_reference_and_zero_is_finite() -> None:
    torch = pytest.importorskip("torch")
    runtime = _runtime(torch)
    hidden = torch.tensor(
        [[[1.0, -2.0, 3.0, -4.0], [0.0, 0.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    weight = torch.tensor([0.5, 1.0, 1.5, -1.0], dtype=torch.float32)

    actual = runtime._rms_norm(hidden, weight)
    mean_square = sum((float(value) ** 2) for value in hidden[0, 0]) / 4
    scale = 1.0 / math.sqrt(mean_square + runtime.config.rms_norm_eps)
    expected_first = hidden[0, 0] * scale * weight

    assert torch.allclose(actual[0, 0], expected_first, atol=2e-6, rtol=2e-6)
    assert torch.equal(actual[0, 1], torch.zeros_like(actual[0, 1]))
    assert torch.isfinite(actual).all().item()


@pytest.mark.parametrize("force_manual", [False, True])
def test_gqa_matches_explicit_reference_for_unequal_query_and_kv_lengths(
    force_manual: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    runtime = _runtime(torch)
    generator = torch.Generator().manual_seed(41)
    query = torch.randn((2, 8, 3, 4), generator=generator)
    key = torch.randn((2, 2, 5, 4), generator=generator)
    value = torch.randn((2, 2, 5, 4), generator=generator)

    if force_manual:
        monkeypatch.setattr(
            torch.nn.functional, "scaled_dot_product_attention", None
        )

    actual = runtime._attention(query, key, value, blocked_mask=None)
    expanded_key = key.repeat_interleave(4, dim=1)
    expanded_value = value.repeat_interleave(4, dim=1)
    scores = torch.matmul(query, expanded_key.transpose(-2, -1)) / math.sqrt(4)
    probabilities = torch.softmax(scores, dim=-1)
    expected = torch.matmul(probabilities, expanded_value)

    assert tuple(actual.shape) == (2, 8, 3, 4)
    assert torch.isfinite(actual).all().item()
    assert torch.allclose(actual, expected, atol=2e-5, rtol=1e-4)


def test_adapter_rank_memory_formula_handles_multiple_projection_shapes() -> None:
    from kriya.core.adapter_allocation import (
        AdapterTargetShape,
        plan_adapter_allocation,
    )

    plan = plan_adapter_allocation(
        [
            AdapterTargetShape("q_proj", 4, 6, copies=2),
            AdapterTargetShape("o_proj", 6, 4),
        ],
        remaining_memory_bytes=1_850,
        minimum_rank=1,
        preferred_rank=3,
        parameter_bytes=2,
        gradient_bytes=4,
        optimizer_state_bytes=8,
        safety_factor=1.5,
    )

    # Per rank: (4 + 6) * 2 q-projection copies + (6 + 4) o projection.
    # The estimate then includes 14 state bytes per parameter and a 1.5x reserve.
    assert [estimate.trainable_parameters for estimate in plan.rank_estimates] == [
        30,
        60,
        90,
    ]
    assert [
        estimate.estimated_training_state_bytes for estimate in plan.rank_estimates
    ] == [630, 1_260, 1_890]
    assert [estimate.fits_budget for estimate in plan.rank_estimates] == [
        True,
        True,
        False,
    ]
    assert plan.selected_rank == 2
