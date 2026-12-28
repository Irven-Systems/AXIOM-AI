from __future__ import annotations

from kriya.core.memory_calibration import estimate_memory, make_memory_observation, memory_config_fingerprint


MODEL = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 8,
    "intermediate_size": 12,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "vocab_size": 8,
    "tie_word_embeddings": False,
}
TRAINING = {"sequence_length": 16, "batch_size": 1, "lora_rank": 4, "backend": "cuda"}
HARDWARE = {
    "os_name": "Linux",
    "architecture": "x86_64",
    "cpu_cores": 8,
    "ram_gb": 32,
    "gpu_name": "Example GPU",
    "vram_gb": 16,
    "cuda_available": True,
}


def _observation(measured: int, *, sequence_length: int = 16, gpu_name: str = "Example GPU") -> dict[str, object]:
    model = dict(MODEL)
    training = {**TRAINING, "sequence_length": sequence_length}
    hardware = {**HARDWARE, "gpu_name": gpu_name}
    report = estimate_memory(model, training, hardware)
    return make_memory_observation(
        model_config=model,
        training_config=training,
        hardware=hardware,
        memory_measurement={
            "kind": "measured",
            "device": "cuda:0",
            "peak_allocated_bytes": measured,
            "peak_reserved_bytes": measured + 1024,
            "source": "torch.cuda allocator high-water marks",
        },
        estimated_peak_bytes=report.estimated_peak_bytes,
    )


def test_estimate_is_architecture_aware_and_keeps_estimated_values_explicit() -> None:
    report = estimate_memory(MODEL, TRAINING, HARDWARE)

    assert report.architecture == "LlamaForCausalLM"
    assert report.parameter_count == 632
    assert report.parameter_count_method == "analytic transformer architecture estimate"
    assert report.estimated_peak_bytes is not None
    assert report.measured_peak_median_bytes is None
    assert report.calibration_status.startswith("unavailable:")
    assert report.calibration_sample_count == 0
    assert report.prediction_interval is not None
    assert report.prediction_interval.method.startswith("uncalibrated heuristic")
    assert 0 <= report.prediction_interval.lower_bytes <= report.estimated_peak_bytes
    assert report.estimated_peak_bytes <= report.prediction_interval.upper_bytes
    assert report.conservative_upper_bound_bytes >= report.prediction_interval.upper_bytes
    assert report.components_bytes["base_weights"] > 0
    assert any("planning heuristic" in item for item in report.assumptions)


def test_exact_hardware_and_config_observations_calibrate_descriptive_interval() -> None:
    observations = [_observation(1_100_000_000), _observation(1_200_000_000), _observation(1_300_000_000)]

    report = estimate_memory(MODEL, TRAINING, HARDWARE, observations)

    assert report.calibration_status == "calibrated_exact_hardware_config"
    assert report.calibration_sample_count == 3
    assert report.measured_peak_median_bytes == 1_200_000_000
    assert report.prediction_interval is not None
    assert report.prediction_interval.sample_count == 3
    assert "descriptive" in report.prediction_interval.method
    assert 0 <= report.prediction_interval.lower_bytes <= report.prediction_interval.upper_bytes
    assert report.conservative_upper_bound_bytes >= report.prediction_interval.upper_bytes
    assert report.out_of_distribution is False


def test_config_fingerprint_invalidates_old_samples_and_marks_out_of_range_shape_ood() -> None:
    observations = [_observation(1_100_000_000), _observation(1_200_000_000)]
    different_shape = {**TRAINING, "sequence_length": 64}

    report = estimate_memory(MODEL, different_shape, HARDWARE, observations)

    assert report.calibration_sample_count == 0
    assert report.measured_peak_median_bytes is None
    assert report.config_fingerprint != observations[0]["config_fingerprint"]
    assert report.out_of_distribution is True
    assert any("sequence_length=64" in reason for reason in report.out_of_distribution_reasons)
    assert report.calibration_status.startswith("out_of_distribution:")


def test_hardware_mismatch_does_not_reuse_calibration() -> None:
    observations = [_observation(1_100_000_000)]
    other_hardware = {**HARDWARE, "gpu_name": "Different GPU"}

    report = estimate_memory(MODEL, TRAINING, other_hardware, observations)

    assert report.calibration_sample_count == 0
    assert report.out_of_distribution is True
    assert any("hardware fingerprint" in reason for reason in report.out_of_distribution_reasons)


def test_backend_and_device_mismatch_do_not_reuse_calibration() -> None:
    cuda_training = {**TRAINING, "backend": "cuda", "device": "cuda:0"}
    mps_training = {**TRAINING, "backend": "mps", "device": "mps"}
    cuda_report = estimate_memory(MODEL, cuda_training, HARDWARE)
    observation = make_memory_observation(
        model_config=MODEL,
        training_config=cuda_training,
        hardware=HARDWARE,
        memory_measurement={
            "device": "cuda:0",
            "peak_allocated_bytes": 1_100_000_000,
            "source": "test CUDA allocator peak",
        },
        estimated_peak_bytes=cuda_report.estimated_peak_bytes,
    )

    report = estimate_memory(MODEL, mps_training, HARDWARE, [observation])

    assert memory_config_fingerprint(MODEL, cuda_training, HARDWARE) != memory_config_fingerprint(
        MODEL, mps_training, HARDWARE
    )
    assert report.calibration_sample_count == 0
    assert report.measured_peak_median_bytes is None


def test_invalid_telemetry_is_ignored_and_missing_architecture_is_unavailable() -> None:
    report = estimate_memory(
        {"model_type": "unknown"},
        TRAINING,
        HARDWARE,
        [{"hardware_fingerprint": "bad", "measured_peak_bytes": True}],
    )

    assert report.estimated_peak_bytes is None
    assert report.conservative_upper_bound_bytes is None
    assert report.prediction_interval is None
    assert report.calibration_sample_count == 0
    assert report.calibration_status.startswith("unavailable:")
