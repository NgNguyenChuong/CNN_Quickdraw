import time
import numpy as np
import torch


def benchmark_model(
    model,
    input_shape=(1, 1, 28, 28),
    warmup=20,
    runs=100
):

    model = model.cpu()
    model.eval()

    dummy_input = torch.randn(input_shape)

    latencies = []

    with torch.inference_mode():

        # Warm-up
        for _ in range(warmup):
            model(dummy_input)

        # Benchmark
        for _ in range(runs):

            start = time.perf_counter()

            model(dummy_input)

            end = time.perf_counter()

            latency_ms = (end - start) * 1000

            latencies.append(latency_ms)

    return {
        "mean_latency_ms": float(
            np.mean(latencies)
        ),
        "p50_latency_ms": float(
            np.percentile(latencies, 50)
        ),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "p99_latency_ms": float(
            np.percentile(latencies, 99)
        )
    }