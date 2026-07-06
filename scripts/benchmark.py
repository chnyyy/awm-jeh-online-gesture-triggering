"""
Benchmark script to measure model speed and efficiency.
"""

import os
import sys
import time
import torch
import yaml
import argparse
import numpy as np
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model


def count_parameters(model):
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_inference_time(model, input_shape, device, num_runs=100, warmup=10):
    """Measure inference time."""
    model.eval()

    random_input = torch.randn(*input_shape).to(device)

    # Warmup
    print("Warming up...")
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(random_input)

    # Synchronize for accurate timing
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # Measure
    print(f"Measuring inference time over {num_runs} runs...")
    times = []

    with torch.no_grad():
        for _ in tqdm(range(num_runs)):
            start = time.time()
            _ = model(random_input)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            end = time.time()
            times.append(end - start)

    times = np.array(times)
    return {
        'mean': times.mean(),
        'std': times.std(),
        'min': times.min(),
        'max': times.max(),
        'median': np.median(times)
    }


def measure_throughput(model, batch_size, input_shape, device, duration=10):
    """Measure throughput (samples/second)."""
    model.eval()

    full_shape = (batch_size,) + input_shape[1:]
    random_input = torch.randn(*full_shape).to(device)

    print(f"Measuring throughput for {duration} seconds...")

    num_batches = 0
    start_time = time.time()

    with torch.no_grad():
        while time.time() - start_time < duration:
            _ = model(random_input)
            num_batches += 1

            if device.type == 'cuda':
                torch.cuda.synchronize()

    elapsed = time.time() - start_time
    total_samples = num_batches * batch_size
    throughput = total_samples / elapsed

    return {
        'throughput': throughput,
        'batches_processed': num_batches,
        'elapsed_time': elapsed
    }


def estimate_memory(model, input_shape, device):
    """Estimate memory usage."""
    if device.type != 'cuda':
        return None

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    random_input = torch.randn(*input_shape).to(device)

    # Forward pass
    model.eval()
    with torch.no_grad():
        _ = model(random_input)

    peak_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB

    return {
        'peak_memory_mb': peak_memory,
        'peak_memory_gb': peak_memory / 1024
    }


def benchmark_model(config_path, input_shape=(1, 16, 3, 112, 112)):
    """
    Run complete benchmark.

    Args:
        config_path: Path to config file
        input_shape: Input tensor shape (B, T, C, H, W)
    """
    print("="*60)
    print("AWM-JEH Benchmark")
    print("="*60)

    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")

    # Build model
    print("\nBuilding model...")
    model = build_model(config).to(device)

    # 1. Parameter count
    print("\n" + "-"*60)
    print("1. Model Size")
    print("-"*60)
    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size (MB): {total_params * 4 / 1024**2:.2f}")  # Assuming float32

    # 2. Inference time
    print("\n" + "-"*60)
    print("2. Inference Time")
    print("-"*60)
    print(f"Input shape: {input_shape}")
    timing_results = measure_inference_time(model, input_shape, device, num_runs=100)
    print(f"Mean: {timing_results['mean']*1000:.2f} ms")
    print(f"Std: {timing_results['std']*1000:.2f} ms")
    print(f"Min: {timing_results['min']*1000:.2f} ms")
    print(f"Max: {timing_results['max']*1000:.2f} ms")
    print(f"Median: {timing_results['median']*1000:.2f} ms")
    print(f"FPS: {1/timing_results['mean']:.2f}")

    # 3. Throughput
    print("\n" + "-"*60)
    print("3. Throughput")
    print("-"*60)
    for batch_size in [1, 4, 8, 16]:
        throughput_results = measure_throughput(model, batch_size, input_shape, device, duration=5)
        print(f"Batch size {batch_size}: {throughput_results['throughput']:.2f} samples/sec")

    # 4. Memory usage
    if device.type == 'cuda':
        print("\n" + "-"*60)
        print("4. Memory Usage")
        print("-"*60)
        memory_results = estimate_memory(model, input_shape, device)
        print(f"Peak memory: {memory_results['peak_memory_mb']:.2f} MB ({memory_results['peak_memory_gb']:.3f} GB)")

    # 5. Summary
    print("\n" + "="*60)
    print("Benchmark Summary")
    print("="*60)
    print(f"Model: {config['model'].get('name', 'AWM-JEH')}")
    print(f"Parameters: {total_params:,}")
    print(f"Inference time: {timing_results['mean']*1000:.2f} ms")
    print(f"FPS: {1/timing_results['mean']:.2f}")
    print(f"Throughput (batch=16): ~{throughput_results['throughput']:.0f} samples/sec")
    if device.type == 'cuda':
        print(f"Peak memory: {memory_results['peak_memory_mb']:.0f} MB")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Benchmark AWM-JEH')
    parser.add_argument('--config', type=str, default='configs/test_config.yaml',
                       help='Config file path')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size')
    parser.add_argument('--num_frames', type=int, default=16,
                       help='Number of frames')
    parser.add_argument('--image_size', type=int, default=112,
                       help='Image size')

    args = parser.parse_args()

    input_shape = (args.batch_size, args.num_frames, 3, args.image_size, args.image_size)
    benchmark_model(args.config, input_shape)


if __name__ == '__main__':
    main()
