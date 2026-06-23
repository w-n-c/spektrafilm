#!/usr/bin/env python3
import time
import numpy as np
import sys
from pathlib import Path

# Add src to python path if not already there
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

from spektrafilm.runtime.params_builder import digest_params, init_params
from spektrafilm.runtime.process import simulate

def make_test_params(backend="numpy", spatial=True, stochastic=False):
    params = init_params(film_profile="kodak_portra_400", print_profile="kodak_portra_endura")
    params.settings.backend = backend
    params.debug.deactivate_spatial_effects = not spatial
    params.debug.deactivate_stochastic_effects = not stochastic
    
    if spatial:
        params.camera.lens_blur_um = 10.0
        params.camera.diffusion_filter.active = True
        params.camera.diffusion_filter.strength = 1.0
        
    params.settings.use_enlarger_lut = False
    params.settings.use_scanner_lut = False
    params.io.upscale_factor = 1.0
    params.io.crop = False
    params.camera.auto_exposure = False
    params.camera.exposure_compensation_ev = 0.0
    return digest_params(params)

def run_benchmark(shape, iterations=3, spatial=True):
    print(f"\n--- Benchmarking Image Shape: {shape} (Spatial Effects: {spatial}) ---")
    image = np.random.rand(*shape).astype(np.float64)
    
    # Setup params
    params_cpu = make_test_params("numpy", spatial=spatial)
    
    # --- CPU (NumPy/Numba) ---
    print("CPU Backend:")
    # Warmup
    print("  Warming up Numba JIT compiler...")
    simulate(image, params_cpu)
    
    # Timing
    cpu_times = []
    for i in range(iterations):
        t0 = time.perf_counter()
        out_cpu = simulate(image, params_cpu)
        elapsed = time.perf_counter() - t0
        cpu_times.append(elapsed)
        print(f"    Iteration {i+1}: {elapsed:.4f}s")
    cpu_avg = np.mean(cpu_times)
    print(f"  Average CPU: {cpu_avg:.4f}s")
    
    # --- GPU (JAX) ---
    if not JAX_AVAILABLE:
        print("GPU/JAX Backend: Skipped (JAX not installed)")
        return
        
    params_jax = make_test_params("jax", spatial=spatial)
    # Check if GPU is found
    try:
        gpu_devices = jax.devices("gpu")
        if len(gpu_devices) == 0:
            print("GPU/JAX Backend: Skipped (No GPU detected, JAX running on CPU)")
            return
    except (RuntimeError, ValueError):
        print("GPU/JAX Backend: Skipped (No GPU detected, JAX running on CPU)")
        return
        
    print("GPU/JAX Backend:")
    # Warmup
    print("  Warming up JAX XLA compiler (first-run JIT compile)...")
    out_jax = simulate(image, params_jax)
    # block until ready to ensure accurate compilation profiling
    if hasattr(out_jax, "block_until_ready"):
        out_jax.block_until_ready()
        
    # Timing
    jax_times = []
    for i in range(iterations):
        t0 = time.perf_counter()
        out_jax = simulate(image, params_jax)
        # block until ready to ensure GPU execution is complete
        if hasattr(out_jax, "block_until_ready"):
            out_jax.block_until_ready()
        elapsed = time.perf_counter() - t0
        jax_times.append(elapsed)
        print(f"    Iteration {i+1}: {elapsed:.4f}s")
    jax_avg = np.mean(jax_times)
    print(f"  Average JAX/GPU: {jax_avg:.4f}s")
    
    # Compute stats
    speedup = cpu_avg / jax_avg
    diff = np.abs(np.asarray(out_cpu) - np.asarray(out_jax))
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    print("\n--- Summary ---")
    print(f"  Speedup Factor: {speedup:.2f}x")
    print(f"  Max Pixel Difference: {max_diff:.6e}")
    print(f"  Mean Pixel Difference: {mean_diff:.6e}")
    
    # Return formatted table row
    size_str = f"{shape[0]}x{shape[1]}"
    return f"| {size_str:<12} | {cpu_avg:>9.4f}s | {jax_avg:>9.4f}s | {speedup:>8.2f}x | {max_diff:>12.2e} |"

def main():
    print("==================================================")
    print("         Spektrafilm Backend Benchmarker          ")
    print("==================================================")
    
    if not JAX_AVAILABLE:
        print("Warning: JAX is not installed. You will only be able to run CPU benchmarks.")
        
    results = []
    
    # Benchmark different resolutions
    # 1. Preview size
    res = run_benchmark((640, 640, 3), iterations=3, spatial=True)
    if res:
        results.append(res)
        
    # 2. Medium resolution (approx 2.4 MP)
    res = run_benchmark((1920, 1280, 3), iterations=3, spatial=True)
    if res:
        results.append(res)
        
    # 3. High resolution (approx 6 MP)
    res = run_benchmark((3000, 2000, 3), iterations=3, spatial=True)
    if res:
        results.append(res)
        
    if results:
        print("\n" + "="*60)
        print("                 BENCHMARK RESULTS                ")
        print("="*60)
        print("| Resolution   | CPU Time   | JAX GPU    | Speedup  | Max Error    |")
        print("|--------------|------------|------------|----------|--------------|")
        for row in results:
            print(row)
        print("="*60)

if __name__ == "__main__":
    main()
