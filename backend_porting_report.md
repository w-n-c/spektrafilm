# Spektrafilm Dynamic Backend Implementation and Verification Report

This report outlines the implementation of the JAX-backed GPU acceleration pipeline for physical analog photography emulation in `spektrafilm`, details recent test suite bug fixes, and provides instructions for testing and benchmarking across different backend configurations.

---

## 1. Architectural Overview of JAX Porting

The previous agent port implemented a dynamic backend architecture to allow executing the simulator either on the CPU (via NumPy/Numba) or on the GPU (via JAX/XLA) depending on the configuration.

```mermaid
graph TD
    A[SimulationPipeline] --> B[backend.py: get_backend]
    B -->|numpy| C[CPU Execution via numpy/numba]
    B -->|jax| D[GPU Execution via jax.numpy/XLA]
    C --> E[spektrafilm.model.*]
    D --> F[spektrafilm.jax_model.*]
```

### Key Components:
- **Backend Selection**: [backend.py](file:///home/w-n-c/code/spektrafilm/src/spektrafilm/runtime/backend.py) checks if JAX and an active GPU device are present.
- **Pipeline Data Routing**: [pipeline.py](file:///home/w-n-c/code/spektrafilm/src/spektrafilm/runtime/pipeline.py) copies inputs to GPU memory using `jax.device_put` if JAX is selected, and retrieves output back to NumPy via `np.asarray` at the scan boundary.
- **Dynamic Module Dispatch**: The stage drivers—[filming.py](file:///home/w-n-c/code/spektrafilm/src/spektrafilm/runtime/stages/filming.py), [printing.py](file:///home/w-n-c/code/spektrafilm/src/spektrafilm/runtime/stages/printing.py), and [scanning.py](file:///home/w-n-c/code/spektrafilm/src/spektrafilm/runtime/stages/scanning.py)—resolve math functions dynamically at instance initialization based on the active backend (mapping NumPy or JAX modules under an aliased `self._xp` namespace).

---

## 2. Summary of Changes and Bug Fixes

We resolved several broken unit tests caused by missing mocks, schema changes, and GUI refactoring:

### A. Filming Stage Mocking
- **File Modified**: [test_filming_stage.py](file:///home/w-n-c/code/spektrafilm/tests/test_filming_stage.py)
- **Problem**: The dynamic module dispatch inside `FilmingStage` replaces module-level imports with instance attributes (e.g. `self._xp` and `self._rgb_to_raw_hanatos2025`). This broke tests bypassing `__init__` via `object.__new__`.
- **Solution**: Explicitly configured `_xp`, `_backend`, and `_rgb_to_raw_hanatos2025` directly on the dummy `stage` object in the test.

### B. LUT Mode Parameter Guard
- **File Modified**: [test_lut_mode.py](file:///home/w-n-c/code/spektrafilm/tests/test_lut_mode.py)
- **Problem**: The regression guard test was asserting on `p.film_render.grain.mult_usm_amount`, which does not exist on `GrainParams` in [params_schema.py](file:///home/w-n-c/code/spektrafilm/src/spektrafilm/runtime/params_schema.py).
- **Solution**: Removed the stale `mult_usm_amount` assertion.

### C. GUI Layout Tracking
- **File Modified**: [test_layout.py](file:///home/w-n-c/code/spektrafilm/tests/gui/test_layout.py)
- **Problem**: The GUI refactoring caused `build_controls_panel` to return a `QWidget` layout container instead of the `QTabWidget` panel itself, breaking tab assertions. Also, a call to `addWidget(panel, 1)` passed a second parameter which `FakeVBoxLayout` did not accept.
- **Solution**: Updated `FakeVBoxLayout` to track and append added child widgets, and updated the test to retrieve the first child widget from the layout.

---

## 3. Testing and Benchmarking Guide

### CPU Simulation (Without JAX)
This is the default configuration. To run simulations or tests using NumPy:
1. Ensure `SettingsParams.backend` is set to `"numpy"` (which is the default).
2. Run unit and integration tests:
   ```bash
   uv run pytest
   ```

### CPU Simulation (With JAX Fallback)
If JAX is installed but no GPU is detected, [backend.py](file:///home/w-n-c/code/spektrafilm/src/spektrafilm/runtime/backend.py) falls back automatically to `"numpy"` (CPU/NumPy) for safety.
If you wish to force JAX execution on the CPU:
1. Modify `GPU_AVAILABLE` check in [backend.py](file:///home/w-n-c/code/spektrafilm/src/spektrafilm/runtime/backend.py) to ignore the GPU requirement.
2. Set `settings.backend = "jax"`.

### GPU Simulation (With JAX)
If executing on a GPU-enabled system with CUDA and JAX configured:
1. Set the backend settings to `"jax"`:
   ```python
   params.settings.backend = "jax"
   ```
2. Run equivalence tests to confirm mathematical match with CPU baseline within floating point precision limits:
   ```bash
   uv run pytest tests/test_jax_equivalence.py
   ```

### Benchmarking Strategies
The script [benchmark_backends.py](file:///home/w-n-c/code/spektrafilm/scripts/benchmark_backends.py) provides a direct performance comparison between CPU (Numba-JIT compiler) and GPU (JAX-XLA compiler) across various image resolutions:
- Run the benchmark script:
  ```bash
  uv run python scripts/benchmark_backends.py
  ```
- The benchmark runs iterations on preview (640x640), medium (1920x1280), and high (3000x2000) resolutions, producing a markdown summary table of performance timings and GPU speedup factors.
