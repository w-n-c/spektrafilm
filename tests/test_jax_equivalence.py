import numpy as np
import pytest
from spektrafilm.runtime.process import simulate
from .conftest import make_fast_test_params

# Skip entire module if JAX is not installed
pytest.importorskip("jax")


def test_jax_numpy_equivalence_fast_params(small_rgb_image):
    """
    Test equivalence with spatial and stochastic effects deactivated.
    Expected to yield near-exact matching results.
    """
    params_cpu = make_fast_test_params()
    params_cpu.settings.backend = "numpy"
    
    params_jax = make_fast_test_params()
    params_jax.settings.backend = "jax"
    
    out_cpu = simulate(small_rgb_image, params_cpu)
    out_jax = simulate(small_rgb_image, params_jax)
    
    np.testing.assert_allclose(out_cpu, out_jax, rtol=1e-3, atol=1e-3)


def test_jax_numpy_equivalence_spatial_params(small_rgb_image):
    """
    Test equivalence with spatial effects (lens blur, diffusion/halation) activated.
    """
    params_cpu = make_fast_test_params()
    params_cpu.settings.backend = "numpy"
    params_cpu.debug.deactivate_spatial_effects = False
    params_cpu.camera.lens_blur_um = 10.0
    params_cpu.camera.diffusion_filter.active = True
    params_cpu.camera.diffusion_filter.strength = 1.0
    
    params_jax = make_fast_test_params()
    params_jax.settings.backend = "jax"
    params_jax.debug.deactivate_spatial_effects = False
    params_jax.camera.lens_blur_um = 10.0
    params_jax.camera.diffusion_filter.active = True
    params_jax.camera.diffusion_filter.strength = 1.0
    
    out_cpu = simulate(small_rgb_image, params_cpu)
    out_jax = simulate(small_rgb_image, params_jax)
    
    # Slight edge differences are expected due to padding/reflection precision differences
    np.testing.assert_allclose(out_cpu, out_jax, rtol=1e-2, atol=1e-2)
