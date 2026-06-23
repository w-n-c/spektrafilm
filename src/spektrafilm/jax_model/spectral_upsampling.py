import numpy as np
import jax.numpy as jnp
import colour
from spektrafilm.utils.spectral_upsampling import _rgb_to_tc_b as cpu_rgb_to_tc_b, MALLETT2019_BASIS
from spektrafilm.model.illuminants import standard_illuminant as cpu_standard_illuminant
from spektrafilm.jax_model.utils_interp_lut import apply_lut_cubic_2d

def rgb_to_raw_hanatos2025(rgb, sensitivity,
                           color_space,
                           apply_cctf_decoding,
                           reference_illuminant,
                           tc_lut=None
                           ):
    """
    JAX version of rgb_to_raw_hanatos2025.
    Performs colour space operations on CPU and heavy LUT lookup on GPU (JAX).
    """
    # 1. Run coordinate projection on CPU
    tc_raw_np, b_np = cpu_rgb_to_tc_b(
        np.asarray(rgb),
        color_space=color_space,
        apply_cctf_decoding=apply_cctf_decoding,
        reference_illuminant=reference_illuminant,
    )
    # 2. Transfer coordinates to GPU (JAX)
    tc_raw = jnp.asarray(tc_raw_np)
    b = jnp.asarray(b_np)
    
    # 3. Lookup in JAX
    raw = apply_lut_cubic_2d(tc_lut, tc_raw)
    raw = raw * b[..., None]
    return raw

def rgb_to_raw_mallett2019(RGB, sensitivity,
                           color_space='sRGB', apply_cctf_decoding=True,
                           reference_illuminant='D65'):
    """
    JAX version of rgb_to_raw_mallett2019.
    """
    # 1. Decode CCTF on CPU
    lrgb = colour.RGB_to_RGB(np.asarray(RGB), color_space, 'sRGB',
                            apply_cctf_decoding=apply_cctf_decoding,
                            apply_cctf_encoding=False)
    # 2. Transfer to GPU (JAX)
    lrgb_jax = jnp.asarray(lrgb)
    sensitivity_jax = jnp.asarray(sensitivity)
    
    illuminant = cpu_standard_illuminant(reference_illuminant)[:]
    basis_set_with_illuminant = jnp.asarray(MALLETT2019_BASIS[:]) * jnp.asarray(illuminant)[:, None]
    
    # 3. Tensor contraction in JAX
    raw = jnp.einsum('ijk,lk,lm->ijm', lrgb_jax, basis_set_with_illuminant, sensitivity_jax)
    raw = jnp.nan_to_num(raw)
    
    raw_midgray = jnp.einsum('k,km->m', jnp.asarray(illuminant) * 0.184, sensitivity_jax)
    return raw / raw_midgray[1]
