from __future__ import annotations

import numpy as np
from opt_einsum import contract


class PrintingStage:
    def __init__(
        self,
        film,
        film_render_params,
        print_profile,
        print_render_params,
        enlarger_params,
        settings_params,
        lut_service,
        enlarger_service,
        resize_service,
        color_reference_service,
    ):
        self._film = film
        self._film_render = film_render_params
        self._print = print_profile
        self._print_render = print_render_params
        self._enlarger = enlarger_params
        self._settings = settings_params
        self._lut_service = lut_service
        self._enlarger_service = enlarger_service
        self._resize_service = resize_service
        self._color_reference_service = color_reference_service

        # Decide active backend and load imports dynamically
        from spektrafilm.runtime.backend import get_backend
        self._backend = get_backend(self._settings.backend)
        if self._backend == "jax":
            import jax.numpy as jnp
            import spektrafilm.jax_model.diffusion as jax_diffusion
            import spektrafilm.jax_model.develop as jax_develop
            import spektrafilm.jax_model.illuminants as jax_illuminants
            import spektrafilm.jax_model.utils_conversions as jax_conversions
            
            self._xp = jnp
            self._contract = jnp.einsum
            self._apply_diffusion_filter_um = jax_diffusion.apply_diffusion_filter_um
            self._compute_density_spectral = jax_develop.compute_density_spectral
            self._develop_print_morph = jax_develop.develop_print_morph
            self._standard_illuminant = jax_illuminants.standard_illuminant
            self._density_to_light = jax_conversions.density_to_light
        else:
            import spektrafilm.model.diffusion as cpu_diffusion
            import spektrafilm.model.develop as cpu_develop
            import spektrafilm.model.illuminants as cpu_illuminants
            import spektrafilm.utils.conversions as cpu_conversions
            
            self._xp = np
            self._contract = contract
            self._apply_diffusion_filter_um = cpu_diffusion.apply_diffusion_filter_um
            self._compute_density_spectral = cpu_develop.compute_density_spectral
            self._develop_print_morph = cpu_develop.develop_print_morph
            self._standard_illuminant = cpu_illuminants.standard_illuminant
            self._density_to_light = cpu_conversions.density_to_light

    # public methods

    def expose(self, cmy_film_density) -> np.ndarray:
        cmy_film_black = self._xp.zeros((1,1,3)) - self._xp.array(self._film_render.grain.density_min)
        cmy_film_white = self._xp.nanmax(self._film.data.density_curves, axis=0)[None, None, :]
        
        # Determine log_raw references
        self._color_reference_service.log_raw_print_black = self._film_cmy_to_print_log_raw(cmy_film_black)
        self._color_reference_service.log_raw_print_white = self._film_cmy_to_print_log_raw(cmy_film_white)
        
        # Enlarger lookup (LUT calculations are done on CPU/Numba inside SpectralLUTService, but we can pass JAX arrays)
        # Note: if self._backend == "jax", self._lut_service.spectral_compute_enlarger expects and returns JAX array
        if self._backend == "jax":
            # Cast inputs to CPU arrays if the LUT service does not support JAX arrays directly.
            # Wait, let's check: does SpectralLUTService support JAX arrays?
            # SpectralLUTService uses interpolate / numpy under the hood. So we convert to NumPy, run it, and convert back.
            # This is extremely fast because it's a 3D LUT (usually small).
            cmy_film_density_np = np.asarray(cmy_film_density)
            # Define a NumPy version of the callback so the CPU LUT builder can call it
            def numpy_calc(cmy_val):
                return np.asarray(self._film_cmy_to_print_log_raw_np(cmy_val))
                
            log_raw_print_np = self._lut_service.spectral_compute_enlarger(
                cmy_film_density_np,
                spectral_calculation=numpy_calc,
                data_min=-np.array(self._film_render.grain.density_min),
                data_max=np.nanmax(self._film.data.density_curves, axis=0),
                use_lut=self._settings.use_enlarger_lut,
            )
            log_raw_print = self._xp.asarray(log_raw_print_np)
        else:
            log_raw_print = self._lut_service.spectral_compute_enlarger(
                cmy_film_density,
                spectral_calculation=self._film_cmy_to_print_log_raw,
                data_min=-np.array(self._film_render.grain.density_min),
                data_max=np.nanmax(self._film.data.density_curves, axis=0),
                use_lut=self._settings.use_enlarger_lut,
            )
            
        raw = 10**log_raw_print
        raw *= self._enlarger.print_exposure
        raw *= self._color_reference_service.black_white_printing_exposure_correction()
        raw = self._apply_diffusion_filter_um(
            raw,
            self._enlarger.diffusion_filter,
            pixel_size_um=self._resize_service.pixel_size_um,
        )
        return self._xp.log10(self._xp.fmax(raw, 0.0) + 1e-10)

    def develop(self, log_raw) -> np.ndarray:
        return self._develop_print_morph(
            log_raw,
            self._print.data.log_exposure,
            self._print.data.density_curves_model,
            density_curves_morph=self._print_render.density_curves_morph,
            profile_type=self._print.info.type,
        )

    # private methods

    def _film_cmy_to_print_log_raw(self, cmy_film_density) -> np.ndarray:
        sensitivity = 10 ** self._print.data.log_sensitivity
        sensitivity = self._xp.nan_to_num(sensitivity)
        enlarger_light_source = self._standard_illuminant(self._enlarger.illuminant)

        density_spectral = self._compute_density_spectral(
            self._film.data.channel_density,
            cmy_film_density,
            base_density=self._film.data.base_density,
        )
        print_illuminant = self._enlarger_service.enlarger_filtered_illuminant(np.asarray(enlarger_light_source))
        print_illuminant_xp = self._xp.asarray(print_illuminant)
        light = self._density_to_light(density_spectral, print_illuminant_xp)
        raw = self._contract("ijk, kl->ijl", light, sensitivity)
        raw *= self._compute_exposure_factor_midgray(sensitivity, print_illuminant_xp)
        raw += self._xp.asarray(self._compute_raw_preflash(enlarger_light_source, sensitivity))
        return self._xp.log10(self._xp.fmax(raw, 0.0) + 1e-10)

    def _film_cmy_to_print_log_raw_np(self, cmy_film_density) -> np.ndarray:
        """Fallback CPU version of the print exposure calculator for SpectralLUTService."""
        import spektrafilm.model.illuminants as cpu_illuminants
        import spektrafilm.model.develop as cpu_develop
        import spektrafilm.utils.conversions as cpu_conversions
        
        sensitivity = 10 ** self._print.data.log_sensitivity
        sensitivity = np.nan_to_num(sensitivity)
        enlarger_light_source = cpu_illuminants.standard_illuminant(self._enlarger.illuminant)

        density_spectral = cpu_develop.compute_density_spectral(
            self._film.data.channel_density,
            cmy_film_density,
            base_density=self._film.data.base_density,
        )
        print_illuminant = self._enlarger_service.enlarger_filtered_illuminant(np.asarray(enlarger_light_source))
        light = cpu_conversions.density_to_light(density_spectral, print_illuminant)
        raw = contract("ijk, kl->ijl", light, sensitivity)
        raw *= self._compute_exposure_factor_midgray_np(sensitivity, print_illuminant)
        raw += self._compute_raw_preflash_np(enlarger_light_source, sensitivity)
        return np.log10(np.fmax(raw, 0.0) + 1e-10)

    def _compute_raw_preflash(self, light_source, sensitivity):
        if self._enlarger.preflash_exposure > 0:
            preflash_illuminant = self._enlarger_service.preflash_filtered_illuminant(np.asarray(light_source))
            density_base = self._xp.asarray(self._film.data.base_density)[None, None, :]
            light_preflash = self._density_to_light(density_base, self._xp.asarray(preflash_illuminant))
            raw_preflash = self._contract("ijk, kl->ijl", light_preflash, sensitivity)
            return raw_preflash * self._enlarger.preflash_exposure
        return self._xp.zeros((3,))

    def _compute_raw_preflash_np(self, light_source, sensitivity):
        if self._enlarger.preflash_exposure > 0:
            preflash_illuminant = self._enlarger_service.preflash_filtered_illuminant(np.asarray(light_source))
            density_base = np.asarray(self._film.data.base_density)[None, None, :]
            import spektrafilm.utils.conversions as cpu_conversions
            light_preflash = cpu_conversions.density_to_light(density_base, preflash_illuminant)
            raw_preflash = contract("ijk, kl->ijl", light_preflash, sensitivity)
            return raw_preflash * self._enlarger.preflash_exposure
        return np.zeros((3,))

    def _compute_exposure_factor_midgray(self, sensitivity, print_illuminant):
        factor_midgray = self._exposure_factor(sensitivity, print_illuminant, self._xp.asarray(self._enlarger_service.density_spectral_midgray))
        if self._enlarger_service.density_spectral_midgray_comp is not None:
            factor_midgray_comp = self._exposure_factor(sensitivity, print_illuminant,
                                                        self._xp.asarray(self._enlarger_service.density_spectral_midgray_comp))
        else:
            factor_midgray_comp = 1.0
        if self._enlarger.print_exposure_compensation and not self._enlarger.normalize_print_exposure:
            return factor_midgray_comp / factor_midgray
        elif self._enlarger.normalize_print_exposure and self._enlarger.print_exposure_compensation:
            return factor_midgray_comp
        elif self._enlarger.normalize_print_exposure and not self._enlarger.print_exposure_compensation:
            return factor_midgray
        else:
            return 1.0

    def _compute_exposure_factor_midgray_np(self, sensitivity, print_illuminant):
        factor_midgray = self._exposure_factor_np(sensitivity, print_illuminant, self._enlarger_service.density_spectral_midgray)
        if self._enlarger_service.density_spectral_midgray_comp is not None:
            factor_midgray_comp = self._exposure_factor_np(sensitivity, print_illuminant,
                                                           self._enlarger_service.density_spectral_midgray_comp)
        else:
            factor_midgray_comp = 1.0
        if self._enlarger.print_exposure_compensation and not self._enlarger.normalize_print_exposure:
            return factor_midgray_comp / factor_midgray
        elif self._enlarger.normalize_print_exposure and self._enlarger.print_exposure_compensation:
            return factor_midgray_comp
        elif self._enlarger.normalize_print_exposure and not self._enlarger.print_exposure_compensation:
            return factor_midgray
        else:
            return 1.0

    def _exposure_factor(self, sensitivity, print_illuminant, density_spectral_midgray):
        light_midgray = self._density_to_light(density_spectral_midgray, print_illuminant)
        raw_midgray = self._contract("ijk, kl->ijl", light_midgray, sensitivity)
        raw_midgray = self._xp.fmax(raw_midgray, 1e-10)
        raw_midgray_geomean = self._xp.exp(self._xp.mean(self._xp.log(raw_midgray), axis=2, keepdims=True))
        return 1 / raw_midgray_geomean

    def _exposure_factor_np(self, sensitivity, print_illuminant, density_spectral_midgray):
        import spektrafilm.utils.conversions as cpu_conversions
        light_midgray = cpu_conversions.density_to_light(density_spectral_midgray, print_illuminant)
        raw_midgray = contract("ijk, kl->ijl", light_midgray, sensitivity)
        raw_midgray = np.fmax(raw_midgray, 1e-10)
        raw_midgray_geomean = np.exp(np.mean(np.log(raw_midgray), axis=2, keepdims=True))
        return 1 / raw_midgray_geomean