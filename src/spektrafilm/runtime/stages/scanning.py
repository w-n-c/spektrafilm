from __future__ import annotations

import colour
import numpy as np
from opt_einsum import contract

from spektrafilm.config import STANDARD_OBSERVER_CMFS
from spektrafilm.model.illuminants import standard_illuminant as cpu_standard_illuminant
from spektrafilm.utils.gamut_compression import compress_rgb


class ScanningStage:
    def __init__(
        self,
        film,
        film_render_params,
        print_profile,
        print_render_params,
        scanner_params,
        io_params,
        settings_params,
        lut_service,
        color_reference_service,
    ):
        self._film = film
        self._film_render = film_render_params
        self._print = print_profile
        self._print_render = print_render_params
        self._scanner = scanner_params
        self._io = io_params
        self._settings = settings_params
        self._lut_service = lut_service
        self._color_reference_service = color_reference_service

        # Decide active backend and load imports dynamically
        from spektrafilm.runtime.backend import get_backend
        self._backend = get_backend(self._settings.backend)
        if self._backend == "jax":
            import jax.numpy as jnp
            import spektrafilm.jax_model.diffusion as jax_diffusion
            import spektrafilm.jax_model.develop as jax_develop
            import spektrafilm.jax_model.glare as jax_glare
            
            self._xp = jnp
            self._contract = jnp.einsum
            self._apply_gaussian_blur = jax_diffusion.apply_gaussian_blur
            self._apply_unsharp_mask = jax_diffusion.apply_unsharp_mask
            self._compute_density_spectral = jax_develop.compute_density_spectral
            self._add_glare = jax_glare.add_glare
            
            # Compute static XYZ to RGB conversion matrix for JAX
            identity = np.eye(3)
            if self._io.scan_film:
                scan_illuminant = cpu_standard_illuminant(self._film.info.viewing_illuminant)
            else:
                scan_illuminant = cpu_standard_illuminant(self._print.info.viewing_illuminant)
            normalization = np.sum(scan_illuminant * STANDARD_OBSERVER_CMFS[:, 1], axis=0)
            illuminant_xyz = contract("k,kl->l", scan_illuminant, STANDARD_OBSERVER_CMFS[:]) / normalization
            illuminant_xy = colour.XYZ_to_xy(illuminant_xyz)
            
            self._xyz_to_rgb_matrix = jnp.asarray(colour.XYZ_to_RGB(
                identity,
                illuminant=illuminant_xy,
                colourspace=self._io.output_color_space,
                apply_cctf_encoding=False,
            ))
        else:
            import spektrafilm.model.diffusion as cpu_diffusion
            import spektrafilm.model.develop as cpu_develop
            import spektrafilm.model.glare as cpu_glare
            
            self._xp = np
            self._contract = contract
            self._apply_gaussian_blur = cpu_diffusion.apply_gaussian_blur
            self._apply_unsharp_mask = cpu_diffusion.apply_unsharp_mask
            self._compute_density_spectral = cpu_develop.compute_density_spectral
            self._add_glare = cpu_glare.add_glare

        self.cmy_to_log_xyz = self._return_callable_cmy_to_log_xyz()
        self._color_reference_service.cmy_to_log_xyz = self.cmy_to_log_xyz

    # public methods

    def scan(self, density_channels) -> np.ndarray:
        # Run core conversion on GPU / JAX
        rgb = self._density_to_rgb(density_channels, use_lut=self._settings.use_scanner_lut)
        rgb = self._apply_blur_and_unsharp(rgb)
        
        # Convert to CPU NumPy array for gamut compression and CCTF encoding
        rgb_np = np.asarray(rgb)
        rgb_np = compress_rgb(
            rgb_np, self._io.output_gamut_compress,
            output_color_space=self._io.output_color_space,
        )
        return self._apply_cctf_encoding(rgb_np)

    # private methods

    def _density_to_rgb(self, density_channels, *, use_lut: bool):
        if self._io.scan_film:
            glare = None
            density_min = -np.array(self._film_render.grain.density_min)
            density_max = np.nanmax(self._film.data.density_curves, axis=0)
            scan_illuminant = cpu_standard_illuminant(self._film.info.viewing_illuminant)
        else:
            glare = self._print_render.glare
            density_min = np.nanmin(self._print.data.density_curves, axis=0)
            density_max = np.nanmax(self._print.data.density_curves, axis=0)
            scan_illuminant = cpu_standard_illuminant(self._print.info.viewing_illuminant)
            
        normalization = np.sum(scan_illuminant * STANDARD_OBSERVER_CMFS[:, 1], axis=0)

        # LUT execution on CPU (via SpectralLUTService)
        log_xyz_np = self._lut_service.spectral_compute_scanner(
            np.asarray(density_channels),
            spectral_calculation=self.cmy_to_log_xyz_np,
            data_min=density_min,
            data_max=density_max,
            use_lut=use_lut,
        )
        log_xyz = self._xp.asarray(log_xyz_np)
        
        xyz = 10 ** log_xyz
        xyz = self._color_reference_service.black_white_xyz_correction(xyz)
        illuminant_xyz = contract("k,kl->l", scan_illuminant, STANDARD_OBSERVER_CMFS[:]) / normalization
        illuminant_xy = colour.XYZ_to_xy(illuminant_xyz)
        
        # Add glare using backend-routed function
        xyz = self._add_glare(xyz, illuminant_xyz, glare)
        
        if self._backend == "jax":
            # Linear transform in JAX
            rgb = xyz @ self._xyz_to_rgb_matrix.T
        else:
            rgb = colour.XYZ_to_RGB(
                xyz,
                colourspace=self._io.output_color_space,
                apply_cctf_encoding=False,
                illuminant=illuminant_xy,
            )
        return rgb

    def _return_callable_cmy_to_log_xyz(self):
        if self._io.scan_film:
            channel_density = self._film.data.channel_density
            base_density = self._film.data.base_density
            scan_illuminant = cpu_standard_illuminant(self._film.info.viewing_illuminant)
        else:
            channel_density = self._print.data.channel_density
            base_density = self._print.data.base_density
            scan_illuminant = cpu_standard_illuminant(self._print.info.viewing_illuminant)
            
        normalization = np.sum(scan_illuminant * STANDARD_OBSERVER_CMFS[:, 1], axis=0)

        def cmy_to_log_xyz(density_cmy) -> np.ndarray:
            density_spectral = self._compute_density_spectral(
                channel_density,
                density_cmy,
                base_density,
            )
            
            # Map JAX or NumPy density_to_light
            if self._backend == "jax":
                import jax.numpy as jnp
                transmitted = 10.0**(-density_spectral) * jnp.asarray(scan_illuminant)
                light = jnp.nan_to_num(transmitted)
            else:
                transmitted = 10.0**(-density_spectral) * np.asarray(scan_illuminant)
                transmitted[np.isnan(transmitted)] = 0.0
                light = transmitted

            xyz = self._contract("ijk,kl->ijl", light, STANDARD_OBSERVER_CMFS[:]) / normalization
            return self._xp.log10(self._xp.fmax(xyz, 0.0) + 1e-10)
        return cmy_to_log_xyz

    def cmy_to_log_xyz_np(self, density_cmy) -> np.ndarray:
        """NumPy/CPU fallback version of the coordinate mapper for SpectralLUTService."""
        import spektrafilm.model.develop as cpu_develop
        import spektrafilm.utils.conversions as cpu_conversions
        
        if self._io.scan_film:
            channel_density = self._film.data.channel_density
            base_density = self._film.data.base_density
            scan_illuminant = cpu_standard_illuminant(self._film.info.viewing_illuminant)
        else:
            channel_density = self._print.data.channel_density
            base_density = self._print.data.base_density
            scan_illuminant = cpu_standard_illuminant(self._print.info.viewing_illuminant)
            
        normalization = np.sum(scan_illuminant * STANDARD_OBSERVER_CMFS[:, 1], axis=0)
        density_spectral = cpu_develop.compute_density_spectral(
            channel_density,
            density_cmy,
            base_density,
        )
        light = cpu_conversions.density_to_light(density_spectral, scan_illuminant)
        xyz = contract("ijk,kl->ijl", light, STANDARD_OBSERVER_CMFS[:]) / normalization
        return np.log10(np.fmax(xyz, 0.0) + 1e-10)

    def _apply_blur_and_unsharp(self, rgb) -> np.ndarray:
        rgb = self._apply_gaussian_blur(rgb, self._scanner.lens_blur)
        sigma, amount = self._scanner.unsharp_mask
        if sigma > 0 and amount > 0:
            rgb = self._apply_unsharp_mask(rgb, sigma=sigma, amount=amount)
        return rgb

    def _apply_cctf_encoding(self, rgb: np.ndarray) -> np.ndarray:
        if self._io.output_cctf_encoding:
            rgb = colour.RGB_to_RGB(
                rgb,
                self._io.output_color_space,
                self._io.output_color_space,
                apply_cctf_decoding=False,
                apply_cctf_encoding=True,
            )
        return rgb
