#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SRF convolution with scipy.signal.convolve + brightness temperature.

Sibling of convolve_sensor_response.py.  Instead of the sparse channel
operator, the high-resolution TOA radiance is convolved along the frequency
axis with the sensor response function (SRF) using scipy.signal.convolve
(FFT method).  The SRF is

* linearly interpolated from its tabulated offsets (data/sensor_response.nc)
  onto a symmetric offset grid with the spacing of the simulation wavenumber
  grid (zero outside the tabulated support), and
* normalized so that its integral over wavenumber is exactly 1
  (sum(kernel) * dwvn == 1, i.e. the convolution is a weighted average).

The smoothed spectrum (still on the simulation grid) is then sampled at the
IASI channel centres (data/satdata.nc, "wvn"; linear interpolation if the
channel centres do not lie on the simulation grid) and Planck-inverted to
brightness temperature.  Channels whose SRF support is not fully inside the
input grid are dropped (scipy "same" mode would otherwise zero-pad there).

A figure of the interpolated SRF (linear and log-magnitude, with the original
tabulated points) is written to plot/srf/.

Environment (mamba/conda):    pyarts (same as convolve_sensor_response.py)

Input:   results/RADIANCE/<run_name>/Reference_radiance_TOA_Nf*.nc
         (or the merged files, see convolve_sensor_response.discover_radiance_chunks)
         data/sensor_response.nc, data/satdata.nc
Output:  results/RADIANCE/<run_name>/Reference_convolved_scipy_*.nc
         (same variables/layout as convolve_sensor_response.py; the extra
         "scipy" in the name keeps compare_convolved_with_obs.py and the
         operator-based products untouched)
         plot/srf/fig_srf_interpolated_<run_name>.png

Example
-------
Set run_name, then:    $ python convolve_sensor_response_scipy.py

Notes
-----
* Input files must cover the whole satellite range (merged files or a
  non-chunked run), as for convolve_sensor_response.py.
* scipy.signal.convolve is applied in column blocks (column_block) to limit
  the FFT memory use.
"""

import time
import pathlib

import numpy as np
import xarray as xr
import scipy.constants as scc
import scipy.signal as sps
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import frtmip_aux_functions as fax
from convolve_sensor_response import discover_radiance_chunks


# =============================================================================
# %% paths / constants  (edit here)
# =============================================================================

script_dir = pathlib.Path(__file__).parent.resolve()
data_dir = script_dir.parent / "data"

# run sub folder of results/RADIANCE/ (run_name = <setup>_Nf<N>_Nza<N>)
run_name = "fmip_radiance_batch_slurm_Nf108951_Nza20"
results_folder = script_dir.parent / "results" / "RADIANCE" / run_name
plot_dir = script_dir.parent / "plot" / "srf"

sensor_response_file = data_dir / "sensor_response.nc"
satdata_file = data_dir / "satdata.nc"

# number of radiance columns convolved per scipy.signal.convolve call
column_block = 100

# tolerance of the SRF unit-integral check
integral_tol = 1e-9

export_results = True
export_convolved_radiance = False
export_brightness_temperature = True
make_plot = True


# =============================================================================
# %% helpers
# =============================================================================

def build_srf_kernel(srf_wvn, srf_response, dwvn):
    """
    Interpolate the SRF onto a symmetric grid of spacing dwvn, unit integral.

    Returns
    -------
    offsets : ndarray (2*n_half+1,)  offsets [cm^-1], centred on 0
    kernel : ndarray                 SRF [1/cm^-1] with sum(kernel)*dwvn == 1
    integral_raw : float             trapezoid integral of the interpolated,
                                     un-normalized SRF
    """
    order = np.argsort(srf_wvn)
    w = np.asarray(srf_wvn, dtype=float)[order]
    r = np.asarray(srf_response, dtype=float)[order]

    n_half = int(np.ceil(max(abs(w[0]), abs(w[-1])) / dwvn))
    offsets = np.arange(-n_half, n_half + 1) * dwvn
    kernel = np.interp(offsets, w, r, left=0.0, right=0.0)

    integral_raw = float(np.trapezoid(kernel, offsets))
    area = kernel.sum() * dwvn
    if abs(area) < 1e-10:
        raise ValueError(f"SRF integral too small ({area}), cannot normalize.")
    kernel = kernel / area
    return offsets, kernel, integral_raw


def convolve_scipy(field, kernel, dwvn):
    """
    Convolve field (n_wvn, n_cols) along axis 0 with the SRF via
    scipy.signal.convolve (FFT).  The kernel is flipped so that the result is
    sum_o SRF(o) * L(nu + o) * dwvn, i.e. the same quantity as the
    operator-based script (matters only for an asymmetric SRF).
    """
    k2d = (kernel[::-1] * dwvn)[:, None]
    out = np.empty(field.shape, dtype=float)
    for j in range(0, field.shape[1], column_block):
        out[:, j:j + column_block] = sps.convolve(
            field[:, j:j + column_block], k2d, mode="same", method="fft"
        )
    return out


def sample_at_channels(smoothed, wvn_grid, channel_wvn):
    """Linear interpolation of the smoothed spectrum (axis 0) at the channels."""
    pos = (channel_wvn - wvn_grid[0]) / (wvn_grid[1] - wvn_grid[0])
    i0 = np.clip(np.floor(pos).astype(int), 0, wvn_grid.size - 2)
    frac = (pos - i0)[:, None]
    return (1.0 - frac) * smoothed[i0] + frac * smoothed[i0 + 1]


def plot_srf(srf_wvn, srf_response, offsets, kernel, integral_raw, dwvn, out_png):
    """Original (tabulated) vs interpolated, normalized SRF."""
    order = np.argsort(srf_wvn)
    w, r = srf_wvn[order], srf_response[order]
    integral_final = float(np.trapezoid(kernel, offsets))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    scale = integral_raw if integral_raw else 1.0
    for ax, log in zip(axes, (False, True)):
        plot = ax.semilogy if log else ax.plot
        f = np.abs if log else (lambda x: x)
        plot(w, f(r / scale), "o", ms=3, color="0.6",
             label="tabulated SRF (scaled to unit integral)")
        plot(offsets, f(kernel), "-", lw=1.2, color="C3",
             label=f"interpolated, $\\Delta\\tilde\\nu$ = {dwvn:.4f} cm$^{{-1}}$")
        ax.set_xlabel("wavenumber offset / cm$^{-1}$")
        ax.set_ylabel("|SRF| / cm" if log else "SRF / cm")
        ax.grid(alpha=0.3)
    axes[0].set_xlim(-4, 4)  # zoom on the main lobe; right panel: full support
    axes[1].set_ylim(1e-6, None)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        f"Interpolated IASI SRF: raw integral = {integral_raw:.6f}, "
        f"normalized integral = {integral_final:.6f}"
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  Saved {out_png}")


# =============================================================================
# %% main
# =============================================================================

def main():
    t_start = time.time()
    print("=" * 70)
    print("SRF convolution via scipy.signal.convolve + brightness temperature")
    print("=" * 70)

    sr = xr.open_dataset(sensor_response_file)
    srf_wvn = sr["wvn"].values.astype(float)
    srf_response = sr["response"].values.astype(float)
    sr.close()
    print(f"SRF: {srf_wvn.size} points, {srf_wvn.min():.4f} to "
          f"{srf_wvn.max():.4f} cm^-1")

    sat = xr.open_dataset(satdata_file)
    channel_wvn_all = np.sort(sat["wvn"].values)
    sat.close()

    if not results_folder.is_dir():
        raise FileNotFoundError(f"Run folder {results_folder} does not exist.")
    radiance_files = discover_radiance_chunks(results_folder, run_name)
    if not radiance_files:
        raise FileNotFoundError(f"No radiance files found in {results_folder}.")
    print(f"Found {len(radiance_files)} radiance file(s)")

    kernel = offsets = channel_wvn = channel_frequency = f_grid_ref = None
    dwvn = None
    geometry_ref = None
    n_half = 0

    for ck, radiance_file in enumerate(radiance_files):
        print("\n" + "=" * 70)
        print(f"File {ck + 1}/{len(radiance_files)}: {radiance_file.name}")
        t_chunk = time.time()

        ds = xr.open_dataset(radiance_file)
        rad = ds["spectral_radiance_TOA"].values
        f_grid = ds.coords["frequency"].values
        wvn_grid = ds.coords["wavenumber"].values
        idx_coords = ds.coords["idx"].values
        geometry = fax.viewing_geometry_signature(ds)
        if geometry_ref is None:
            geometry_ref = geometry
        elif geometry != geometry_ref:
            raise ValueError(f"{radiance_file.name}: inconsistent viewing geometry")
        zenith_angle = ds["spectral_radiance_TOA"].attrs.get("zenith_angle")

        # ---------------------------------------------------------------------
        # SRF kernel (once per run)
        # ---------------------------------------------------------------------
        if kernel is None:
            wvn_sim = np.asarray(f_grid, dtype=float) / (scc.c * 100.0)
            d = np.diff(wvn_sim)
            if not (np.all(d > 0) and np.allclose(d, d[0], rtol=1e-6)):
                raise ValueError("Simulation grid must be ascending and uniform "
                                 "in wavenumber")
            dwvn = float(d.mean())
            offsets, kernel, integral_raw = build_srf_kernel(
                srf_wvn, srf_response, dwvn
            )
            n_half = (kernel.size - 1) // 2
            area_sum = kernel.sum() * dwvn
            area_trapz = float(np.trapezoid(kernel, offsets))
            print(f"  Kernel: {kernel.size} points, dwvn = {dwvn:.6f} cm^-1; "
                  f"raw integral = {integral_raw:.6f}")
            print(f"  Normalized integral: sum*dwvn = {area_sum:.12f}, "
                  f"trapezoid = {area_trapz:.12f}")
            assert abs(area_sum - 1.0) < integral_tol, "SRF integral != 1"
            if make_plot:
                plot_srf(srf_wvn, srf_response, offsets, kernel, integral_raw,
                         dwvn, plot_dir / f"fig_srf_interpolated_{run_name}.png")

            # channels whose SRF support lies fully inside the input grid
            lo = wvn_sim[0] + n_half * dwvn
            hi = wvn_sim[-1] - n_half * dwvn
            keep = (channel_wvn_all >= lo - 1e-9) & (channel_wvn_all <= hi + 1e-9)
            channel_wvn = channel_wvn_all[keep]
            if channel_wvn.size < channel_wvn_all.size:
                print(f"  WARNING: {channel_wvn_all.size - channel_wvn.size} "
                      f"channel(s) dropped (SRF support not covered)")
            if channel_wvn.size == 0:
                raise ValueError("No channel is fully covered by the input grid")
            channel_frequency = channel_wvn * 100.0 * scc.c
            f_grid_ref = f_grid
            wvn_ref = wvn_sim
        elif not np.array_equal(f_grid, f_grid_ref):
            raise ValueError(f"{radiance_file.name}: frequency grid differs "
                             f"from the first file of this run")

        # ---------------------------------------------------------------------
        # scipy convolution, then sampling at the channel centres
        # ---------------------------------------------------------------------
        t0 = time.time()
        smoothed = convolve_scipy(rad, kernel, dwvn)
        radiance_conv = sample_at_channels(smoothed, wvn_ref, channel_wvn)
        t_conv = time.time() - t0
        print(f"  scipy.signal.convolve: {rad.shape[0]} sim frequencies -> "
              f"{channel_wvn.size} channels in {t_conv:.1f} s")

        bt = fax.radiance2brightness_temp(radiance_conv, channel_wvn)
        print(f"  BT range: {np.nanmin(bt):.1f} to {np.nanmax(bt):.1f} K")

        # Cross-check against the operator-based product, if present
        ref_name = radiance_file.stem.replace("radiance_TOA", "convolved")
        ref_file = radiance_file.parent / f"{ref_name}.nc"
        if ref_file.is_file():
            with xr.open_dataset(ref_file) as ref:
                if "brightness_temperature" in ref:
                    bt_ref = ref["brightness_temperature"].values
                    if bt_ref.shape == bt.shape:
                        dT = np.abs(bt - bt_ref)
                        print(f"  vs. operator-based BT: max |dT| = "
                              f"{np.nanmax(dT):.4g} K, mean |dT| = "
                              f"{np.nanmean(dT):.4g} K")

        out_vars = {}
        if export_convolved_radiance:
            out_vars["spectral_radiance_convolved"] = (
                ["frequency", "idx"], radiance_conv,
                {"units": "W m^-2 Hz^-1 sr^-1",
                 "description": "Spectral radiance after scipy SRF convolution, "
                                "sensor channel grid"})
        if export_brightness_temperature:
            out_vars["brightness_temperature"] = (
                ["frequency", "idx"], bt,
                {"units": "K",
                 "description": "Brightness temperature from Planck inversion "
                                "of the channel radiance, sensor channel grid"})
        if zenith_angle is not None:
            for _, _, attrs in out_vars.values():
                attrs["zenith_angle"] = float(zenith_angle)

        out = xr.Dataset(
            out_vars,
            coords={
                "idx": ("idx", idx_coords),
                "frequency": ("frequency", channel_frequency, {"units": "Hz"}),
                "wavenumber": ("frequency", channel_wvn, {"units": "cm^-1"}),
            },
        )
        for name in ("iasi_los", "viewing_zenith_angle"):
            if name in ds:
                out[name] = ds[name]
        out.attrs.update(ds.attrs)
        out.attrs["convolution_method"] = (
            "scipy.signal.convolve(method=fft, mode=same) with unit-integral "
            "interpolated SRF, sampled at channel centres"
        )
        out.attrs["srf_file"] = sensor_response_file.name
        out.attrs["srf_integral"] = float(kernel.sum() * dwvn)
        out.attrs["channel_grid_file"] = satdata_file.name
        out.attrs["planck_inversion_method"] = "analytic_planck_inversion"
        ds.close()

        if export_results and out_vars:
            out_name = radiance_file.stem.replace("radiance_TOA", "convolved_scipy")
            out_file = radiance_file.parent / f"{out_name}.nc"
            out.to_netcdf(str(out_file))
            print(f"  Exported {out_file}")
        print(f"  File completed in {time.time() - t_chunk:.1f} s")

    print(f"\nTotal time: {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
