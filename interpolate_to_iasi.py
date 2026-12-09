#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interpolate high-resolution TOA spectral radiance to the IASI channel
wavenumbers and compute brightness temperature.

Counterpart of convolve_sensor_response.py without the sensor response
function: the high-resolution radiance from fmip_radiance_batch.py is simply
linearly interpolated (in wavenumber) onto the IASI channel centres given by
the "wvn" coordinate of data/satdata.nc, then converted to brightness
temperature by Planck inversion.  No spectral smoothing is applied.

Environment (mamba/conda):    pyarts

Input:  results/RADIANCE/<run_name>/Reference_radiance_TOA_Nf*.nc
        (or the merged files Reference_radiance_TOA_merged_*.nc)
        data/satdata.nc
Output: results/RADIANCE/<run_name>/Reference_interpolated_*.nc
        with brightness_temperature (and optionally
        spectral_radiance_interpolated) on the IASI channel grid.

Example
-------
Set run_name, then run:

    $ python interpolate_to_iasi.py

Notes
-----
* Channels outside the input wavenumber range are dropped (the input grid
  normally covers the full satellite range; chunk files of a SLURM run only
  cover a slice, so only the channels inside the slice are written).
* Output metadata and variable names mirror convolve_sensor_response.py.
"""

import time
import pathlib

import numpy as np
import xarray as xr
import scipy.constants as scc

import frtmip_aux_functions as fax
from convolve_sensor_response import discover_radiance_chunks


# =============================================================================
# %% paths / constants  (edit here)
# =============================================================================

script_dir = pathlib.Path(__file__).parent.resolve()
data_dir = script_dir.parent / "data"

run_name = "fmip_radiance_batch_slurm_iasi_los_Nf108951_Nza20"
results_folder = script_dir.parent / "results" / "RADIANCE" / run_name

satdata_file = data_dir / "satdata.nc"

# also interpolate the TOA field on all angles (frequency, idx, zenith, azimuth)
include_toa_all_angles = True

export_results = True
export_interpolated_radiance = False
export_brightness_temperature = True


# =============================================================================
# %% helpers
# =============================================================================

def linear_interp_axis0(values, wvn_in, wvn_out):
    """
    Linearly interpolate values along axis 0 from wvn_in to wvn_out.

    wvn_in must be strictly increasing and cover wvn_out.
    """
    pos = np.searchsorted(wvn_in, wvn_out, side="right") - 1
    pos = np.clip(pos, 0, wvn_in.size - 2)
    w = (wvn_out - wvn_in[pos]) / (wvn_in[pos + 1] - wvn_in[pos])
    w = w.reshape((-1,) + (1,) * (values.ndim - 1))
    return (1.0 - w) * values[pos] + w * values[pos + 1]


# =============================================================================
# %% main
# =============================================================================

def main():
    t_start = time.time()
    print("=" * 70)
    print("Interpolation to IASI wavenumbers and brightness temperature")
    print("=" * 70)

    if not satdata_file.is_file():
        raise FileNotFoundError(
            f"{satdata_file} not found; run prepare_data.py first."
        )
    with xr.open_dataset(satdata_file) as satdata:
        channel_wvn_all = np.sort(satdata["wvn"].values)
    print(f"  {channel_wvn_all.size} IASI channels, "
          f"{channel_wvn_all.min():.2f} to {channel_wvn_all.max():.2f} cm^-1")

    if not results_folder.is_dir():
        raise FileNotFoundError(f"Run sub folder {results_folder} does not exist.")
    radiance_files = discover_radiance_chunks(results_folder, run_name)
    if not radiance_files:
        raise FileNotFoundError(
            f"No radiance output files found in {results_folder}."
        )
    print(f"  Found {len(radiance_files)} radiance file(s)")

    geometry_ref = None
    for ck, radiance_file in enumerate(radiance_files):
        print(f"\nFile {ck + 1}/{len(radiance_files)}: {radiance_file.name}")
        t_chunk = time.time()

        with xr.open_dataset(radiance_file) as radiance_ds:
            radiance_ds.load()

        geometry = fax.viewing_geometry_signature(radiance_ds)
        if geometry_ref is None:
            geometry_ref = geometry
        elif geometry != geometry_ref:
            raise ValueError(f"{radiance_file.name}: inconsistent viewing geometry")

        wvn_grid = radiance_ds.coords["wavenumber"].values
        idx_coords = radiance_ds.coords["idx"].values
        order = np.argsort(wvn_grid)
        wvn_sorted = wvn_grid[order]

        channel_wvn = channel_wvn_all[
            (channel_wvn_all >= wvn_sorted[0]) & (channel_wvn_all <= wvn_sorted[-1])
        ]
        if channel_wvn.size == 0:
            print("  No IASI channels inside the input wavenumber range; skipped")
            continue
        channel_frequency = channel_wvn * 100.0 * scc.c  # Hz
        print(f"  {channel_wvn.size} channels inside "
              f"{wvn_sorted[0]:.2f}-{wvn_sorted[-1]:.2f} cm^-1")

        radiance = linear_interp_axis0(
            radiance_ds["spectral_radiance_TOA"].values[order], wvn_sorted, channel_wvn
        )
        bt = fax.radiance2brightness_temp(radiance, channel_wvn)
        print(f"  BT range: {np.nanmin(bt):.1f} to {np.nanmax(bt):.1f} K")

        zenith_angle = radiance_ds["spectral_radiance_TOA"].attrs.get("zenith_angle")
        output_vars = {}
        if export_interpolated_radiance:
            output_vars["spectral_radiance_interpolated"] = (
                ["frequency", "idx"], radiance,
                {"units": "W m^-2 Hz^-1 sr^-1",
                 "description": "Spectral radiance linearly interpolated to "
                                "the IASI channel wavenumbers"},
            )
        if export_brightness_temperature:
            output_vars["brightness_temperature"] = (
                ["frequency", "idx"], bt,
                {"units": "K",
                 "description": "Brightness temperature from Planck inversion "
                                "of the interpolated radiance, IASI channel grid"},
            )
        if zenith_angle is not None:
            for _, _, attrs in output_vars.values():
                attrs["zenith_angle"] = float(zenith_angle)

        output_ds = xr.Dataset(
            output_vars,
            coords={
                "idx": ("idx", idx_coords),
                "frequency": ("frequency", channel_frequency, {"units": "Hz"}),
                "wavenumber": ("frequency", channel_wvn, {"units": "cm^-1"}),
            },
        )
        for name in ("iasi_los", "viewing_zenith_angle"):
            if name in radiance_ds:
                output_ds[name] = radiance_ds[name]

        if include_toa_all_angles and "spectral_radiance_TOA_all_angles" in radiance_ds:
            angles = linear_interp_axis0(
                radiance_ds["spectral_radiance_TOA_all_angles"].values[order],
                wvn_sorted, channel_wvn,
            )
            dims = ["frequency", "idx", "zenith", "azimuth"]
            if export_interpolated_radiance:
                output_ds["spectral_radiance_TOA_all_angles_interpolated"] = (
                    dims, angles,
                    {"units": "W m^-2 Hz^-1 sr^-1",
                     "description": "TOA radiance on all angles interpolated "
                                    "to the IASI channel wavenumbers"},
                )
            if export_brightness_temperature:
                output_ds["brightness_temperature_TOA_all_angles"] = (
                    dims, fax.radiance2brightness_temp(angles, channel_wvn),
                    {"units": "K",
                     "description": "Brightness temperature of the TOA "
                                    "radiance on all angles, IASI channel grid"},
                )
            for name in ("zenith", "azimuth"):
                if name in radiance_ds.coords:
                    output_ds = output_ds.assign_coords({name: radiance_ds[name]})

        output_ds.attrs.update(radiance_ds.attrs)
        output_ds.attrs["convolution_method"] = "linear_interpolation_to_channel_centres"
        output_ds.attrs["channel_grid_file"] = satdata_file.name
        output_ds.attrs["planck_inversion_method"] = "analytic_planck_inversion"

        if export_results and output_vars:
            out_name = radiance_file.stem.replace("radiance_TOA", "interpolated")
            out_file = radiance_file.parent / f"{out_name}.nc"
            output_ds.to_netcdf(str(out_file))
            print(f"  Exported {out_file}")

        print(f"  Done in {time.time() - t_chunk:.1f} s")

    print(f"\nTotal time: {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
