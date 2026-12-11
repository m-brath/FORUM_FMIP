#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Back-fill the IASI LOS viewing-geometry provenance attributes of radiance files
written by fmip_radiance_slurm_sub_lmix.py.

Background
----------
The line-mixing frequency-chunk worker attached the per-column LOS metadata
with frtmip_aux_functions.add_iasi_los_metadata() and then wrote its
line-mixing provenance with `ds.attrs = {...}`, which replaced the whole
attribute dictionary and silently dropped the four viewing-* attributes
(fixed in the worker -- it now uses ds.attrs.update()).  The radiance data and
the per-column LOS variables are unaffected, but every consumer that calls
frtmip_aux_functions.viewing_geometry_signature() rejects such files with

    ValueError: inconsistent or unsupported viewing geometry metadata

namely merge_radiance_chunks.py, convolve_sensor_response.py,
export_convolved_netcdf.py and compare_convolved_with_obs.py.

This script repairs the files in place: it writes the four viewing-* attributes
into the NetCDF global attributes (exactly the values add_iasi_los_metadata()
writes -- the worker used the same satdata.nc LOS source, the same
interpolation in cosine of the ARTS zenith angle, and a single simulated
azimuth) without touching any data array, and verifies every file afterwards
with viewing_geometry_signature().

Notes
-----
* The provenance is never stamped onto unverifiable data: a file is only
  patched if it carries both per-column LOS variables and passes the same
  consistency checks viewing_geometry_signature() applies to them.
* Idempotent: complete files are skipped; files whose existing viewing-*
  attributes conflict with the LOS data are reported and left untouched.
* Run it on whichever machine holds the run folder (levante and/or here) --
  before merge_radiance_chunks.py, whose merged output inherits the attributes
  of its first chunk file (and whose delete_chunk_files = True would otherwise
  remove the repair inputs).
"""

import glob
import pathlib

import netCDF4 as nc
import numpy as np
import xarray as xr
import frtmip_aux_functions as fax


# =============================================================================
# %% paths / constants  (edit here)
# =============================================================================

script_dir = pathlib.Path(__file__).parent.resolve()

# run sub folder of results/RADIANCE/ to repair
run_name = "fmip_radiance_batch_slurm_ra0_newrun_Nf2180_Nza20"
results_folder = script_dir.parent / "results" / "RADIANCE" / run_name

# file name patterns inside that folder (chunk files and, if present, merged
# files -- the merged ones get the attributes from the chunk file they were
# built from, so they only need this script if they were merged from
# unrepaired chunks)
file_patterns = ("Reference_radiance_TOA_Nf*.nc",
                 "Reference_radiance_TOA_merged_*.nc")

# the values frtmip_aux_functions.add_iasi_los_metadata() writes
viewing_attrs = {
    "viewing_geometry": "iasi_los",
    "viewing_angle_source": "satdata.nc:los",
    "viewing_interpolation": "linear in cosine of ARTS zenith angle",
    "viewing_azimuth": "azimuth-independent, single simulated azimuth",
}


# =============================================================================
# %% checks
# =============================================================================

def los_data_is_valid(path):
    """Check the per-column LOS variables with the criteria of
    frtmip_aux_functions.viewing_geometry_signature (mode "iasi_los").

    Returns (ok, reason) -- reason describes why the file must not be patched.
    """
    with xr.open_dataset(path) as ds:
        if not all(name in ds for name in ("iasi_los", "viewing_zenith_angle")):
            return False, "no iasi_los / viewing_zenith_angle variables"
        los = ds["iasi_los"]
        za = ds["viewing_zenith_angle"]
        if los.dims != ("idx",) or za.dims != ("idx",):
            return False, f"unexpected LOS dims {los.dims} / {za.dims}"
        if not np.all(np.isfinite(los.values)):
            return False, "non-finite iasi_los values"
        if np.any(np.abs(los.values) >= 90):
            return False, "|iasi_los| >= 90 degrees"
        if not np.allclose(za.values, 180 - np.abs(los.values),
                           rtol=0, atol=1e-10):
            return False, "viewing_zenith_angle != 180 - |iasi_los|"
    return True, ""


def current_viewing_attrs(path):
    """Read the four viewing-* global attributes of a file (None if unset)."""
    with nc.Dataset(path, "r") as ds:
        return {name: ds.getncattr(name) if name in ds.__dict__ else None
                for name in viewing_attrs}


# =============================================================================
# %% main
# =============================================================================

def main():
    files = sorted({f for pattern in file_patterns
                    for f in glob.glob(str(results_folder / pattern))})
    if not files:
        raise FileNotFoundError(
            f"no radiance files matching {file_patterns} in {results_folder}")

    print("=" * 70)
    print("Repairing IASI LOS viewing-geometry metadata")
    print(f"  folder  : {results_folder}")
    print(f"  patterns: {', '.join(file_patterns)}")
    print(f"  found   : {len(files)} file(s)")
    print("=" * 70)

    n_repaired = n_complete = n_conflict = n_invalid = 0

    for f in files:
        have = current_viewing_attrs(f)
        missing = [k for k, v in have.items() if v is None]
        wrong = {k: v for k, v in have.items()
                 if v is not None and v != viewing_attrs[k]}

        if not missing and not wrong:
            n_complete += 1
            continue

        if wrong:
            # provenance already present but of another geometry (nadir, a
            # hand-edited value, ...) -- never overwrite silently
            n_conflict += 1
            print(f"  CONFLICT  {pathlib.Path(f).name}: "
                  + ", ".join(f"{k} = {v!r}" for k, v in wrong.items())
                  + " -- left untouched")
            continue

        ok, reason = los_data_is_valid(f)
        if not ok:
            n_invalid += 1
            print(f"  SKIP      {pathlib.Path(f).name}: {reason} "
                  "-- left untouched")
            continue

        with nc.Dataset(f, "a") as ds:
            for k in missing:
                ds.setncattr(k, viewing_attrs[k])

        # verify with the very check the downstream scripts use
        with xr.open_dataset(f) as ds:
            signature = fax.viewing_geometry_signature(ds)
        if signature[0] != "iasi_los":
            raise RuntimeError(
                f"{f}: viewing_geometry_signature() still reports "
                f"{signature[0]!r} after the repair")

        n_repaired += 1
        print(f"  repaired  {pathlib.Path(f).name}: + " + ", ".join(missing))

    print(f"\nrepaired: {n_repaired}  already complete: {n_complete}  "
          f"conflicts: {n_conflict}  invalid LOS data: {n_invalid}")
    if n_conflict or n_invalid:
        print("WARNING: some files were left untouched -- see the lines above")

    print("\ndone")


if __name__ == "__main__":
    main()
