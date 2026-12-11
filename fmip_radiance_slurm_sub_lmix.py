#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FMIP batch spectral-radiance benchmark -- worker for ONE frequency chunk
(CO2 ECS line mixing, rosenkranz_adaptation arm), TWO-PHASE execution.

Line-mixing counterpart of fmip_radiance_slurm_sub.py, launched by
fmip_radiance_slurm_main_lmix.py (pattern: fast_scheme
flux_simulator_slurm_main.py / _slurm_sub.py). One process per frequency
chunk AND phase, typically two SLURM jobs per chunk on levante:

    python fmip_radiance_slurm_sub_lmix.py <config.json>

The config (written by the lmix launcher) carries the phase ("lut" or
"radiance"), the sub frequency grid, the column subset / column chunking,
the angular grid, the refinement and LUT flags, the per-chunk FluxSimulator
setup name, and the line-mixing provenance (lmix tag, rosenkranz_adaptation,
shadow catalog path, ECS adaptation constants).

Phases (the line-mixing LUT build can be much slower than the plain one, so
it gets its OWN SLURM job and its own full wall-time budget; the partition
limit here is 8 h):
* phase "lut":      build the chunk LUT (from ALL atmospheres of the input
                    file, on the chunk's sub frequency grid, own cache dir
                    <cwd>/cache/<setup>_<identifier>/) and atomically write
                    the ready marker
                    results/RADIANCE/<run_name>/lut_ready/<identifier>.done.
                    No radiance is simulated.  If the marker exists and
                    recalc_lut = False the job exits immediately, so
                    relaunching the launcher is harmless.
* phase "radiance": NEVER rebuilds the LUT -- it requires the ready marker
                    AND the stored LUT cache directory (otherwise it fails
                    with "run the lut phase first", optionally after waiting
                    lut_wait_seconds), reads the stored LUT (recalc=False)
                    and simulates the column chunks.  Completed column-chunk
                    outputs are skipped (skip_existing_column_chunks) and
                    every NetCDF is written atomically (tmp + os.replace),
                    so a job killed by the wall-time limit is simply
                    resubmitted by rerunning the launcher and continues
                    where it stopped -- a half-written file can never exist
                    and never misleads merge_radiance_chunks.py.

Other behaviour
---------------
* Same simulation setup as fmip_radiance_slurm_sub.py (longwave emission =
  1, gas_scattering = False, no sun, reflectivity = 1 - emissivity
  interpolated onto the SIMULATION wavenumber grid -- here the sub grid of
  this chunk), and the same TOA extraction at each IASI LOS, interpolated in
  cosine zenith at the last level of the surface-first level axis.
* CO2 line mixing: the ARTS global datapath is pointed at the launcher's
  shadow line-catalog tree (CO2-626 bands ECS-adapted over the FULL run
  window, mechanism validated in co2_lmix_rosenkranz_test.py) after EVERY
  FluxSimulator construction and before add_species -- retrieve() inside
  FluxSimulator.__init__ resets the datapath, so this must be repeated for
  the LUT instance and every fresh column-chunk instance.  The line-mixed
  catalogs are then read both by get_lookuptableBatch and by
  radiance_simulator_batch.  FluxSimulator's default 750 GHz ByLine cutoff
  applies (= production); FluxSimulator sets lbl_checked = 1 and thereby
  bypasses the ARTS guard against ByLine cutoff + Rosenkranz Y/DV -- see
  the ra1_nocutoff discussion in co2_lmix_rosenkranz_test.py.
* Configs are validated: this worker only accepts configs from the lmix
  launcher (phase + lmix_tag + shadow_cat keys), and the shadow tree must be
  complete (its .ready marker written by the launcher after the catalog
  write finished) and resolve on this machine (broken symlink farm ->
  reject, rebuild via the launcher).
* Run identity (run_name, output_setup_name, flxsim_setup) carries the
  lmix tag, so results folders and LUT caches never mix with the
  no-line-mixing run.  Output files
  results/RADIANCE/<run_name>/Reference_radiance_TOA_Nf<N_chunk>_
  Nza<N_za>_<output_setup>_<identifier>[_chunk###].nc carry LOS metadata
  and provenance attributes describing the line-mixing setup.
  merge_radiance_chunks.py / convolve_sensor_response.py /
  compare_convolved_with_obs.py process the run folder unchanged (point
  their run_name constant at the lmix run_name).

The script chdirs to its own folder so the FluxSimulator LUT cache always
lives at <scripts>/cache/<setup> on both machines.
"""

import os
import sys
import json
import time
import pathlib
import traceback

import numpy as np
import xarray as xr
from pyarts import arts

import FluxSimulator as fsm
import frtmip_aux_functions as fax

# helpers shared with the non-chunked benchmark (import is side-effect free:
# fmip_radiance_batch.main() is __main__-guarded)
from fmip_radiance_batch import (
    define_abs_species,
    make_gridded_field,
    make_reflectivities,
    refine_all_profiles,
)


# =============================================================================
# %% paths
# =============================================================================

script_dir = pathlib.Path(__file__).parent.resolve()
data_dir = script_dir.parent / "data"
results_folder = script_dir.parent / "results" / "RADIANCE"

atmdata_file = data_dir / "atmdata.nc"
sfcdata_file = data_dir / "sfcdata.nc"
surface_emissivity_file = data_dir / "surface_emissivity.nc"
satdata_file = data_dir / "satdata.nc"


# =============================================================================
# %% phase behaviour constants  (edit here)
# =============================================================================

# radiance phase: seconds to wait (polling every 60 s) for the chunk's LUT
# ready marker before giving up.  0 = fail immediately ("run the lut phase
# first") -- recommended when the launcher is run in strict two-step mode.
lut_wait_seconds = 0

# radiance phase: skip column chunks whose output file already exists.
# Together with the atomic exports this makes killed jobs resumable by just
# rerunning the launcher (LUT and completed column chunks are not redone).
skip_existing_column_chunks = True


# =============================================================================
# %% shadow catalog injection / helpers
# =============================================================================

def point_at_catalog(shadow_dir):
    """
    Replace the arts-cat-data entry of the ARTS global datapath by the
    shadow catalog tree.  Must be called after EVERY FluxSimulator
    construction (and before add_species), because FluxSimulator.__init__
    re-resolves the catalog via pyarts.cat.download.retrieve()
    (same pattern as co2_lmix_rosenkranz_test.py).
    """
    dp = [str(p) for p in arts.globals.parameters.datapath]
    dp = [str(shadow_dir) if "arts-cat-data" in p else p for p in dp]
    arts.globals.parameters.datapath = dp


def validate_shadow_catalog(shadow_cat):
    """
    Reject a missing, incomplete or foreign-machine shadow catalog early
    (before any LUT is built from it): the launcher writes its .ready
    marker only after the full CO2 catalog write finished, every symlink of
    the farm must resolve on this machine, and the adapted CO2 catalog must
    be present as a real file.
    """
    if not (shadow_cat / ".ready").is_file():
        raise ValueError(
            f"shadow catalog {shadow_cat} has no .ready marker -- it is "
            "either not built or a build was interrupted; run "
            "fmip_radiance_slurm_main_lmix.py (it rebuilds the tree)")
    if not (shadow_cat / "lines" / "CO2-626.xml").is_file():
        raise ValueError(
            f"shadow catalog {shadow_cat} is incomplete (missing "
            "lines/CO2-626.xml) -- run fmip_radiance_slurm_main_lmix.py")
    for d in (shadow_cat, shadow_cat / "lines"):
        for entry in d.iterdir():
            if entry.is_symlink() and not entry.exists():
                raise ValueError(
                    f"shadow catalog entry {entry} is a broken symlink -- "
                    "the tree points at an arts-cat-data location that does "
                    "not exist on this machine; rebuild it by running "
                    "fmip_radiance_slurm_main_lmix.py here "
                    "(rebuild_catalogs = True)")


def atomic_write_text(text, out_file):
    """Write a text file atomically (tmp + os.replace)."""
    tmp = out_file.with_name(out_file.name + f".tmp{os.getpid()}")
    with open(tmp, "w") as fout:
        fout.write(text)
    os.replace(str(tmp), str(out_file))


# =============================================================================
# %% main
# =============================================================================

def simulate_frequency_chunk(config):
    """Run one phase of one frequency chunk (see module docstring)."""
    t_start = time.time()

    # FluxSimulator LUT cache is <cwd>/cache/<setup>/ -> pin the cwd
    os.chdir(script_dir)

    identifier = config["identifier"]
    if config.get("viewing_geometry") != "iasi_los":
        raise ValueError("worker requires an IASI LOS config from the current launcher")
    output_setup_name = config["output_setup_name"]

    phase = config.get("phase")
    if phase not in ("lut", "radiance"):
        raise ValueError(
            f"config phase {phase!r} is not 'lut' or 'radiance' -- this "
            "worker only accepts configs written by the current "
            "fmip_radiance_slurm_main_lmix.py")

    # line mixing: only configs from fmip_radiance_slurm_main_lmix.py are
    # accepted (the plain launcher's configs are rejected so an unmixed run
    # can never be simulated by this worker)
    lmix_tag = config.get("lmix_tag")
    if lmix_tag is None or "shadow_cat" not in config:
        raise ValueError(
            "config has no lmix_tag/shadow_cat -- this worker only accepts "
            "configs written by fmip_radiance_slurm_main_lmix.py")
    shadow_cat = pathlib.Path(config["shadow_cat"])
    validate_shadow_catalog(shadow_cat)

    # LUT cache key, re-derived here as the single source of truth: the
    # chunk setup name contains the run's output_setup_name (which carries
    # the lmix tag), so every LUT cache dir is unique and belongs to exactly
    # one output_setup_name.  Configs from an older launcher (cache key
    # without output_setup_name) are rejected.
    flxsim_setup = f"{output_setup_name}_{identifier}"
    if config.get("flxsim_setup") not in (None, flxsim_setup):
        raise ValueError(
            f"config flxsim_setup {config['flxsim_setup']!r} does not match "
            f"the run-keyed name {flxsim_setup!r}; regenerate the configs "
            "with the current launcher"
        )

    # All frequency chunks of the launch share this separate LOS run folder.
    run_name = config["run_name"]
    run_results_folder = results_folder / run_name
    lut_cache_dir = pathlib.Path(os.getcwd()) / "cache" / flxsim_setup
    marker_file = (run_results_folder / "lut_ready"
                   / f"{identifier}.done")

    f_grid = np.asarray(config["f_grid"], dtype=np.float64)
    wvn_grid = arts.convert.freq2kaycm(f_grid)

    start_column = int(config["start_column"])
    chunk_size = int(config["chunk_size"])
    N_za = int(config["N_za"])
    N_aa = int(config["N_aa"])
    refine = bool(config["refine"])
    refinement_steps = int(config["refinement_steps"])
    points_added_per_step = int(config["points_added_per_step"])
    recalc_lut = bool(config["recalc_lut"])
    export_full_field = bool(config["export_full_field"])
    export_TOA_field = bool(config["export_TOA_field"])

    # -------------------------------------------------------------------------
    # phase-specific fast exits BEFORE loading anything heavy
    # -------------------------------------------------------------------------
    if phase == "lut" and marker_file.exists() and not recalc_lut:
        print("=" * 70)
        print(f"LUT job {identifier}: ready marker {marker_file} exists and "
              f"recalc_lut=False -> LUT already built, nothing to do")
        print("=" * 70)
        print(f"frequency chunk {identifier} (lut): "
              f"total wall time {time.time() - t_start:.1f} s")
        return

    if phase == "radiance":
        if not marker_file.exists():
            if lut_wait_seconds <= 0:
                raise ValueError(
                    f"no LUT ready marker {marker_file} -- run the lut phase "
                    "for this chunk first (fmip_radiance_slurm_main_lmix.py "
                    "with phase='lut'), or set lut_wait_seconds > 0 in "
                    "fmip_radiance_slurm_sub_lmix.py to wait for it")
            t_wait = time.time()
            while time.time() - t_wait < lut_wait_seconds:
                time.sleep(60)
                if marker_file.exists():
                    break
            if not marker_file.exists():
                raise TimeoutError(
                    f"waited {lut_wait_seconds:.0f} s for the LUT ready "
                    f"marker {marker_file} -- it still was not written; "
                    "the lut phase job for this chunk failed or is still "
                    "running")
        if not (lut_cache_dir.is_dir() and any(lut_cache_dir.iterdir())):
            raise RuntimeError(
                f"the LUT ready marker {marker_file} exists but the LUT "
                f"cache directory {lut_cache_dir} is missing or empty -- "
                "delete the marker and rerun the lut phase for this chunk")

    # fresh attempt: clear the failure marker of a previous attempt (the
    # launcher treats a .failed next to a missing .done as a hard failure)
    marker_file.with_name(f"{identifier}.failed").unlink(missing_ok=True)

    # -------------------------------------------------------------------------
    # open the input data (same files as fmip_radiance_batch.py)
    # -------------------------------------------------------------------------
    atmdata = xr.open_dataset(atmdata_file)
    sfcdata = xr.open_dataset(sfcdata_file)
    emissivity = xr.open_dataset(surface_emissivity_file)

    n_total = int(atmdata.sizes["idx"])
    n_lev = int(atmdata.sizes["lev"])

    if start_column >= n_total:
        raise ValueError(
            f"start_column={start_column} exceeds the number of columns "
            f"in the input data ({n_total})"
        )
    end_column = min(start_column + int(config["n_columns"]), n_total)
    col_ids = atmdata["idx"].values[start_column:end_column]
    for name, dataset in (("surface", sfcdata), ("emissivity", emissivity)):
        if not np.array_equal(dataset["idx"].values[start_column:end_column], col_ids):
            raise ValueError(f"{name} and atmospheric column indices do not match")
    n_to_run = len(col_ids)
    n_chunks = int(np.ceil(n_to_run / chunk_size))
    if N_aa != 1:
        raise ValueError("IASI LOS requires a single azimuth and no scattering")
    los_subset = fax.load_iasi_los(satdata_file, col_ids)

    # atmospheric species in the input data (volume mixing ratios)
    species_list_of_data = [
        spc for spc in atmdata.data_vars if spc not in ("p", "t", "alt")
    ]

    # Load the profiles (files are TOA-first).
    # * LUT phase: EVERY column of the input file, as in
    #   fmip_radiance_batch.py -- the LUT state-grid (T/p nodes) depends
    #   only on the set of atmospheres, so this keeps the per-chunk LUTs
    #   mutually consistent AND identical to the LUT of a single full-grid
    #   fmip_radiance_batch.py run.
    # * radiance phase: only the columns of this job (the LUT already
    #   exists; refinement acts on each profile independently, so the
    #   subset is refined identically to the full-file case).
    data_slice = slice(None) if phase == "lut" else slice(start_column, end_column)
    p_data = atmdata["p"].values[data_slice]         # (n_used, n_lev)
    t_data = atmdata["t"].values[data_slice]
    z_data = atmdata["alt"].values[data_slice]
    spc_data = {
        spc: atmdata[spc].values[data_slice]
        for spc in species_list_of_data
    }

    if refine:
        n_orig = n_lev
        p_data, t_data, z_data, spc_data, n_lev = refine_all_profiles(
            p_data, t_data, z_data, spc_data,
            refinement_steps, points_added_per_step
        )
        print(f"  profile refinement: "
              f"{n_orig} -> {n_lev} levels "
              f"(steps={refinement_steps}, "
              f"points_added_per_step={points_added_per_step})")

    # sfcdata fields are 1-D coordinate arrays -> positional indexing
    T_sfc_file = sfcdata["temperature"].values[data_slice]
    lat_file = sfcdata["lat"].values[data_slice]
    lon_file = sfcdata["lon"].values[data_slice]

    wvn_em = emissivity["wvn"].values
    eps_subset = emissivity["emissivity"].isel(
        idx=slice(start_column, end_column)).values

    # -------------------------------------------------------------------------
    # run summary
    # -------------------------------------------------------------------------
    print("=" * 70)
    print("FMIP batch spectral-radiance (TOA) -- frequency chunk worker, "
          f"CO2 ECS line mixing ({lmix_tag}), phase = {phase}")
    print(f"  identifier  : {identifier}")
    print(f"  spectrum    : {wvn_grid.min():.1f} - {wvn_grid.max():.1f} cm^-1, "
          f"N_wvn = {len(f_grid)}")
    print(f"  columns     : {col_ids[0]} .. {col_ids[-1]} "
          f"({n_to_run} columns, {n_chunks} column chunk(s) of <= "
          f"{chunk_size})"
          + (f"  [LUT from ALL {n_total} columns of the input file]"
             if phase == "lut" else ""))
    print(f"  levels      : {n_lev}"
          + (f" (refined, {refinement_steps}/{points_added_per_step})"
             if refine else ""))
    print(f"  angular     : N_za = {N_za}, N_aa = {N_aa}")
    print(f"  emission    : longwave/thermal, no sun, gas_scattering = False")
    print(f"  species     : {len(species_list_of_data)} in the data")
    print(f"  line mixing : {lmix_tag} (rosenkranz_adaptation="
          f"{config['rosenkranz_adaptation']}, ECS order="
          f"{config['lmix_adapt_order']}, P0="
          f"{config['lmix_adapt_pressure_Pa']/1e3:.0f} kPa)")
    print(f"  catalog     : shadow {shadow_cat}")
    print(f"  setup name  : {flxsim_setup}")
    print(f"  LUT cache   : {lut_cache_dir}")
    print(f"  LUT marker  : {marker_file}")
    if phase == "radiance":
        print(f"  skip existing column chunks: {skip_existing_column_chunks}")
        print(f"  export TOA field: {export_TOA_field}")
        print(f"  export full field: {export_full_field}")
    else:
        print(f"  recalc LUT  : {recalc_lut}")
    print(f"  results     : {run_results_folder}")
    print("=" * 70)

    run_results_folder.mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # %% atmospheres (surface-first): all columns (lut) or this job's (radiance)
    # ==========================================================================
    n_used = len(p_data)
    atms_all = []
    T_surfs_all = []
    geo_positions_all = []
    for j in range(n_used):
        atms_all.append(make_gridded_field(
            p_data[j][::-1],
            t_data[j][::-1],
            z_data[j][::-1],
            {spc: spc_data[spc][j][::-1]
             for spc in species_list_of_data},
            species_list_of_data,
        ))
        T_surfs_all.append(float(T_sfc_file[j]))
        geo_positions_all.append([float(lat_file[j]), float(lon_file[j])])

    # ==========================================================================
    # %% phase "lut": build the chunk LUT and write the ready marker
    # ==========================================================================
    if phase == "lut":
        t_lut = time.time()
        Flxsim_lut = fsm.FluxSimulator(flxsim_setup)
        # the adapted CO2 catalogs live in the shadow tree -- point at it
        # after construction (retrieve() inside FluxSimulator.__init__ reset
        # the datapath) and again before add_species
        point_at_catalog(shadow_cat)
        Flxsim_lut.set_frequency_grid(f_grid)

        # data species added to the FluxSimulator defaults
        # (H2O + MT-CKD 4.3 continuums, O2/N2 CIA, CO2-CKDMT252, O3,
        # O3-XFIT), same as fmip_radiance_batch.py
        abs_species = define_abs_species(Flxsim_lut, species_list_of_data)
        point_at_catalog(shadow_cat)
        Flxsim_lut.add_species(abs_species, verbose=True)

        Flxsim_lut.emission = 1
        Flxsim_lut.gas_scattering = False

        Flxsim_lut.get_lookuptableBatch(atms_all, recalc=recalc_lut)
        print(f"  LUT ready in {time.time() - t_lut:.1f} s")

        # verify the stored LUT before declaring the chunk ready
        if not (lut_cache_dir.is_dir() and any(lut_cache_dir.iterdir())):
            raise RuntimeError(
                f"get_lookuptableBatch finished but the LUT cache directory "
                f"{lut_cache_dir} is missing or empty -- not writing the "
                "ready marker")

        marker_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            f"LUT ready marker written by fmip_radiance_slurm_sub_lmix.py\n"
            f"time:        {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"identifier:  {identifier}\n"
            f"flxsim_setup: {flxsim_setup}\n"
            f"catalog:     {shadow_cat}\n"
            f"atmospheres used by the LUT: {n_used} of {n_total} "
            f"({n_lev} levels)\n",
            marker_file)
        print(f"  wrote ready marker {marker_file}\n")
        print(f"frequency chunk {identifier} (lut): "
              f"total wall time {time.time() - t_start:.1f} s")
        return

    # ==========================================================================
    # %% phase "radiance": simulate, column chunk by column chunk
    # ==========================================================================
    # the LUT exists (marker + cache dir verified above); radiance_simulator_batch
    # with recalc=False reads the stored LUT of this chunk
    for ck in range(n_chunks):
        c0 = ck * chunk_size
        c1 = min(c0 + chunk_size, n_to_run)

        print("=" * 70)
        print(f"column chunk {ck + 1}/{n_chunks}: "
              f"columns {col_ids[c0]} .. {col_ids[c1 - 1]} ({c1 - c0} columns)")
        print("=" * 70)

        fname = (
            f"Reference_radiance_TOA_Nf{len(f_grid)}"
            f"_Nza{N_za}_{output_setup_name}_{identifier}"
        )
        if n_chunks > 1:
            fname += f"_chunk{ck:03d}"
        out_file = run_results_folder / f"{fname}.nc"
        if skip_existing_column_chunks and out_file.exists():
            print(f"  output exists, skipping (resume after wall-time kill "
                  f"or rerun): {out_file.name}\n")
            continue

        # chunk views of the up-front built (subset) arrays
        atms = atms_all[c0:c1]
        T_surfs = T_surfs_all[c0:c1]
        geo_positions = geo_positions_all[c0:c1]

        # surface altitudes from the (surface-first) compact atmospheres
        surface_altitudes = [atm[1, 0, 0, 0] for atm in atms]

        # per-column surface reflectivity vectors (1 - eps) on the SUB grid
        reflectivities = make_reflectivities(
            eps_subset[c0:c1], wvn_em, wvn_grid)

        # no sun for longwave
        sun_positions = [[] for _ in atms]

        # ---------------------------------------------------------------------
        # FluxSimulator setup (fresh instance per column chunk)
        # ---------------------------------------------------------------------
        t_chunk = time.time()
        Flxsim = fsm.FluxSimulator(flxsim_setup)
        point_at_catalog(shadow_cat)
        Flxsim.set_frequency_grid(f_grid)

        abs_species = define_abs_species(Flxsim, species_list_of_data)
        point_at_catalog(shadow_cat)
        Flxsim.add_species(abs_species, verbose=(ck == 0))

        Flxsim.emission = 1
        Flxsim.gas_scattering = False

        # recalc=False reads the LUT the lut-phase job built for this chunk
        # (setup name is output_setup_name- and chunk-specific, so no other
        # run or job can interfere)
        results = Flxsim.radiance_simulator_batch(
            atms,
            T_surfs,
            surface_altitudes,
            reflectivities,
            geo_positions,
            sun_positions,
            N_za=N_za,
            N_aa=N_aa,
            end_index=-1,
            recalc=False,
        )
        print(f"  chunk simulation done in {time.time() - t_chunk:.1f} s\n")

        # ---------------------------------------------------------------------
        # gather the chunk results (TOA spectral radiance field)
        # ---------------------------------------------------------------------
        n_chunk = c1 - c0

        f_out = np.array(results["f_grid"])
        za_grid = np.array(results["zenith_angle"])
        aa_grid = np.array(results["azimuth_angle"])
        N_wvn_out, N_za_out, N_aa_out = (
            len(f_out), len(za_grid), len(aa_grid)
        )
        if N_wvn_out != len(f_grid):
            raise AssertionError(
                f"results frequency axis {N_wvn_out} does not match the "
                f"requested chunk grid {len(f_grid)}")

        # radiance field is (idx, frequency, lev, zenith, azimuth), with the
        # level axis surface-first (index 0 = SFC, last index = TOA)
        field = np.zeros((n_chunk, N_wvn_out, n_lev, N_za_out, N_aa_out))
        pressure = np.zeros((n_chunk, n_lev))
        altitude = np.zeros((n_chunk, n_lev))
        for i in range(n_chunk):
            rad = np.array(
                results["array_of_spectral_radiance_clearsky"][i]
            )                                          # (N_wvn, n_lev, N_za, N_aa)
            if rad.shape[1] != n_lev:
                raise AssertionError(
                    f"unexpected radiance level axis {rad.shape}, "
                    f"expected {n_lev} levels"
                )
            field[i] = rad
            # stored surface-first, consistent with the radiance field
            pressure[i] = results["array_of_pressure"][i]
            altitude[i] = results["array_of_altitude"][i]

        chunk_los = los_subset[c0:c1]
        toa_rad = fax.interpolate_to_iasi_los(
            field[:, :, -1, :, :], za_grid, aa_grid, chunk_los)

        # quick sanity check for the first profile of the chunk
        r0 = toa_rad[0]
        print(f"  TOA spectral radiance (profile {col_ids[c0]}): "
              f"shape {r0.shape}, min {r0.min():.3e}, max {r0.max():.3e}")
        print(f"  IASI off-nadir angle: {chunk_los[0]:.3f} degrees\n")

        # ---------------------------------------------------------------------
        # export the chunk results
        # ---------------------------------------------------------------------
        ds = xr.Dataset(
            {
                # transpose to the conventional (frequency, idx) layout
                "spectral_radiance_TOA":
                    (["frequency", "idx"],
                     toa_rad.transpose(1, 0),
                     {"units": "W m^-2 Hz^-1 sr^-1 "
                               "(ARTS/DISORT spectral radiance)"}),
                "altitude_min": (["idx"], altitude.min(axis=1),
                                  {"units": "m"}),
                "altitude_max": (["idx"], altitude.max(axis=1),
                                  {"units": "m"}),
            },
            coords={
                "idx": np.array(col_ids[c0:c1], dtype=np.int64),
                "frequency": (["frequency"], f_out, {"units": "Hz"}),
                "wavenumber": (["frequency"],
                                arts.convert.freq2kaycm(f_out),
                                {"units": "cm^-1"}),
            },
        )
        fax.add_iasi_los_metadata(ds, chunk_los)

        # provenance of the line-mixing setup (as passed by the launcher) --
        # update, not assignment: the viewing-geometry provenance written by
        # add_iasi_los_metadata above must survive
        ds.attrs.update({
            "title": "FMIP batch spectral-radiance (TOA) -- CO2 ECS "
                     f"line-mixing run, chunk {identifier}",
            "lmix_variant": str(lmix_tag),
            "rosenkranz_adaptation": int(config["rosenkranz_adaptation"]),
            "lmix_ecs_source": "ecs_dataAddRodrigues1997 (CO2 x N2/O2) + "
                               "ecs_dataAddMeanAir (AIR/Bath, "
                               f"vmr N2={config['lmix_ecs_air_vmr'][0]}, "
                               f"O2={config['lmix_ecs_air_vmr'][1]})",
            "lmix_adapt_order": int(config["lmix_adapt_order"]),
            "lmix_adapt_pressure_Pa": float(config["lmix_adapt_pressure_Pa"]),
            "lmix_adapt_t_grid_K": " ".join(
                f"{t:.1f}" for t in config["lmix_adapt_t_grid_K"]),
            "lmix_adapt_wvn_pad_cm": float(config["lmix_adapt_wvn_pad_cm"]),
            "lmix_bands_adapted": "CO2-626 only covering the full run "
                                  "window (ByRovibLinearDipoleLineMixing)",
            "catalog": str(shadow_cat),
            "fluxsimulator_cutoff": "True (default); lbl_checked bypassed "
                                    "by FluxSimulator -- ByLine cutoff + "
                                    "Rosenkranz Y/DV not officially "
                                    "supported, see co2_lmix_rosenkranz_test.py",
            "setup_name": flxsim_setup,
        })

        if export_TOA_field:
            # TOA spectral radiance field, (frequency, idx, zenith, azim)
            ds["spectral_radiance_TOA_field"] = (
                ["frequency", "idx", "zenith", "azimuth"],
                field[:, :, -1, :, :].transpose(1, 0, 2, 3),
                {"units": "W m^-2 Hz^-1 sr^-1"},
            )

        if export_full_field:
            # full altitude-resolved cube, (frequency, idx, lev, zenith, azim),
            # level axis kept surface-first (index 0 = SFC, -1 = TOA)
            ds["spectral_radiance_field"] = (
                ["frequency", "idx", "lev", "zenith", "azimuth"],
                field.transpose(1, 0, 2, 3, 4),
                {"units": "W m^-2 Hz^-1 sr^-1",
                 "note": "level axis surface-first (index 0 = SFC, -1 = TOA)"},
            )

        # atomic export: the file exists iff it is complete
        tmp_file = out_file.with_name(out_file.name + f".tmp{os.getpid()}")
        ds.to_netcdf(str(tmp_file))
        os.replace(str(tmp_file), str(out_file))
        print(f"  exported {out_file}\n")

    print(f"frequency chunk {identifier} (radiance): "
          f"total wall time {time.time() - t_start:.1f} s")


# =============================================================================
# %% entry point
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: python fmip_radiance_slurm_sub_lmix.py <config.json>"
        )

    config_file = sys.argv[1]

    with open(config_file) as fin:
        config = json.load(fin)

    print("======================================================================")
    print("\n...start calculating")
    print(config_file)

    try:
        simulate_frequency_chunk(config)
    except Exception:
        # leave a failure report for the LUT phase so the launcher (phase
        # "all") can abort its marker wait instead of waiting forever
        try:
            if config.get("phase") == "lut":
                failed = (results_folder / config["run_name"] / "lut_ready"
                          / f"{config['identifier']}.failed")
                atomic_write_text(
                    f"lut phase FAILED at "
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"config: {config_file}\n\n"
                    f"{traceback.format_exc()}",
                    failed)
        except Exception:
            print("could not write the .failed marker")
        raise

    print("\n...done calculating")
    print("______________________________________________________________________\n")
