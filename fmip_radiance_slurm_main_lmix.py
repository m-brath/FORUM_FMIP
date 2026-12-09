#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FMIP batch spectral-radiance benchmark -- SLURM launcher for the CO2 ECS
line-mixing run (frequency chunks, rosenkranz_adaptation arm), TWO-PHASE
execution.

Line-mixing variant of fmip_radiance_slurm_main.py, same two-file pattern:

    this script  -> builds ONE shadow line-catalog tree for the WHOLE run
                    window, then slices the full simulation frequency grid
                    into frequency chunks, writes TWO JSON configs per chunk
                    (LUT phase + radiance phase), and dispatches the jobs of
                    the selected phase,
    _sub_lmix.py -> reads one config and runs ONE phase for that frequency
                    chunk with the ARTS datapath pointed at the shadow
                    catalog (all columns are looped inside the job, in
                    column chunks).

Two-phase execution (why and how)
---------------------------------
The line-mixing LUT build of a chunk can be much slower than the plain one,
and the partition wall-time limit here is 8 h (requested runtime:
slurm_runtime).  So the LUT and the radiance simulation of every frequency
chunk are SEPARATE jobs, each with its own full wall-time budget, driven by
the `phase` constant:

    phase = "lut"       one job per frequency chunk: builds the chunk LUT
                        and writes the ready marker
                        results/RADIANCE/<run_name>/lut_ready/<identifier>.done
                        (already-built LUTs exit immediately unless
                        recalc_lut = True),
    ... wait for the queue to drain ...
    phase = "radiance"  one job per frequency chunk: requires the ready
                        marker + stored LUT, simulates the column chunks;
                        completed column-chunk outputs are skipped and all
                        NetCDFs are written atomically, so a job killed by
                        the wall-time limit is simply resubmitted by
                        rerunning the launcher and continues where it
                        stopped,
    phase = "all"       both back to back (direct non-SLURM mode; on SLURM
                        WITHOUT job dependencies -- sbatch_simple takes no
                        --dependency -- the radiance jobs then fail fast
                        unless lut_wait_seconds > 0 in the sub script).

Both config sets (config_lut_*.json / config_sim_*.json) are always written.

Difference to the plain launcher
--------------------------------
* Shadow catalog (built once here, BEFORE any job is dispatched; the jobs
  only read it): the CO2-626 bands overlapping the full simulation grid
  (padded by adapt_wvn_pad) are converted to ECS line mixing via
  ws.abs_lines_per_speciesAdaptOnTheFlyLineMixing(...,
  rosenkranz_adaptation=...) -- ECS Rodrigues1997 (CO2 x N2/O2) +
  ecs_dataAddMeanAir bath, order 2 (Y + G + DV), the only ECS path defined
  for CO2 (ByRovibLinearDipoleLineMixing).  The mechanism (and the caveat
  that FluxSimulator's 750 GHz ByLine cutoff combined with Rosenkranz Y/DV
  bypasses ARTS' lbl_checked guard) is validated in
  co2_lmix_rosenkranz_test.py; here it is applied over the full IASI+SRF
  window, i.e. to the CO2-626 nu4 AND nu3 branches.
  The tree lives in results/LMIX_TEST/ and its name encodes the adaptation
  constants AND the padded window, so a changed setup can never silently
  reuse an old tree; an existing, complete tree is reused (rebuild_catalogs
  = True forces a rebuild; delete the folder manually if the ECS data
  source or the bath VMRs changed).  Completeness is guaranteed by a .ready
  marker written only after the full catalog write finished -- an
  interrupted build (login-node kill) can never leave a half-written tree
  that passes validation.  A band whose adaptation fails (robust fallback,
  "Bad eigenvalue adaptation") aborts the launcher -- a partially mixed
  catalog must not enter a benchmark run.
* Run identity: output_setup_name carries the lmix tag (ra0 / ra1), so the
  run folder results/RADIANCE/<run_name>/, the configs/<run_name>/ folder
  and the per-chunk LUT cache dirs cache/<output_setup_name>_<identifier>/
  never mix with the plain (no-line-mixing) run.
* The configs additionally carry the phase, the shadow-catalog path and the
  adaptation constants (provenance); fmip_radiance_slurm_sub_lmix.py
  rejects configs without them.

Frequency chunking, LUT ownership, column subset handling and the SLURM
dispatch are otherwise exactly as in fmip_radiance_slurm_main.py -- see its
docstring.

On levante (SLURM)
------------------
`sbatch_simple` is installed there; the launcher dispatches with

    sbatch_simple <partition> <jobname> <mem> <runtime> \
        python fmip_radiance_slurm_sub_lmix.py <config.json>

The shadow catalog is built on the machine the launcher runs on (the login
node for a real launch) and is read by the jobs through the shared
filesystem.  If the symlink farm ever breaks (arts-cat-data at a different
path on another machine), rerun this launcher to rebuild it.

On this machine `sbatch_simple` does not exist and the launcher instead runs
the sub-scripts directly and sequentially with the current python (the
pyarts env); no log files are written (direct console output).
Set use_slurm to force either mode.

Environment (mamba/conda): pyarts (pyarts 2.6 + FluxSimulator, NOT pyarts3).
Run from the scripts/ directory (LUT cache: <cwd>/cache/<setup_name>/).
"""

import os
import sys
import json
import time
import shutil
import pathlib
import subprocess

import numpy as np

from fmip_radiance_batch import define_frequency_grid
from pyarts import arts, cat
from pyarts.arts.convert import kaycm2freq
from pyarts.workspace import Workspace


# =============================================================================
# %% paths / constants  (edit here)
# =============================================================================

script_dir = pathlib.Path(__file__).parent.resolve()

# where the per-chunk JSON configs are written; like the results, every
# run gets its own sub folder configs/<run_name>/ (see run_name below)
config_path = script_dir.parent / "configs"

# shadow line-catalog trees live with the other line-mixing artifacts
lmix_results_base = script_dir.parent / "results" / "LMIX_TEST"

# -----------------------------------------------------------------------------
# full longwave (wavenumber) grid -- same definition as fmip_radiance_batch.py
# -----------------------------------------------------------------------------

use_limits = False

fac = 50
if use_limits:
    wvn_min = 2350.0                  # cm^-1
    wvn_max = 2500.0                  # cm^-1
    N_wvn = int((wvn_max - wvn_min) * fac + 1)  # number of wavenumbers of the full grid
else:
    N_wvn = (2179) * fac + 1          # total number of wavenumbers of the full grid


# -----------------------------------------------------------------------------
# CO2 line mixing (ECS adaptation)  (edit here)
# -----------------------------------------------------------------------------
# rosenkranz_adaptation: 0 = Rosenkranz Y/G/DV parameters fitted through the
# EIGENVALUES of the ECS relaxation matrix; 1 = direct Rosenkranz first/
# second-order expressions.  The full mechanism is documented in
# co2_lmix_rosenkranz_test.py.
rosenkranz_adaptation = 0
lmix_tag = f"ra{rosenkranz_adaptation}"

adapt_order = 2                  # 2 = Y + G + DV; 1 would be Y only
adapt_pressure = 50e3            # Pa, reference pressure of the adaptation
adapt_tgrid = np.linspace(160.0, 280.0, 13)  # K, adaptation temperature grid
adapt_wvn_pad = 40.0             # cm^-1 band-selection pad around the full
                                 # simulation window (> 750 GHz cutoff = 25 cm^-1)
ecs_air_vmr = [0.78, 0.21]       # N2 / O2 VMRs for the AIR (Bath) ECS entry

rebuild_catalogs = False         # force rebuild of the shadow catalog tree

# -----------------------------------------------------------------------------
# execution phase (see the module docstring for the two-step workflow)
# -----------------------------------------------------------------------------
# "lut":      dispatch only the per-chunk LUT jobs (step 1 on SLURM)
# "radiance": dispatch only the per-chunk simulation jobs (step 2, AFTER the
#             LUT jobs have finished -- check the lut_ready markers)
# "all":      both, back to back (direct mode; no job dependencies on SLURM)
phase = "lut"

# -----------------------------------------------------------------------------
# frequency chunking (the SLURM job dimension)
# -----------------------------------------------------------------------------
freq_per_chunk = 400  # number of frequencies per frequency chunk / job

# -----------------------------------------------------------------------------
# column subset / column chunking (looped INSIDE each job, as in
# fmip_radiance_batch.py)
# -----------------------------------------------------------------------------
start_column = 0     # first (file order) column to process
n_columns = 20000       # number of columns to process
chunk_size = 2000      # number of columns per radiance_simulator_batch call

# angular grid, shared by every profile of every batch call
N_za = 20            # number of zenith angles
N_aa = 1             # number of azimuth angles

# profile refinement (see fmip_radiance_batch.py)
refine = True
refinement_steps = 1
points_added_per_step = 3

# If True, FORCE recalculation of the per-chunk LUT even if a stored one
# exists in the chunk's cache dir (lut phase only).
recalc_lut = False

# output options (passed through to the sub script, radiance phase only)
export_full_field = False   # also store the full (frequency, idx, lev, za, aa)
                            # cube in the chunk files

export_TOA_field = False     # also store the TOA (frequency, idx, za, aa) field


# FluxSimulator setup name BASE label (used only to build output_setup_name
# below). Each frequency chunk uses the cache key
# f"{output_setup_name}_{identifier}", so every chunk of every run has its
# own, unique LUT cache dir.
setup_name = "fmip_radiance_batch_slurm"

# Run identity: every launch writes its results into the sub folder
# results/RADIANCE/<run_name>/ (shared by all frequency chunks of this
# launch), keeping different runs/configurations apart. Passed to the
# sub-scripts through the config. The lmix tag in output_setup_name keeps
# the line-mixing run apart from the plain run (results, configs AND LUT
# cache dirs).
output_setup_name = f"{setup_name}_{lmix_tag}_newrun"
run_name = f"{output_setup_name}_Nf{N_wvn}_Nza{N_za}"

# SLURM job log files (*.out / *.err): Slurm writes them into the directory
# the submission runs from, so sbatch_simple is dispatched with this folder
# as cwd (keeps the scripts/ folder clean). Defaults to a logs sub folder of
# the run's results folder. Ignored in direct (non-SLURM) mode.
slurm_logs_dir = (script_dir.parent / "results" / "RADIANCE"
                  / run_name / "logs")

# -----------------------------------------------------------------------------
# SLURM dispatch
# -----------------------------------------------------------------------------
# None -> auto: use sbatch_simple when it is found on PATH (levante),
#          otherwise run the sub-scripts directly and sequentially (local).
# True/False -> force SLURM / direct mode.
use_slurm = None

# arguments for sbatch_simple <partition> <jobname> <mem> <runtime>
# NOTE: the partition wall-time limit here is 8 h; the phases of
# fmip_radiance_slurm_sub_lmix.py are separated so that BOTH the LUT build
# and the simulation can use a full budget independently, and killed
# simulation jobs are resumable (rerun the launcher in phase "radiance").
slurm_partition = "compute"
slurm_mem = "128"            # GB per job
slurm_runtime = "08:00:00"   # HH:MM:SS

# write the configs but do not start the jobs (the shadow catalog is still
# built, so a later sbatch of the configs needs no build step)
only_configs = False


# =============================================================================
# %% shadow catalog construction (ECS adaptation, full run window)
# =============================================================================

def shadow_tree_ready(shadow):
    """
    True if the shadow catalog tree is COMPLETE and its symlink farm
    resolves.  The launcher writes the .ready marker only after the full
    CO2 catalog write finished, so a build interrupted by a wall-time kill
    never passes.  (A tree built on another machine points at an
    arts-cat-data location that may not exist here -> broken symlinks ->
    rebuild.)
    """
    if not (shadow / ".ready").is_file():
        return False
    lines = shadow / "lines"
    if not (lines / "CO2-626.xml").is_file():
        return False
    for d in (shadow, lines):
        for entry in d.iterdir():
            if entry.is_symlink() and not entry.exists():
                return False
    return True


def build_shadow_catalog(shadow, wvn_lo, wvn_hi):
    """
    Build the shadow catalog tree for the whole run window [wvn_lo, wvn_hi]
    (already padded by adapt_wvn_pad).

    Same mechanism as co2_lmix_rosenkranz_test.py: read the CO2 line catalog
    from the default arts-cat-data, flag every CO2-626 band with lines
    overlapping the window as ByRovibLinearDipoleLineMixing, adapt it with
    the ECS machinery (Rodrigues1997 N2/O2 colliders + MeanAir Bath entry,
    rosenkranz_adaptation constant), and write the full CO2 catalog
    (adapted + untouched bands) into <shadow>/lines/CO2-*.xml.  Everything
    else in the catalog directory is symlinked from the original tree.

    An existing .ready marker is removed at the start and written (last,
    atomically) only after the full catalog write finished; if any selected
    band fell back to the no-line-mixing state ("Bad eigenvalue adaptation")
    the build aborts -- a partially mixed catalog must not enter a benchmark
    run.  Returns (n_selected, n_adapted).
    """
    # a rebuild of an existing tree starts by invalidating its .ready marker
    ready = shadow / ".ready"
    if ready.is_file():
        ready.unlink()

    src = next(pathlib.Path(str(p))
               for p in arts.globals.parameters.datapath
               if "arts-cat-data" in str(p))
    lines_dir = shadow / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)

    # symlink everything except the CO2 line files (those get rewritten)
    for entry in src.iterdir():
        if entry.name == "lines":
            continue
        link = shadow / entry.name
        if not link.is_symlink() or link.readlink() != entry:
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(entry)
    for entry in sorted((src / "lines").iterdir()):
        if entry.name.startswith("CO2-"):
            continue                     # written by ARTS below
        link = lines_dir / entry.name
        if not link.is_symlink() or link.readlink() != entry:
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(entry)

    # --- read CO2 catalogs, select window-overlapping 626 bands ------------
    ws = Workspace(verbosity=0)
    ws.abs_species = [[arts.SpeciesTag("CO2")]]
    ws.abs_lines_per_speciesReadSpeciesSplitCatalog(basename="lines/")
    lines = ws.abs_lines_per_species.value

    f_lo = arts.convert.kaycm2freq(wvn_lo)
    f_hi = arts.convert.kaycm2freq(wvn_hi)
    selected_pos = []
    for i, band in enumerate(lines[0]):
        if str(band.quantumidentity).split()[0] != "CO2-626":
            continue
        f0 = np.array([ln.F0 for ln in band.lines])
        if f0.max() >= f_lo and f0.min() <= f_hi:
            band.population = "ByRovibLinearDipoleLineMixing"
            selected_pos.append(i)
    print(f"  {len(selected_pos)} CO2-626 bands overlap "
          f"[{wvn_lo:.0f}, {wvn_hi:.0f}] cm^-1 -> selected for ECS adaptation")

    # --- ECS adaptation (verbosity 3 so OUT3 fallback warnings reach stdout)
    ws_ad = Workspace(verbosity=3)
    ws_ad.abs_species = [[arts.SpeciesTag("CO2")]]
    ws_ad.abs_lines_per_species = lines
    ws_ad.Wigner6Init()
    ws_ad.ecs_dataInit()
    ws_ad.ecs_dataAddRodrigues1997()
    ws_ad.ecs_dataAddMeanAir(vmrs=ecs_air_vmr,
                             specs=[arts.SpeciesTag("N2"),
                                    arts.SpeciesTag("O2")])
    t0 = time.time()
    ws_ad.abs_lines_per_speciesAdaptOnTheFlyLineMixing(
        t_grid=adapt_tgrid, pressure=adapt_pressure,
        order=adapt_order, robust=1,
        rosenkranz_adaptation=rosenkranz_adaptation)
    print(f"  ECS adaptation (order={adapt_order}, "
          f"P0={adapt_pressure/1e3:.0f} kPa, "
          f"rosenkranz_adaptation={rosenkranz_adaptation}) "
          f"done in {time.time() - t0:.0f} s")

    # --- every selected band must carry Y (and DV) parameters ---------------
    # (read the adapted bands back out of the workspace; the python-side
    # copies were not touched by the method)
    adapted = ws_ad.abs_lines_per_species.value
    n_ok = n_bad = 0
    for i in selected_pos:
        band = adapted[0][i]
        lss = band.lines[0].lineshape       # per-broadener shape models
        order_ok = (str(lss[0].Y.type) != "None"
                    and (adapt_order < 2 or str(lss[0].DV.type) != "None"))
        if order_ok:
            n_ok += 1
        else:
            n_bad += 1
            print(f"    WARNING: band {band.quantumidentity} fell back to "
                  f"no line mixing (Bad eigenvalue adaptation)")
    print(f"  bands adapted {n_ok}, fallback (no Y/DV) {n_bad}")
    if n_bad > 0:
        raise RuntimeError(
            f"{n_bad}/{len(selected_pos)} CO2-626 bands fell back to the "
            "no-line-mixing state -- refusing a partially mixed shadow "
            "catalog for a benchmark run")

    # --- write the full CO2 catalog into the shadow tree --------------------
    ws_ad.abs_lines_per_speciesWriteSpeciesSplitCatalog(
        output_file_format="ascii", basename=str(lines_dir) + "/")
    written = sorted(p.name for p in lines_dir.glob("CO2-*.xml"))
    print(f"  wrote {written} into {lines_dir}")

    # --- completeness marker, written LAST and atomically -------------------
    tmp = shadow / ".ready.tmp"
    with open(tmp, "w") as fout:
        fout.write(
            "shadow catalog built by fmip_radiance_slurm_main_lmix.py\n"
            f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"bands selected {len(selected_pos)}, adapted {n_ok}, "
            f"fallback {n_bad}\n"
            f"rosenkranz_adaptation={rosenkranz_adaptation} "
            f"order={adapt_order} P0={adapt_pressure} Pa "
            f"T={adapt_tgrid[0]:.1f}-{adapt_tgrid[-1]:.1f} K "
            f"x{len(adapt_tgrid)}\n"
            f"window [{wvn_lo:.2f}, {wvn_hi:.2f}] cm^-1\n")
    os.replace(str(tmp), str(ready))

    return len(selected_pos), n_ok


# =============================================================================
# %% main
# =============================================================================

def main():
    if phase not in ("lut", "radiance", "all"):
        raise ValueError("phase must be 'lut', 'radiance' or 'all'")
    phases_now = ("lut", "radiance") if phase == "all" else (phase,)

    # -------------------------------------------------------------------------
    # full frequency grid and its chunking
    # -------------------------------------------------------------------------

    if use_limits:
        include_sensor_response = False  # extend range by the sensor response wvn axis
        wvn_grid = np.linspace(wvn_min, wvn_max, N_wvn)
        f_grid = kaycm2freq(wvn_grid)
    else:
        include_sensor_response = True  # extend range by the sensor response wvn axis
        f_grid, wvn_grid = define_frequency_grid(
            N_wvn, include_sensor_response=include_sensor_response)

    n_f_chunks = int(np.ceil(len(f_grid) / freq_per_chunk))

    # -------------------------------------------------------------------------
    # column subset (same for every job; looped inside the sub script)
    # -------------------------------------------------------------------------
    n_to_run = n_columns

    # -------------------------------------------------------------------------
    # shadow catalog for the WHOLE run window (name encodes the adaptation
    # constants and the padded window so no stale tree can be reused)
    # -------------------------------------------------------------------------
    cat.download.retrieve(verbose=False)
    print("ARTS datapath:", [str(p) for p in arts.globals.parameters.datapath])

    wvn_lo = float(wvn_grid.min()) - adapt_wvn_pad
    wvn_hi = float(wvn_grid.max()) + adapt_wvn_pad
    shadow = (lmix_results_base
              / f"catdata_{lmix_tag}"
              f"_o{adapt_order}_p{int(round(adapt_pressure / 1e3))}kPa"
              f"_T{int(round(adapt_tgrid[0]))}-{int(round(adapt_tgrid[-1]))}"
              f"x{len(adapt_tgrid)}"
              f"_bath{ecs_air_vmr[0]}-{ecs_air_vmr[1]}"
              f"_w{int(round(wvn_lo))}-{int(round(wvn_hi))}cm")
    reuse = shadow_tree_ready(shadow) and not rebuild_catalogs

    # -------------------------------------------------------------------------
    # run summary
    # -------------------------------------------------------------------------
    slurm_mode = (shutil.which("sbatch_simple") is not None
                  if use_slurm is None else bool(use_slurm))

    print("=" * 70)
    print("FMIP batch spectral-radiance -- frequency-chunk launcher "
          f"(CO2 ECS line mixing, {lmix_tag})")
    print(f"  spectrum    : {wvn_grid.min():.1f} - {wvn_grid.max():.1f} cm^-1, "
          f"N_wvn = {N_wvn}")
    print(f"  line mixing : rosenkranz_adaptation={rosenkranz_adaptation}, "
          f"ECS order={adapt_order}, P0={adapt_pressure/1e3:.0f} kPa, "
          f"T {adapt_tgrid[0]:.0f}-{adapt_tgrid[-1]:.0f} K "
          f"x {len(adapt_tgrid)} pts")
    print(f"  shadow cat  : {shadow}")
    print(f"                {'complete (.ready), reusing (rebuild_catalogs=True to force)' if reuse else 'BUILDING before dispatch'}")
    print(f"  phase       : {phase} "
          f"(dispatching: {', '.join(phases_now)})")
    if slurm_mode and phase == "all":
        print("                NOTE: on SLURM 'all' submits the radiance jobs "
              "WITHOUT a job dependency (sbatch_simple takes no "
              "--dependency); they fail fast unless lut_wait_seconds > 0 in "
              "fmip_radiance_slurm_sub_lmix.py. Prefer the two-step mode: "
              "phase='lut', wait for the queue, then phase='radiance'.")
    print(f"  freq chunks : {n_f_chunks} chunk(s) of <= {freq_per_chunk} "
          f"frequencies ({len(f_grid)} total)")
    print(f"  columns     : {start_column} .. {start_column + n_to_run - 1} "
          f"({n_to_run} columns, column chunks of <= {chunk_size} inside jobs)")
    print(f"  angular     : N_za = {N_za}, N_aa = N_aa = {N_aa}")
    print(f"  setup base  : {setup_name}")
    print(f"  run folder  : results/RADIANCE/{run_name}/")
    print(f"  configs     : {config_path / run_name}")
    print(f"  slurm logs  : {slurm_logs_dir}")
    print(f"  dispatch    : "
          f"{'sbatch_simple (' + slurm_partition + ', ' + slurm_runtime + ')' if slurm_mode else 'direct sequential run'}")
    print("=" * 70)

    if not reuse:
        t0 = time.time()
        n_sel, n_ok = build_shadow_catalog(shadow, wvn_lo, wvn_hi)
        print(f"  shadow catalog {shadow} built in {time.time() - t0:.0f} s "
              f"({n_sel} bands selected, {n_ok} adapted)\n")

    # -------------------------------------------------------------------------
    # two configs + (selected phase) one job per frequency chunk
    # -------------------------------------------------------------------------
    config_dir = config_path / run_name
    config_dir.mkdir(parents=True, exist_ok=True)

    if slurm_mode:
        # submission directory for sbatch_simple -> Slurm log files land here
        slurm_logs_dir.mkdir(parents=True, exist_ok=True)

    joblist = []
    for i in range(n_f_chunks):
        i0 = int(i * freq_per_chunk)
        i1 = min(int((i + 1) * freq_per_chunk), len(f_grid))
        sub_f_grid = f_grid[i0:i1]

        fmin = int(np.min(sub_f_grid) / 1e9)
        fmax = int(np.max(sub_f_grid) / 1e9)
        identifier = (f"fchunk{i:03d}"
                      f"_fmin{fmin:07d}_fmax{fmax:07d}GHz"
                      f"_N{len(sub_f_grid)}")

        base_config = {
            "f_grid": [float(f) for f in sub_f_grid],
            "identifier": identifier,
            # FluxSimulator setup of this chunk -> own LUT cache dir, keyed
            # by the run's output_setup_name (fmip_radiance_slurm_sub_lmix.py
            # re-derives this name and rejects configs that do not match)
            "flxsim_setup": f"{output_setup_name}_{identifier}",
            "output_setup_name": output_setup_name,
            "viewing_geometry": "iasi_los",
            "start_column": int(start_column),
            "n_columns": int(n_to_run),
            "chunk_size": int(chunk_size),
            "N_za": int(N_za),
            "N_aa": int(N_aa),
            "refine": bool(refine),
            "refinement_steps": int(refinement_steps),
            "points_added_per_step": int(points_added_per_step),
            "recalc_lut": bool(recalc_lut),
            "export_full_field": bool(export_full_field),
            "export_TOA_field": bool(export_TOA_field),
            # results sub folder name shared by all chunks of this run
            "run_name": run_name,
            # ---- line mixing (fmip_radiance_slurm_sub_lmix.py injects the
            # shadow catalog into the ARTS datapath and echoes this
            # provenance into the output files)
            "lmix_tag": lmix_tag,
            "rosenkranz_adaptation": int(rosenkranz_adaptation),
            "shadow_cat": str(shadow),
            "lmix_adapt_order": int(adapt_order),
            "lmix_adapt_pressure_Pa": float(adapt_pressure),
            "lmix_adapt_t_grid_K": [float(t) for t in adapt_tgrid],
            "lmix_adapt_wvn_pad_cm": float(adapt_wvn_pad),
            "lmix_ecs_air_vmr": [float(v) for v in ecs_air_vmr],
        }

        # both phase configs are always written; only the selected phase(s)
        # are dispatched (the sub script decides phase from the config)
        phase_configs = {
            "lut": config_dir / f"config_lut_{identifier}.json",
            "radiance": config_dir / f"config_sim_{identifier}.json",
        }
        for ph, cfg_filename in phase_configs.items():
            with open(cfg_filename, "w") as fout:
                json.dump(dict(base_config, phase=ph), fout)

        for ph in phases_now:
            cfg_filename = phase_configs[ph]
            job_tag = "lut" if ph == "lut" else "sim"
            jobname = f"rad_lmix_{job_tag}_{i:05d}_{setup_name}"

            python_str = [sys.executable,
                          str(script_dir / "fmip_radiance_slurm_sub_lmix.py"),
                          str(cfg_filename)]

            if slurm_mode:
                command_str = (["sbatch_simple", slurm_partition, jobname,
                                slurm_mem, slurm_runtime] + python_str)
            else:
                command_str = python_str

            print(f"sending to queue ({ph}):" if slurm_mode
                  else f"starting job ({ph}):")
            for cmd_str_i in command_str:
                print(f"  {cmd_str_i}")

            joblist.append({"job": i, "phase": ph,
                            "config": str(cfg_filename)})

            if not only_configs:
                if slurm_mode:
                    # submit from the log folder: Slurm writes the job *.out /
                    # *.err files into the submission directory, and the job's
                    # own cwd is pinned to scripts/ by the sub script (LUT
                    # cache), so the log location has no side effects
                    subprocess.run(command_str, cwd=slurm_logs_dir)
                else:
                    # run sequentially and fail loudly on a broken chunk
                    subprocess.run(command_str, check=True)

            print("  ")

    print("Jobs send to queue:" if slurm_mode else "Jobs run:")
    for job in joblist:
        print(f"  job: {job['job']} [{job['phase']}]; {job['config']}")
    print("=======================================================================")
    print(f"{len(joblist)} jobs "
          f"{'send to the queue' if slurm_mode else 'run'}")
    print("  ")

    return joblist


if __name__ == "__main__":
    main()
