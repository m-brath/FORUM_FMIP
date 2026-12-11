#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FMIP batch spectral-radiance benchmark -- SLURM launcher for the CO2 ECS
line-mixing run (frequency chunks, rosenkranz_adaptation arm), ORCHESTRATING
ALL STAGES: parallel shadow-catalog build, per-chunk LUT, per-chunk radiance.

Counterpart of fmip_radiance_slurm_sub_lmix.py (and of the plain
fmip_radiance_slurm_main.py).  This script

    1. builds the shadow line-catalog tree PARALLELIZED over SLURM jobs:
       `catalog_parts` part jobs each ECS-adapt one shard of the CO2-626
       bands (band adaptation is independent of the other bands), and one
       combine job splices the shards back into a single catalog tree and
       writes the .ready completeness marker;
    2. dispatches the per-frequency-chunk LUT jobs;
    3. dispatches the per-frequency-chunk radiance jobs.

Which stages run is set by the `phase` constant:

    "catalog"   only stage 1 (parts -> wait -> combine -> wait .ready)
    "lut"       only stage 2
    "radiance"  only stage 3
    "all"       stage 1 -> wait -> stage 2 -> wait for all LUT markers ->
                stage 3, all in ONE blocking launcher run -- run this inside
                tmux/screen on the login node!  Individual phases stay
                available for manual two-step control.

RESUME semantics: every stage is marker-driven and idempotent
(<catalog>/parts/partNNN.done, <catalog>/.ready,
results/RADIANCE/<run_name>/lut_ready/<identifier>.done,
column-chunk output files).  Interrupting the launcher (Ctrl-C, wall time,
crash) and rerunning it continues where it stopped; a failed job writes a
.failed marker and the launcher aborts pointing at it.  rebuild_catalogs =
True forces a full catalog rebuild (it invalidates the tree by passing
force=True to the catalog jobs).

Shadow catalog
--------------
The CO2-626 bands overlapping the full simulation grid (padded by
adapt_wvn_pad) are converted to ECS line mixing via
ws.abs_lines_per_speciesAdaptOnTheFlyLineMixing(...,
rosenkranz_adaptation=...) -- ECS Rodrigues1997 (CO2 x N2/O2) +
ecs_dataAddMeanAir bath, order 2 (Y + G + DV), the only ECS path defined
for CO2 (ByRovibLinearDipoleLineMixing).  The mechanism is validated in
co2_lmix_rosenkranz_test.py; here it is applied over the full IASI+SRF
window, i.e. to the CO2-626 nu4 AND nu3 branches.  The sharded build and
its reassembly are implemented in fmip_radiance_lmix_catalog.py.  The
shadow tree is RUN-SPECIFIC: it lives in its own sub folder
results/LMIX_TEST/<run_name>/ (like the radiance products) so every run
has its own catalog, and its name additionally encodes the adaptation
constants, the padded window AND the part count, so a changed setup can
never silently reuse an old tree.  Note the consequence: a rerun under a
DIFFERENT run_name rebuilds the catalog even if the adaptation constants
are identical (~30 min with 20 part jobs).  Every stage runs with its own
wall-time constant (slurm_runtime_catalog for the part/combine jobs,
slurm_runtime_lut and slurm_runtime_radiance for the chunk jobs); with 20
part jobs a part adapts only ~1/20 of the selected bands, far below even
the catalog budget.

Difference to the plain launcher
--------------------------------
* Run identity: output_setup_name carries the lmix tag (ra0 / ra1), so the
  run folder results/RADIANCE/<run_name>/, the configs/<run_name>/ folder
  and the per-chunk LUT cache dirs cache/<output_setup_name>_<identifier>/
  never mix with the plain (no-line-mixing) run.
* Configs additionally carry the phase / stage, the shadow-catalog path and
  the adaptation constants (provenance); the workers reject configs without
  them.

Frequency chunking, LUT ownership, column subset handling and the SLURM
dispatch are otherwise exactly as in fmip_radiance_slurm_main.py -- see its
docstring.

On levante (SLURM)
------------------
`sbatch_simple` is installed there; every job is dispatched with

    sbatch_simple <partition> <jobname> <mem> <runtime> \
        python <worker script> <config.json>

sbatch_simple takes no --dependency, so the launcher enforces the stage
order itself by polling the markers (report every wait_poll_seconds).

On this machine `sbatch_simple` does not exist and the launcher instead runs
the worker scripts directly and sequentially with the current python (the
pyarts env); no log files are written (direct console output).
Set use_slurm to force either mode.

Environment (mamba/conda): pyarts (pyarts 2.6 + FluxSimulator, NOT pyarts3).
Run from the scripts/ directory (LUT cache: <cwd>/cache/<setup_name>/).
"""

import sys
import json
import time
import shutil
import pathlib
import subprocess

import numpy as np

from fmip_radiance_batch import define_frequency_grid
from pyarts.arts.convert import kaycm2freq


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

# number of parallel catalog part jobs: each ECS-adapts 1/catalog_parts of
# the selected CO2-626 bands (selections are split by index modulo).  The
# value is part of the shadow tree folder name, so changing it simply builds
# a fresh tree instead of mixing shards of different splits.
catalog_parts = 20

rebuild_catalogs = False         # force rebuild of the shadow catalog tree
                                 # (invalidate .ready + part markers)

# -----------------------------------------------------------------------------
# execution phase (see the module docstring)
# -----------------------------------------------------------------------------
phase = "lut"                    # "catalog" | "lut" | "radiance" | "all"

# how often the launcher reports progress while waiting for the markers of
# a stage before dispatching the next one (Ctrl-C is always safe: a rerun
# resumes from the markers)
wait_poll_seconds = 60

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

run_results_dir = script_dir.parent / "results" / "RADIANCE" / run_name

# SLURM job log files (*.out / *.err): Slurm writes them into the directory
# the submission runs from, so sbatch_simple is dispatched with this folder
# as cwd (keeps the scripts/ folder clean). Defaults to a logs sub folder of
# the run's results folder. Ignored in direct (non-SLURM) mode.
slurm_logs_dir = run_results_dir / "logs"

# -----------------------------------------------------------------------------
# SLURM dispatch
# -----------------------------------------------------------------------------
# None -> auto: use sbatch_simple when it is found on PATH (levante),
#          otherwise run the worker scripts directly and sequentially (local).
# True/False -> force SLURM / direct mode.
use_slurm = None

# arguments for sbatch_simple <partition> <jobname> <mem> <runtime>
# NOTE: the partition wall-time limit here is 8 h; every stage (catalog
# part, combine, LUT, radiance) runs as its own job with its OWN runtime
# below, and killed radiance jobs are resumed by rerunning the launcher.
slurm_partition = "compute"
slurm_mem = "128"            # GB per job

# per-stage SLURM wall times (HH:MM:SS):
# catalog part/combine jobs: measured part time is ~5-15 min (20-way split
# of ~1800 bands), so this is a generous multiple; raise if the first run
# reports much slower adaptation on the compute nodes
slurm_runtime_catalog = "02:00:00"
# per-chunk LUT jobs (built from ALL atmospheres of the input file)
slurm_runtime_lut = "08:00:00"
# per-chunk radiance simulation jobs (killed jobs resume via skip-if-exists)
slurm_runtime_radiance = "08:00:00"

# write the configs but do not start any jobs
only_configs = False


# =============================================================================
# %% shadow catalog tree state
# =============================================================================

def shadow_tree_ready(shadow):
    """
    True if the shadow catalog tree is COMPLETE (the combine job wrote the
    .ready marker only after the full CO2 catalog write finished, so an
    interrupted build never passes) and its symlink farm resolves on this
    machine.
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


# =============================================================================
# %% main
# =============================================================================

def main():
    if phase not in ("catalog", "lut", "radiance", "all"):
        raise ValueError("phase must be 'catalog', 'lut', 'radiance' or 'all'")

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

    # -------------------------------------------------------------------------
    # column subset (same for every job; looped inside the sub script)
    # -------------------------------------------------------------------------
    n_to_run = n_columns

    # -------------------------------------------------------------------------
    # shadow catalog tree (RUN-SPECIFIC: it lives in its own sub folder
    # results/LMIX_TEST/<run_name>/, so every run has an unambiguously
    # assigned catalog; the tree name additionally encodes the adaptation
    # constants, padded window and part count so no stale tree can be
    # reused even within one run folder)
    # -------------------------------------------------------------------------
    wvn_lo = float(wvn_grid.min()) - adapt_wvn_pad
    wvn_hi = float(wvn_grid.max()) + adapt_wvn_pad
    shadow = (lmix_results_base
              / run_name
              / f"catdata_{lmix_tag}"
              f"_o{adapt_order}_p{int(round(adapt_pressure / 1e3))}kPa"
              f"_T{int(round(adapt_tgrid[0]))}-{int(round(adapt_tgrid[-1]))}"
              f"x{len(adapt_tgrid)}"
              f"_bath{ecs_air_vmr[0]}-{ecs_air_vmr[1]}"
              f"_w{int(round(wvn_lo))}-{int(round(wvn_hi))}cm"
              f"_p{catalog_parts}")

    slurm_mode = (shutil.which("sbatch_simple") is not None
                  if use_slurm is None else bool(use_slurm))

    # -------------------------------------------------------------------------
    # run summary
    # -------------------------------------------------------------------------
    print("=" * 70)
    print("FMIP batch spectral-radiance -- orchestrating launcher "
          f"(CO2 ECS line mixing, {lmix_tag})")
    print(f"  spectrum    : {wvn_grid.min():.1f} - {wvn_grid.max():.1f} cm^-1, "
          f"N_wvn = {N_wvn}")
    print(f"  line mixing : rosenkranz_adaptation={rosenkranz_adaptation}, "
          f"ECS order={adapt_order}, P0={adapt_pressure/1e3:.0f} kPa, "
          f"T {adapt_tgrid[0]:.0f}-{adapt_tgrid[-1]:.0f} K "
          f"x {len(adapt_tgrid)} pts")
    print(f"  shadow cat  : {shadow}")
    print(f"                {'complete (.ready)' if shadow_tree_ready(shadow) else 'INCOMPLETE -- catalog jobs will (re)build it'}"
          + ("  [rebuild_catalogs=True -> forced rebuild]" if rebuild_catalogs else ""))
    chain = {"catalog": ["catalog"], "lut": ["lut"],
             "radiance": ["radiance"],
             "all": ["catalog", "lut", "radiance"]}[phase]
    print(f"  phase       : {phase} (chain: {' -> '.join(chain)}"
          + (", waiting between stages -- run inside tmux/screen"
             if phase == "all" and not only_configs else "") + ")")
    print(f"  catalog     : {catalog_parts} part job(s) + 1 combine job")
    print(f"  freq chunks : {int(np.ceil(len(f_grid) / freq_per_chunk))} "
          f"chunk(s) of <= {freq_per_chunk} frequencies ({len(f_grid)} total)")
    print(f"  columns     : {start_column} .. {start_column + n_to_run - 1} "
          f"({n_to_run} columns, column chunks of <= {chunk_size} inside jobs)")
    print(f"  angular     : N_za = {N_za}, N_aa = N_aa = {N_aa}")
    print(f"  setup base  : {setup_name}")
    print(f"  run folder  : results/RADIANCE/{run_name}/")
    print(f"  configs     : {config_path / run_name}")
    print(f"  slurm logs  : {slurm_logs_dir}")
    print(f"  dispatch    : "
          f"{'sbatch_simple (' + slurm_partition + ', catalog ' + slurm_runtime_catalog + ' / lut ' + slurm_runtime_lut + ' / sim ' + slurm_runtime_radiance + ')' if slurm_mode else 'direct sequential run'}")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # write ALL configs first (catalog + per-chunk lut/sim), then dispatch
    # -------------------------------------------------------------------------
    config_dir = config_path / run_name
    config_dir.mkdir(parents=True, exist_ok=True)
    catalog_config_dir = config_dir / "catalog"
    catalog_config_dir.mkdir(parents=True, exist_ok=True)

    if slurm_mode:
        # submission directory for sbatch_simple -> Slurm log files land here
        slurm_logs_dir.mkdir(parents=True, exist_ok=True)

    catalog_common = {
        "catalog_dir": str(shadow),
        "catalog_parts": int(catalog_parts),
        "wvn_lo_cm": float(wvn_lo),
        "wvn_hi_cm": float(wvn_hi),
        "force": bool(rebuild_catalogs),
        # provenance (echoed into the .ready marker / catalog comments)
        "lmix_tag": lmix_tag,
        "rosenkranz_adaptation": int(rosenkranz_adaptation),
        "adapt_order": int(adapt_order),
        "adapt_pressure_Pa": float(adapt_pressure),
        "adapt_t_grid_K": [float(t) for t in adapt_tgrid],
        "ecs_air_vmr": [float(v) for v in ecs_air_vmr],
    }

    catalog_configs = []          # (config file, jobname) in dispatch order
    for k in range(catalog_parts):
        cfg = dict(catalog_common, stage="part", part_index=k)
        cfg_file = catalog_config_dir / f"config_catalog_part{k:03d}.json"
        with open(cfg_file, "w") as fout:
            json.dump(cfg, fout)
        catalog_configs.append((cfg_file, f"rad_lmix_cat{k:03d}_{setup_name}"))
    combine_cfg_file = catalog_config_dir / "config_catalog_combine.json"
    with open(combine_cfg_file, "w") as fout:
        json.dump(dict(catalog_common, stage="combine"), fout)

    # per-chunk configs (lut + radiance phases)
    chunks = []                   # (i, identifier, lut_cfg_file, sim_cfg_file)
    for i in range(int(np.ceil(len(f_grid) / freq_per_chunk))):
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
            # by the run's output_setup_name
            # (fmip_radiance_slurm_sub_lmix.py re-derives this name and
            # rejects configs that do not match)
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

        lut_cfg_file = config_dir / f"config_lut_{identifier}.json"
        sim_cfg_file = config_dir / f"config_sim_{identifier}.json"
        with open(lut_cfg_file, "w") as fout:
            json.dump(dict(base_config, phase="lut"), fout)
        with open(sim_cfg_file, "w") as fout:
            json.dump(dict(base_config, phase="radiance"), fout)

        chunks.append((i, identifier, lut_cfg_file, sim_cfg_file))

    print(f"  wrote {len(catalog_configs) + 1} catalog config(s) into "
          f"{catalog_config_dir}")
    print(f"  wrote {2 * len(chunks)} chunk config(s) into {config_dir}\n")

    # -------------------------------------------------------------------------
    # dispatch + marker-wait helpers
    # -------------------------------------------------------------------------
    joblist = []

    def launch(script_name, cfg_filename, jobname, slurm_runtime):
        if only_configs:
            return
        python_str = [sys.executable, str(script_dir / script_name),
                      str(cfg_filename)]
        if slurm_mode:
            command_str = (["sbatch_simple", slurm_partition, jobname,
                            slurm_mem, slurm_runtime] + python_str)
        else:
            command_str = python_str

        print(f"sending to queue ({jobname}):" if slurm_mode
              else f"starting job ({jobname}):")
        for cmd_str_i in command_str:
            print(f"  {cmd_str_i}")
        joblist.append({"job": jobname, "config": str(cfg_filename)})

        if slurm_mode:
            # submit from the log folder: Slurm writes the job *.out /
            # *.err files into the submission directory, and the job's
            # own cwd is pinned to scripts/ by the sub script (LUT
            # cache), so the log location has no side effects
            subprocess.run(command_str, cwd=slurm_logs_dir)
        else:
            # run sequentially and fail loudly on a broken job
            subprocess.run(command_str, check=True)

    def wait_for(label, marker_pairs):
        """
        Poll until all done markers exist; abort if a failure report exists
        for an incomplete step.  marker_pairs: list of
        (done_marker_path, failed_marker_path_or_None).
        """
        while True:
            for done, failed in marker_pairs:
                if (not done.exists() and failed is not None
                        and failed.exists()):
                    raise RuntimeError(
                        f"{label}: a job failed -- read the failure report "
                        f"{failed}, fix it and rerun this launcher (it "
                        "resumes from the markers)")
            n_done = sum(1 for done, _ in marker_pairs if done.exists())
            if n_done == len(marker_pairs):
                print(f"  {label}: all {n_done} complete")
                return
            print(f"  waiting for {label}: {n_done}/{len(marker_pairs)} done "
                  f"(next report in {wait_poll_seconds} s; Ctrl-C safe, a "
                  "rerun resumes)")
            time.sleep(wait_poll_seconds)

    # -------------------------------------------------------------------------
    # stage 1: shadow catalog (part jobs -> combine job)
    # -------------------------------------------------------------------------
    parts_dir = shadow / "parts"
    if phase in ("catalog", "all"):
        if shadow_tree_ready(shadow) and not rebuild_catalogs:
            print("  catalog stage: shadow tree complete (.ready) -- skipping\n")
        elif only_configs:
            print("  catalog stage: configs written, dispatch skipped "
                  "(only_configs)\n")
        else:
            for cfg_file, jobname in catalog_configs:
                launch("fmip_radiance_lmix_catalog.py", cfg_file, jobname,
                       slurm_runtime_catalog)
            wait_for(
                f"catalog part jobs ({parts_dir})",
                [(parts_dir / f"part{k:03d}.done",
                  parts_dir / f"part{k:03d}.failed")
                 for k in range(catalog_parts)],
            )
            launch("fmip_radiance_lmix_catalog.py", combine_cfg_file,
                   f"rad_lmix_comb_{setup_name}", slurm_runtime_catalog)
            wait_for(f"catalog combine ({shadow})",
                     [(shadow / ".ready", shadow / "combine.failed")])
            print()

    # -------------------------------------------------------------------------
    # stage 2: per-chunk LUT jobs
    # -------------------------------------------------------------------------
    if phase in ("lut", "all"):
        for (i, identifier, lut_cfg_file, sim_cfg_file) in chunks:
            launch("fmip_radiance_slurm_sub_lmix.py", lut_cfg_file,
                   f"rad_lmix_lut_{i:05d}_{setup_name}", slurm_runtime_lut)

        if phase == "all" and not only_configs:
            lut_ready_dir = run_results_dir / "lut_ready"
            wait_for(
                f"LUT jobs ({lut_ready_dir})",
                [(lut_ready_dir / f"{ident}.done",
                  lut_ready_dir / f"{ident}.failed")
                 for (_, ident, _, _) in chunks],
            )
            print()

    # -------------------------------------------------------------------------
    # stage 3: per-chunk radiance jobs
    # -------------------------------------------------------------------------
    if phase in ("radiance", "all"):
        for (i, identifier, lut_cfg_file, sim_cfg_file) in chunks:
            launch("fmip_radiance_slurm_sub_lmix.py", sim_cfg_file,
                   f"rad_lmix_sim_{i:05d}_{setup_name}",
                   slurm_runtime_radiance)

    print("Jobs send to queue:" if slurm_mode else "Jobs run:")
    for job in joblist:
        print(f"  job: {job['job']}; {job['config']}")
    print("=======================================================================")
    print(f"{len(joblist)} jobs "
          f"{'send to the queue' if slurm_mode else 'run'}")
    print("  ")

    return joblist


if __name__ == "__main__":
    main()
