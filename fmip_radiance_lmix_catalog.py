#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FMIP CO2 line-mixing shadow catalog -- worker for ONE catalog part or for
the combine step.  Dispatched by fmip_radiance_slurm_main_lmix.py:

    python fmip_radiance_lmix_catalog.py <config.json>

The config (written by the launcher) selects the stage ("part" or
"combine"), the shadow tree directory, part_index / catalog_parts, the
padded run window (wvn_lo_cm / wvn_hi_cm), the ECS adaptation constants,
and force (rebuild despite existing done markers).

Mechanism (identical adaptation physics to the single-process build
validated in co2_lmix_rosenkranz_test.py, but sharded by CO2-626 band so
the ECS adaptation parallelizes over SLURM jobs):

* stage "part": read the CO2 catalog from the default arts-cat-data,
  recompute the window-overlapping CO2-626 band selection (the catalog
  read order is deterministic, so every job selects the same list), and
  adapt ONLY the bands with selection_index % catalog_parts == part_index
  (flag ByRovibLinearDipoleLineMixing,
  abs_lines_per_speciesAdaptOnTheFlyLineMixing).  Bands are adapted
  independently of each other (per-band ECS relaxation matrix), so the
  sharding does not change the result -- the launcher smoke verifies
  split-vs-single-build bit-equivalence of the final radiance.  Any band
  whose adaptation falls back to no line mixing ("Bad eigenvalue
  adaptation") fails this job.  Output: the adapted shard written to
  <catalog>/parts/partNNN/lines/CO2-626.xml plus atomic done marker
  parts/partNNN.done (empty shards only write the marker).

* stage "combine": require all catalog_parts done markers, read the full
  CO2 catalog, and assemble <catalog>/lines/: CO2-626 bands in the
  ORIGINAL catalog order with every window-selected band replaced
  in-place by its adapted version from the shard files (shards preserve
  the selection order, so bands map back by index, no matching needed),
  unselected bands and all other CO2 isotopologues unchanged.  Gates: per-
  shard band counts match, final CO2-626 count preserved.  Then the
  symlink farm (everything except CO2 line files) is linked from the
  original arts-cat-data tree, and the .ready marker -- the completeness
  gate used by the launcher and by fmip_radiance_slurm_sub_lmix.py -- is
  written LAST, atomically (tmp + os.replace).

Every stage exits immediately when its done marker exists and force=False,
so relaunching the launcher is a resume.  Any exception writes a
sibling .failed marker (the launcher aborts waiting on it) and re-raises.
"""

import os
import sys
import json
import time
import pathlib
import traceback

import numpy as np

from pyarts import arts, cat
from pyarts.workspace import Workspace


# =============================================================================
# %% helpers
# =============================================================================

def atomic_write_text(text, out_file):
    """Write a text file atomically (tmp + os.replace)."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_name(out_file.name + f".tmp{os.getpid()}")
    with open(tmp, "w") as fout:
        fout.write(text)
    os.replace(str(tmp), str(out_file))


def read_co2_catalog(ws, basename="lines/"):
    """Read the full CO2 catalog (all isotopologues) -- from the ARTS
    datapath by default, or from an absolute directory if basename is an
    absolute path (used by combine to read the shard files).
    Returns the python-side list of AbsorptionLines in catalog order."""
    ws.abs_species = [[arts.SpeciesTag("CO2")]]
    ws.abs_lines_per_speciesReadSpeciesSplitCatalog(basename=basename)
    return ws.abs_lines_per_species.value


def select_window_bands(co2_bands, wvn_lo, wvn_hi):
    """
    Deterministic selection of CO2-626 bands with lines overlapping
    [wvn_lo, wvn_hi] (cm^-1): positions into co2_bands, catalog read order.
    Same predicate and order as co2_lmix_rosenkranz_test.py.
    """
    f_lo = arts.convert.kaycm2freq(wvn_lo)
    f_hi = arts.convert.kaycm2freq(wvn_hi)
    selected = []
    for i, band in enumerate(co2_bands):
        if str(band.quantumidentity).split()[0] != "CO2-626":
            continue
        f0 = np.array([ln.F0 for ln in band.lines])
        if f0.max() >= f_lo and f0.min() <= f_hi:
            selected.append(i)
    return selected


def shard_of(selected, part_index, catalog_parts):
    """Selection positions handled by this part (deterministic modulo split)."""
    return [pos for n, pos in enumerate(selected) if n % catalog_parts == part_index]


# =============================================================================
# %% stage "part"
# =============================================================================

def run_part(config):
    t0 = time.time()

    catalog_dir = pathlib.Path(config["catalog_dir"])
    k = int(config["part_index"])
    P = int(config["catalog_parts"])
    parts_dir = catalog_dir / "parts"
    done = parts_dir / f"part{k:03d}.done"

    # fresh attempt: clear the failure marker of a previous attempt (the
    # launcher treats a .failed next to a missing .done as a hard failure)
    (parts_dir / f"part{k:03d}.failed").unlink(missing_ok=True)

    if done.exists() and not config.get("force"):
        print(f"  part {k}: done marker {done} exists (force=False) -> nothing to do")
        return

    cat.download.retrieve(verbose=False)

    ws = Workspace(verbosity=0)
    aps = read_co2_catalog(ws)
    bands = aps[0]
    wvn_lo = float(config["wvn_lo_cm"])
    wvn_hi = float(config["wvn_hi_cm"])
    selected = select_window_bands(bands, wvn_lo, wvn_hi)
    shard = shard_of(selected, k, P)
    print(f"  part {k}: catalog has {len(bands)} CO2 bands, "
          f"{len(selected)} overlap [{wvn_lo:.0f}, {wvn_hi:.0f}] cm^-1, "
          f"this shard takes {len(shard)} of them")

    if shard:
        for i in shard:
            bands[i].population = "ByRovibLinearDipoleLineMixing"

        ws_ad = Workspace(verbosity=3)
        ws_ad.abs_species = [[arts.SpeciesTag("CO2")]]
        ws_ad.abs_lines_per_species = aps
        ws_ad.Wigner6Init()
        ws_ad.ecs_dataInit()
        ws_ad.ecs_dataAddRodrigues1997()
        vmr = config["ecs_air_vmr"]
        ws_ad.ecs_dataAddMeanAir(vmrs=list(vmr),
                                 specs=[arts.SpeciesTag("N2"),
                                        arts.SpeciesTag("O2")])
        order = int(config["adapt_order"])
        t_ad = time.time()
        ws_ad.abs_lines_per_speciesAdaptOnTheFlyLineMixing(
            t_grid=np.asarray(config["adapt_t_grid_K"], dtype=np.float64),
            pressure=float(config["adapt_pressure_Pa"]),
            order=order, robust=1,
            rosenkranz_adaptation=int(config["rosenkranz_adaptation"]))
        print(f"  part {k}: ECS adaptation (order={order}, "
              f"P0={float(config['adapt_pressure_Pa'])/1e3:.0f} kPa, "
              f"rosenkranz_adaptation={config['rosenkranz_adaptation']}) "
              f"done in {time.time() - t_ad:.0f} s")

        # every selected band of THIS shard must carry Y (and DV) parameters
        adapted = ws_ad.abs_lines_per_species.value
        n_ok = n_bad = 0
        for i in shard:
            band = adapted[0][i]
            lss = band.lines[0].lineshape       # per-broadener shape models
            ok = (str(lss[0].Y.type) != "None"
                  and (order < 2 or str(lss[0].DV.type) != "None"))
            if ok:
                n_ok += 1
            else:
                n_bad += 1
                print(f"    WARNING: band {band.quantumidentity} fell back to "
                      f"no line mixing (Bad eigenvalue adaptation)")
        print(f"  part {k}: bands adapted {n_ok}, fallback (no Y/DV) {n_bad}")
        if n_bad > 0:
            raise RuntimeError(
                f"{n_bad}/{len(shard)} CO2-626 bands of this shard fell back "
                "to the no-line-mixing state -- refusing a partially mixed "
                "catalog for a benchmark run")

        # write ONLY this shard's adapted bands
        shard_bands = [adapted[0][i] for i in shard]
        ws_out = Workspace(verbosity=0)
        ws_out.abs_species = [[arts.SpeciesTag("CO2")]]
        ws_out.abs_lines_per_species = [shard_bands]
        out_lines = parts_dir / f"part{k:03d}" / "lines"
        out_lines.mkdir(parents=True, exist_ok=True)
        ws_out.abs_lines_per_speciesWriteSpeciesSplitCatalog(
            output_file_format="ascii", basename=str(out_lines) + "/")
        print(f"  part {k}: wrote {len(shard_bands)} adapted bands into "
              f"{out_lines}")

    atomic_write_text(
        f"catalog part {k} of {P} built by fmip_radiance_lmix_catalog.py\n"
        f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"selected bands in window: {len(selected)}\n"
        f"this shard: {len(shard)} adapted\n",
        done)
    print(f"  part {k}: done in {time.time() - t0:.0f} s, marker {done}")


# =============================================================================
# %% stage "combine"
# =============================================================================

def run_combine(config):
    t0 = time.time()

    catalog_dir = pathlib.Path(config["catalog_dir"])
    P = int(config["catalog_parts"])
    parts_dir = catalog_dir / "parts"
    ready = catalog_dir / ".ready"

    # fresh attempt: clear the failure marker of a previous attempt (the
    # launcher treats a .failed next to a missing .ready as a hard failure)
    (catalog_dir / "combine.failed").unlink(missing_ok=True)

    if ready.exists() and not config.get("force"):
        print(f"  combine: .ready marker {ready} exists (force=False) -> nothing to do")
        return

    missing = [k for k in range(P)
               if not (parts_dir / f"part{k:03d}.done").exists()]
    if missing:
        raise RuntimeError(
            f"combine requires all {P} part done markers -- missing: "
            + ", ".join(f"part{k:03d}" for k in missing))

    cat.download.retrieve(verbose=False)
    print("ARTS datapath:", [str(p) for p in arts.globals.parameters.datapath])
    src = next(pathlib.Path(str(p))
               for p in arts.globals.parameters.datapath
               if "arts-cat-data" in str(p))

    # --- recompute the original catalog + selection (same order as the parts)
    ws = Workspace(verbosity=0)
    bands = list(read_co2_catalog(ws)[0])
    wvn_lo = float(config["wvn_lo_cm"])
    wvn_hi = float(config["wvn_hi_cm"])
    selected = select_window_bands(bands, wvn_lo, wvn_hi)
    sel_set = set(selected)
    print(f"  combine: catalog has {len(bands)} CO2 bands, "
          f"{len(selected)} window-selected (to be replaced by shards)")

    # --- splice the adapted shards back in-place (shards preserve the
    #     selection order, so shard j of part k corresponds to
    #     shard_of(...)[j] -- no matching needed)
    n_replaced = 0
    for k in range(P):
        shard_positions = shard_of(selected, k, P)
        if not shard_positions:
            continue
        part_lines = parts_dir / f"part{k:03d}" / "lines"
        part_file = part_lines / "CO2-626.xml"
        if not part_file.is_file():
            raise RuntimeError(
                f"combine: expected shard file {part_file} does not exist "
                "(delete the parts/ folder and rerun to force a full rebuild)")
        ws_p = Workspace(verbosity=0)
        part_bands = list(read_co2_catalog(ws_p, str(part_lines) + "/")[0])
        if len(part_bands) != len(shard_positions):
            raise RuntimeError(
                f"combine: shard {k} has {len(part_bands)} bands but "
                f"{len(shard_positions)} were selected for it")
        for j, i in enumerate(shard_positions):
            bands[i] = part_bands[j]
            n_replaced += 1
    if n_replaced != len(selected):
        raise RuntimeError(
            f"combine: replaced {n_replaced} bands but {len(selected)} "
            "were selected")
    n_626 = sum(1 for b in bands
                if str(b.quantumidentity).split()[0] == "CO2-626")
    print(f"  combine: spliced {n_replaced} adapted bands back in-place, "
          f"CO2-626 count preserved: {n_626}")

    # --- symlink farm: everything except the CO2 line files ------------------
    lines_dir = catalog_dir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        if entry.name == "lines":
            continue
        link = catalog_dir / entry.name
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

    # --- write the final CO2 species-split catalog into the shadow tree ------
    ws_out = Workspace(verbosity=0)
    ws_out.abs_species = [[arts.SpeciesTag("CO2")]]
    ws_out.abs_lines_per_species = [bands]
    ws_out.abs_lines_per_speciesWriteSpeciesSplitCatalog(
        output_file_format="ascii", basename=str(lines_dir) + "/")
    written = sorted(p.name for p in lines_dir.glob("CO2-*.xml"))
    print(f"  combine: wrote {written} into {lines_dir}")
    if not (lines_dir / "CO2-626.xml").is_file():
        raise RuntimeError(
            f"combine: final CO2-626.xml missing in {lines_dir}")

    # --- completeness marker, written LAST and atomically ---------------------
    atomic_write_text(
        "shadow catalog built by fmip_radiance_lmix_catalog.py (sharded)\n"
        f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"catalog_parts: {P}\n"
        f"bands selected {len(selected)}, adapted and spliced {n_replaced}\n"
        f"rosenkranz_adaptation={config['rosenkranz_adaptation']} "
        f"order={config['adapt_order']} "
        f"P0={config['adapt_pressure_Pa']} Pa "
        f"T grid {len(config['adapt_t_grid_K'])} pts\n"
        f"window [{wvn_lo:.2f}, {wvn_hi:.2f}] cm^-1\n",
        ready)
    print(f"  combine: done in {time.time() - t0:.0f} s, wrote {ready}")


# =============================================================================
# %% entry point
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: python fmip_radiance_lmix_catalog.py <config.json>"
        )

    with open(sys.argv[1]) as fin:
        config = json.load(fin)

    stage = config.get("stage")
    print("======================================================================")
    print(f"\n...CO2 line-mixing shadow catalog, stage = {stage}")
    print(sys.argv[1])

    try:
        if stage == "part":
            run_part(config)
        elif stage == "combine":
            run_combine(config)
        else:
            raise ValueError(
                f"config stage {stage!r} is not 'part' or 'combine' -- this "
                "worker only accepts configs written by the current "
                "fmip_radiance_slurm_main_lmix.py")
    except Exception:
        # failure report for the launcher (it aborts waiting on this)
        try:
            catalog_dir = pathlib.Path(config["catalog_dir"])
            if stage == "part":
                failed = (catalog_dir / "parts"
                          / f"part{int(config['part_index']):03d}.failed")
            else:
                failed = catalog_dir / "combine.failed"
            atomic_write_text(
                f"{stage} FAILED at "
                f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"config: {sys.argv[1]}\n\n{traceback.format_exc()}",
                failed)
        except Exception:
            print("could not write the .failed marker")
        raise

    print("\n...done")
    print("______________________________________________________________________\n")
