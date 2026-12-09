#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Direct comparison of two TOA-radiance runs over their common spectral region
and their common atmospheres.

The script compares two runs stored under results/RADIANCE/<run_name>/ on

    1. the monochromatic simulation grid over the common spectral window
       (both runs share the same 0.02 cm^-1 ladder, so the grids match
       point by point and no interpolation is needed), and
    2. the IASI-convolved (scipy) products on the common subset of IASI
       channels,

restricted to the atmospheres (idx) present in both runs.  Differences are
formed as Δ = run A - run B and reported as

    * per-frequency / per-channel mean and standard deviation of Δ across the
      common profiles (radiance and brightness temperature),
    * per-profile agreement metrics (BT RMSD for the ranking, radiance RMSD,
      bias and MAE exported alongside),
    * example spectra of the worst, most average-like and best profile (the
      average-like profile is the one whose BT RMSD is closest to the mean
      over all common profiles).

The merged products of both runs are split by atmosphere blocks
(Reference_*_merged_<run_name>_chunkNNN.nc), so the loader selects the files
whose idx blocks overlap the common profile set and slices the monochromatic
files to the common frequency window while reading.

Environment (mamba/conda):    pyarts

Input data:
    results/RADIANCE/<run_a>/Reference_radiance_TOA_merged_*.nc
    results/RADIANCE/<run_a>/Reference_convolved_*<convolution_tag>*.nc
    results/RADIANCE/<run_b>/Reference_radiance_TOA_merged_*.nc
    results/RADIANCE/<run_b>/Reference_convolved_*<convolution_tag>*.nc
    data/satdata.nc, data/sfcdata.nc       (example-profile metadata only)

Output:
    results/COMPARISON/run_comparison_<comparison_tag>.nc
        per-frequency / per-channel difference statistics (mean / std of Δ in
        radiance and BT, plus the mean spectrum of each run), per-profile
        metrics, the example-profile spectra and provenance metadata.
    plot/comparison/fig_run_cmp_spectral_stats_<comparison_tag>.png / .pdf
        mean and std of Δ vs frequency, monochromatic and channel level,
        radiance and BT.
    plot/comparison/fig_run_cmp_examples_<comparison_tag>.png / .pdf
        worst / average-like / best profile: radiance and BT spectra of both
        runs, and the ΔT_B spectrum against the all-profile mean ± σ band.
    plot/comparison/fig_run_cmp_profile_hist_<comparison_tag>.png / .pdf
        distribution of the per-profile BT RMSD at both levels with the three
        selected profiles marked.

Example
-------
Set the run constants below, then

    $ python compare_runs_direct.py

Notes
-----
* Statistics use the population standard deviation (ddof = 0), matching
  compare_convolved_with_obs.py.  Non-finite entries are excluded pair by pair.
* The monochromatic BT is obtained from the analytic inverse of the
  frequency-domain Planck function; the channel-level BT is read from the
  convolved products (brightness_temperature variable).
* The profile ranking is brightness-temperature based (BT RMSD over the
  common monochromatic window) and therefore not brightness-weighted; the
  radiance metrics are exported for reference.
"""

import pathlib
from datetime import datetime, timezone

import numpy as np
import xarray as xr
import scipy.constants as scc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

import compare_convolved_with_obs as ccw


# =============================================================================
# %% paths / constants  (edit here)
# =============================================================================

script_dir = pathlib.Path(__file__).parent.resolve()
data_dir = script_dir.parent / "data"
results_root = script_dir.parent / "results" / "RADIANCE"
stats_folder = script_dir.parent / "results" / "COMPARISON"
plot_folder = script_dir.parent / "plot" / "comparison"

# runs to compare (sub folders of results/RADIANCE/); difference Δ = A - B
run_a = "fmip_radiance_batch_slurm_iasi_bias_check_Nf7501_Nza20"
run_b = "fmip_radiance_batch_slurm_newrun_Nf108951_Nza20"
label_a = "run A (bias check)"
label_b = "run B (newrun)"

# file-name tag for all outputs
comparison_tag = "biascheck_vs_newrun"

# convolved-product variant to use ("scipy" -> Reference_convolved_*scipy*.nc)
convolution_tag = "scipy"

# monochromatic common spectral window [cm^-1] (run A's full range)
mono_window_cm = (2350.0, 2500.0)

# tolerances for the grid / channel identity checks [cm^-1]
grid_match_tol_cm = 1.0e-6

# profile ranking metric computed on the monochromatic window:
# "bt_rmsd" (default) or "radiance_rmsd"
profile_metric = "bt_rmsd"

# export / plotting switches
export_stats = True
make_plots = True

# physical conversion: 1 cm^-1 = c / 1e7 GHz
CM_TO_GHZ = scc.c / 1.0e7

# unit strings
unit_rad_tex = "W m$^{-2}$ Hz$^{-1}$ sr$^{-1}$"
unit_rad_plain = "W m^-2 Hz^-1 sr^-1"
unit_bt_tex = "K"
unit_bt_plain = "K"

# curve styles of the two runs and their difference
color_a = ccw.palette["sim"]
color_b = ccw.palette["obs"]
color_d = ccw.palette["diff"]
mono_line_width = 0.5
chan_line_width = 1.0


# =============================================================================
# %% loaders
# =============================================================================

def discover_merged_raw(run):
    """Merged monochromatic TOA-radiance files of one run."""
    files = sorted(
        (results_root / run).glob(f"Reference_radiance_TOA_merged_{run}_chunk*.nc")
    )
    if not files:
        raise FileNotFoundError(
            f"No merged radiance files for run {run!r} in {results_root / run}"
        )
    return files


def file_idx(path):
    """idx coordinate of a merged file (read on its own, cheap)."""
    with xr.open_dataset(path) as ds:
        return ds["idx"].values


def load_mono_arrays(files, common_idx, window_cm):
    """
    Windowed monochromatic TOA radiance [W m^-2 Hz^-1 sr^-1] of common_idx.

    Returns (wvn, freq, idx, radiance) with idx ascending, radiance
    (N_wvn, N_profiles); only the common frequency window is read.
    """
    wvn_ref = freq_ref = None
    rad_parts = []
    idx_parts = []
    for path in files:
        idx = file_idx(path)
        keep = np.isin(idx, common_idx)
        if not keep.any():
            continue
        with xr.open_dataset(path) as ds:
            wvn = ds["wavenumber"].values
            i0 = int(np.searchsorted(wvn, window_cm[0]))
            i1 = int(np.searchsorted(wvn, window_cm[1], side="right"))
            if wvn_ref is None:
                wvn_ref = wvn[i0:i1].copy()
                freq_ref = ds["frequency"].values[i0:i1].copy()
            elif not np.allclose(wvn[i0:i1], wvn_ref, atol=grid_match_tol_cm):
                raise ValueError(f"{path.name}: monochromatic grid differs")
            rad = ds["spectral_radiance_TOA"].isel(frequency=slice(i0, i1)).values
        rad_parts.append(rad[:, keep])
        idx_parts.append(idx[keep])
        print(f"    {path.name}: idx {idx.min()}-{idx.max()}, "
              f"kept {int(keep.sum())}/{idx.size} columns, "
              f"window {wvn[i0]:.1f}-{wvn[i1 - 1]:.1f} cm^-1")
    if not rad_parts:
        raise ValueError("no profile overlap between the runs")

    idx_all = np.concatenate(idx_parts)
    radiance = np.concatenate(rad_parts, axis=1)
    order = np.argsort(idx_all)
    return wvn_ref, freq_ref, idx_all[order], radiance[:, order]


def load_channel_arrays(run, common_idx):
    """
    Convolved channel radiance and BT of common_idx, on the run's channel grid.

    Returns (wvn, freq, idx, radiance, bt) with idx ascending.
    """
    files = ccw.discover_convolved_chunks(results_root / run, run)
    if convolution_tag:
        files = [f for f in files if convolution_tag in f.name]
    if not files:
        raise FileNotFoundError(
            f"No convolved files for run {run!r} (tag {convolution_tag!r})"
        )
    wvn_ref = freq_ref = None
    rad_parts, bt_parts, idx_parts = [], [], []
    for path in files:
        idx = file_idx(path)
        keep = np.isin(idx, common_idx)
        if not keep.any():
            continue
        with xr.open_dataset(path) as ds:
            wvn, freq, idx_ds, rad, bt = ccw.extract_chunk_arrays(ds)
        if wvn_ref is None:
            wvn_ref, freq_ref = wvn.copy(), freq.copy()
        elif not (np.array_equal(wvn, wvn_ref)
                  and np.array_equal(freq, freq_ref)):
            raise ValueError(f"{path.name}: inconsistent channel grid")
        if rad is None:
            raise ValueError(f"{path.name} has no spectral radiance")
        rad_parts.append(rad[:, keep])
        bt_parts.append(bt[:, keep])
        idx_parts.append(idx_ds[keep])
        print(f"    {path.name}: idx {idx.min()}-{idx.max()}, "
              f"kept {int(keep.sum())}/{idx.size} columns")
    if not rad_parts:
        raise ValueError(f"no common profiles in the convolved files of {run}")

    idx_all = np.concatenate(idx_parts)
    order = np.argsort(idx_all)
    return (wvn_ref, freq_ref, idx_all[order],
            np.concatenate(rad_parts, axis=1)[:, order],
            np.concatenate(bt_parts, axis=1)[:, order])


# =============================================================================
# %% physics / statistics helpers
# =============================================================================

def inverse_planck_frequency(nu, radiance):
    """
    Analytic inverse of ccw.planck_frequency: T_B [K] from spectral radiance.

    Radiance is expected as (N_f, N_profiles), frequency as (N_f,);
    non-positive or non-finite radiance maps to NaN.
    """
    h, c, k_B = scc.h, scc.c, scc.k
    nu_c = np.asarray(nu).reshape(-1, *([1] * (radiance.ndim - 1)))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = (2.0 * h * nu_c**3 / c**2) / radiance
        bt = (h * nu_c / k_B) / np.log1p(x)
    return np.where((radiance > 0.0) & np.isfinite(bt), bt, np.nan)


def spectral_diff_stats(d):
    """Per-frequency mean, std (ddof=0) and valid count of the difference."""
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(d, axis=1)
        std = np.nanstd(d, axis=1)
    n = np.isfinite(d).sum(axis=1)
    return mean, std, n


def profile_diff_metrics(d):
    """Per-profile bias, RMSD and MAE of the difference (NaN-aware)."""
    with np.errstate(invalid="ignore"):
        bias = np.nanmean(d, axis=0)
        mae = np.nanmean(np.abs(d), axis=0)
        rmsd = np.sqrt(np.nanmean(d**2, axis=0))
    return bias, rmsd, mae


def select_profiles(values):
    """Indices of the best, most average-like and worst profile."""
    best = int(np.nanargmin(values))
    worst = int(np.nanargmax(values))
    average_like = int(np.nanargmin(np.abs(values - np.nanmean(values))))
    return {"best": best, "average_like": average_like, "worst": worst}


def load_profile_metadata(targets):
    """satdata / sfcdata metadata keyed by profile idx."""
    targets = np.sort(np.asarray(targets))
    out = {}
    sat = xr.open_dataset(data_dir / "satdata.nc")
    sat_pos = np.searchsorted(sat["idx"].values, targets)
    for t, p in zip(targets, sat_pos):
        out[int(t)] = {name: sat[name].values[p]
                       for name in ("lat", "lon", "time", "los")}
    sat.close()
    sfc = xr.open_dataset(data_dir / "sfcdata.nc")
    sfc_pos = np.searchsorted(sfc["idx"].values, targets)
    for t, p in zip(targets, sfc_pos):
        out[int(t)]["sfc_t"] = sfc["temperature"].values[p]
    sfc.close()
    return out


# =============================================================================
# %% plotting helpers
# =============================================================================

def style_offset_text(ax):
    """Move the SI prefix to the right so it clears the top GHz axis."""
    ax.yaxis.set_offset_position("right")
    ax.yaxis.get_offset_text().set_bbox(
        dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.6))


def add_frequency_axis(ax, label=True):
    """Secondary top axis in GHz for a wavenumber [cm^-1] bottom axis."""
    secax = ax.secondary_xaxis(
        "top",
        functions=(lambda w: w * CM_TO_GHZ, lambda g: g / CM_TO_GHZ),
    )
    secax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    secax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}"))
    secax.tick_params(direction="in", which="both", labelsize=8.0)
    if label:
        secax.set_xlabel("Frequency / GHz", fontsize=9.0)
    return secax


def plot_spectral_stats(levels, out_base):
    """
    2x2 panels: mean (top) and std (bottom) of Δ vs frequency, radiance
    (left) and BT (right); each panel carries the monochromatic line and
    the convolved-channel step curve.
    """
    fig, spec = ccw.default_figure_gridspec(
        rows=2, columns=2, width_in_cm=24.0, height_in_cm=13.0,
        hspace=0.52, wspace=0.26,
    )
    quantities = (("rad", unit_rad_tex, "Δ spectral radiance"),
                  ("bt", unit_bt_tex, "Δ T$_B$"))
    wvn_m = levels["mono"]["wvn"]
    wvn_c = levels["chan"]["wvn"]

    for col, (key, unit_tex, q_title) in enumerate(quantities):
        for row, stat in enumerate(("mean", "std")):
            ax, font = ccw.default_plot_format(fig.add_subplot(spec[row, col]))
            y_m = levels["mono"][key][stat]
            y_c = levels["chan"][key][stat]

            if stat == "mean":
                ax.axhline(0.0, color="0.5", linewidth=0.6, zorder=2)
                ax.fill_between(wvn_m, 0.0, y_m,
                                where=np.isfinite(y_m) & (y_m >= 0),
                                color=color_a, alpha=0.18, interpolate=True)
                ax.fill_between(wvn_m, 0.0, y_m,
                                where=np.isfinite(y_m) & (y_m < 0),
                                color=color_b, alpha=0.18, interpolate=True)
            else:
                avg = np.nanmean(y_m)
                ax.axhline(avg, color=ccw.palette["feature"], linewidth=0.6,
                           linestyle="--", zorder=3)
                avg_txt = f"{avg:.2e}" if key == "rad" else f"{avg:.2f} K"
                ax.annotate(f"mono mean {avg_txt}",
                            xy=(0.985, avg),
                            xycoords=("axes fraction", "data"),
                            xytext=(0, 4), textcoords="offset points",
                            ha="right", fontsize=7,
                            color=ccw.palette["feature"])

            ax.plot(wvn_m, y_m, color=color_d, linewidth=mono_line_width,
                    zorder=4, label="monochromatic")
            ax.step(wvn_c, y_c, where="mid", color=color_a,
                    linewidth=chan_line_width, zorder=5,
                    label="IASI channels (scipy)")

            ax.set_ylabel(f"{stat} of Δ / {unit_tex}", fontproperties=font)
            if row == 0:
                ax.set_title(f"{q_title} (A − B)", fontproperties=font)
                add_frequency_axis(ax, label=True)
                ax.legend(loc="lower left", handlelength=1.8)
            if row == 1:
                ax.set_xlabel("Wavenumber / cm$^{-1}$", fontproperties=font)
            ax.set_xlim(wvn_m.min(), wvn_m.max())
            style_offset_text(ax)

    fig.savefig(f"{out_base}.png", dpi=300)
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)


def example_annotation(ex):
    """Profile metadata + agreement metrics for the example panels."""
    meta = ex["meta"]
    stamp = np.datetime_as_string(meta["time"], unit="m").replace("T", " ")
    return "\n".join([
        f"idx {int(ex['idx'])}",
        f"lat {meta['lat']:.2f}$^\\circ$, lon {meta['lon']:.2f}$^\\circ$",
        stamp,
        f"LOS {meta['los']:.2f}$^\\circ$, T$_{{sfc}}$ {meta['sfc_t']:.1f} K",
        f"BT RMSD {ex['metrics']['mono_bt_rmsd']:.2f} / "
        f"{ex['metrics']['chan_bt_rmsd']:.2f} K (mono/chan)",
        f"rad RMSD {ex['metrics']['mono_rad_rmsd']:.2e} / "
        f"{ex['metrics']['chan_rad_rmsd']:.2e}",
    ])


def plot_examples(wvn_m, wvn_c, examples, bt_stats, out_base):
    """
    One row per selected profile (worst, average-like, best):
    radiance spectra, BT spectra, ΔT_B against the all-profile mean ± σ band.
    """
    roles = ("worst", "average_like", "best")
    role_labels = {"worst": "Worst agreeing",
                   "average_like": "Closest to the mean profile",
                   "best": "Best agreeing"}
    fig, spec = ccw.default_figure_gridspec(
        rows=3, columns=3, width_in_cm=24.0, height_in_cm=21.0,
        hspace=0.50, wspace=0.30,
    )
    dbt_mean, dbt_std = bt_stats["mean"], bt_stats["std"]

    for row, role in enumerate(roles):
        ex = examples[role]
        panels = (
            ("rad", f"spectral radiance / {unit_rad_tex}"),
            ("bt", f"T$_B$ / {unit_bt_tex}"),
            ("d_bt", f"ΔT$_B$ (A − B) / {unit_bt_tex}"),
        )
        for col, (mode, ylab) in enumerate(panels):
            ax, font = ccw.default_plot_format(fig.add_subplot(spec[row, col]))
            if mode in ("rad", "bt"):
                src = "radiance" if mode == "rad" else "bt"
                ax.plot(wvn_m, ex[f"a_{src}"], color=color_a,
                        linewidth=mono_line_width, label=label_a)
                ax.plot(wvn_m, ex[f"b_{src}"], color=color_b,
                        linewidth=mono_line_width, label=label_b)
                ax.scatter(wvn_c, ex[f"a_{src}_chan"], color=color_a, s=3,
                           alpha=0.7, zorder=4)
                ax.scatter(wvn_c, ex[f"b_{src}_chan"], color=color_b, s=3,
                           alpha=0.7, zorder=4)
                if mode == "rad":
                    ax.set_ylim(bottom=0.0)
            else:
                ax.fill_between(wvn_m, dbt_mean - dbt_std, dbt_mean + dbt_std,
                                color=color_d, alpha=0.15,
                                label="all-profile mean ± σ")
                ax.plot(wvn_m, dbt_mean, color=color_d, linewidth=0.6,
                        linestyle="--")
                ax.axhline(0.0, color="0.5", linewidth=0.6, zorder=2)
                ax.plot(wvn_m, ex["d_bt"], color=color_d, linewidth=0.7,
                        zorder=5, label=f"idx {int(ex['idx'])}")
                ax.scatter(wvn_c, ex["d_bt_chan"], color=color_a, s=7,
                           marker="x", alpha=0.8, zorder=6,
                           label="channels")
                envelope = np.abs(dbt_mean) + dbt_std
                finite = ex["d_bt"][np.isfinite(ex["d_bt"])]
                lim = max(np.abs(finite).max(), np.nanmax(envelope)) * 1.08
                ax.set_ylim(-lim, lim)

            ax.set_ylabel(ylab, fontproperties=font)
            if row == 0:
                add_frequency_axis(ax, label=True)
            ax.legend(loc="lower right", handlelength=1.6, fontsize=6.5)
            if row == len(roles) - 1:
                ax.set_xlabel("Wavenumber / cm$^{-1}$", fontproperties=font)
            ax.set_xlim(wvn_m.min(), wvn_m.max())
            style_offset_text(ax)

            if col == 2:
                ax.annotate(
                    f"{role_labels[role]}\n" + example_annotation(ex),
                    xy=(0.02, 0.97), xycoords="axes fraction",
                    ha="left", va="top", fontsize=6.6,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                              edgecolor="0.7", alpha=0.85),
                )

    fig.savefig(f"{out_base}.png", dpi=300)
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)


def plot_profile_histogram(profile_idx, metrics, sel, out_base):
    """Per-profile BT RMSD histograms (mono and channel level)."""
    fig, spec = ccw.default_figure_gridspec(
        rows=1, columns=2, width_in_cm=24.0, height_in_cm=8.5, wspace=0.24
    )
    for col, (key, tag, wvn_note) in enumerate((
        ("mono_bt_rmsd", "monochromatic", "2350–2500 cm$^{-1}$"),
        ("chan_bt_rmsd", "IASI channels", "345 scipy-convolved"),
    )):
        ax, font = ccw.default_plot_format(fig.add_subplot(spec[0, col]))
        values = metrics[key]
        finite = np.isfinite(values)
        ax.hist(values[finite], bins=60, color=color_d, alpha=0.55,
                edgecolor="none")
        for label, sel_key, color, y_frac in (
            ("best", "best", color_b, 0.94),
            ("average-like", "average_like", ccw.palette["feature"], 0.78),
            ("worst", "worst", color_a, 0.94),
        ):
            pos = sel[sel_key]
            ax.axvline(values[pos], color=color, linewidth=1.0, linestyle="--")
            ax.annotate(f"{label}: idx {int(profile_idx[pos])}",
                        xy=(values[pos], y_frac),
                        xycoords=("data", "axes fraction"),
                        xytext=(4 if label == "best" else -4, 0),
                        textcoords="offset points",
                        ha="left" if label == "best" else "right",
                        va="top", fontsize=6.8, color=color)
        ax.annotate(
            f"mean {np.nanmean(values):.2f} K, "
            f"median {np.nanmedian(values):.2f} K",
            xy=(0.98, 0.72), xycoords="axes fraction", ha="right",
            fontsize=7, color=ccw.palette["feature"],
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor="0.8", alpha=0.85),
        )
        ax.set_xlabel(f"per-profile BT RMSD / K, {wvn_note}",
                      fontproperties=font)
        ax.set_ylabel("number of profiles", fontproperties=font)
        ax.set_title(f"{tag} level", fontproperties=font)

    fig.savefig(f"{out_base}.png", dpi=300)
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)


# =============================================================================
# %% comparison
# =============================================================================

def load_runs():
    """Load both runs on the common idx set and channel grid."""
    print("\nMonochromatic merged files")
    raw_files_a = discover_merged_raw(run_a)
    raw_files_b = discover_merged_raw(run_b)
    idx_a = np.unique(np.concatenate([file_idx(f) for f in raw_files_a]))
    idx_b = np.unique(np.concatenate([file_idx(f) for f in raw_files_b]))
    common_idx = np.intersect1d(idx_a, idx_b)
    print(f"  {run_a}: {idx_a.size} profiles")
    print(f"  {run_b}: {idx_b.size} profiles")
    print(f"  common profiles: {common_idx.size} "
          f"(idx {common_idx.min()}-{common_idx.max()})")

    wvn_m, freq_m, idx_am, rad_am = load_mono_arrays(
        raw_files_a, common_idx, mono_window_cm)
    _, freq_bm, idx_bm, rad_bm = load_mono_arrays(
        raw_files_b, common_idx, mono_window_cm)
    if not np.array_equal(idx_am, idx_bm):
        raise RuntimeError("profile mismatch between the monochromatic runs")
    if not np.allclose(freq_m, freq_bm, rtol=0, atol=1.0):
        raise RuntimeError("monochromatic frequency grids differ")
    bt_am = inverse_planck_frequency(freq_m, rad_am)
    bt_bm = inverse_planck_frequency(freq_m, rad_bm)

    print("\nConvolved (scipy) files")
    wvn_ca, freq_ca, idx_ac, rad_ac, bt_ac = load_channel_arrays(run_a,
                                                                  common_idx)
    wvn_cb, _, idx_bc, rad_bc, bt_bc = load_channel_arrays(run_b, common_idx)
    if not (np.array_equal(idx_ac, common_idx)
            and np.array_equal(idx_bc, common_idx)):
        raise RuntimeError("profile mismatch between the convolved runs")
    # restrict run B to run A's channels (exact centres, no interpolation)
    chan_sel = np.searchsorted(wvn_cb, wvn_ca)
    dist = np.abs(wvn_cb[chan_sel] - wvn_ca)
    if dist.max() > grid_match_tol_cm:
        raise ValueError(
            f"channel grid mismatch: {wvn_ca[int(dist.argmax())]} cm^-1 "
            f"is {dist.max():.3g} cm^-1 from the nearest {run_b} channel")
    print(f"  common IASI channels: {wvn_ca.size} "
          f"({wvn_ca.min():.1f}-{wvn_ca.max():.1f} cm^-1)")
    rad_bc, bt_bc = rad_bc[chan_sel], bt_bc[chan_sel]

    return {
        "mono": {"wvn": wvn_m, "freq": freq_m, "idx": idx_am,
                 "a_rad": rad_am, "b_rad": rad_bm,
                 "a_bt": bt_am, "b_bt": bt_bm},
        "chan": {"wvn": wvn_ca, "freq": freq_ca, "idx": idx_ac,
                 "a_rad": rad_ac, "b_rad": rad_bc,
                 "a_bt": bt_ac, "b_bt": bt_bc},
    }


def compute_statistics(data):
    """Spectral and per-profile difference statistics at both levels."""
    levels = {}
    for name, block in data.items():
        d_rad = block["a_rad"] - block["b_rad"]
        d_bt = block["a_bt"] - block["b_bt"]
        stats = {"wvn": block["wvn"], "freq": block["freq"]}
        for key, d in (("rad", d_rad), ("bt", d_bt)):
            mean, std, n = spectral_diff_stats(d)
            stats[key] = {"mean": mean, "std": std, "n": n}
        bias_bt, rmsd_bt, mae_bt = profile_diff_metrics(d_bt)
        bias_rad, rmsd_rad, mae_rad = profile_diff_metrics(d_rad)
        stats["profile"] = {"bt_bias": bias_bt, "bt_rmsd": rmsd_bt,
                            "bt_mae": mae_bt,
                            "radiance_bias": bias_rad,
                            "radiance_rmsd": rmsd_rad,
                            "radiance_mae": mae_rad}
        levels[name] = stats
    return levels


def build_examples(data, levels, profile_idx, sel):
    """Spectra and metadata of the selected example profiles, both levels."""
    targets = np.array([int(profile_idx[pos]) for pos in sel.values()])
    meta_all = load_profile_metadata(targets)
    examples = {}
    for role, pos in sel.items():
        entry = {"idx": int(profile_idx[pos]),
                 "meta": meta_all[int(profile_idx[pos])]}
        for level, suffix in (("mono", ""), ("chan", "_chan")):
            for side in ("a", "b", "d"):
                entry[f"{side}_radiance{suffix}"] = (
                    (data[level]["a_rad"] if side == "a" else
                     data[level]["b_rad"] if side == "b" else
                     data[level]["a_rad"] - data[level]["b_rad"])[:, pos])
                entry[f"{side}_bt{suffix}"] = (
                    (data[level]["a_bt"] if side == "a" else
                     data[level]["b_bt"] if side == "b" else
                     data[level]["a_bt"] - data[level]["b_bt"])[:, pos])
        entry["metrics"] = {
            "mono_bt_rmsd": levels["mono"]["profile"]["bt_rmsd"][pos],
            "mono_rad_rmsd": levels["mono"]["profile"]["radiance_rmsd"][pos],
            "chan_bt_rmsd": levels["chan"]["profile"]["bt_rmsd"][pos],
            "chan_rad_rmsd": levels["chan"]["profile"]["radiance_rmsd"][pos],
        }
        examples[role] = entry
    return examples


# =============================================================================
# %% export
# =============================================================================

def export_netcdf(out_file, data, levels, profile_idx, examples, sel,
                  source_files):
    """Write the difference statistics, profile metrics and spectra."""
    data_vars = {}

    for level in ("mono", "chan"):
        st, blk = levels[level], data[level]
        axis = f"{level}_wavenumber"
        for key, q, unit in (("rad", "radiance", unit_rad_plain),
                             ("bt", "bt", unit_bt_plain)):
            a_field = "a_rad" if key == "rad" else "a_bt"
            b_field = "b_rad" if key == "rad" else "b_bt"
            data_vars[f"{level}_diff_mean_{q}"] = (
                [axis], st[key]["mean"],
                {"units": unit,
                 "description": "mean across profiles of run A - run B"})
            data_vars[f"{level}_diff_std_{q}"] = (
                [axis], st[key]["std"],
                {"units": unit,
                 "description": "std across profiles (ddof=0) of run A - run B"})
            with np.errstate(invalid="ignore"):
                data_vars[f"{level}_run_a_mean_{q}"] = (
                    [axis], np.nanmean(blk[a_field], axis=1),
                    {"units": unit,
                     "description": "mean across profiles of run A"})
                data_vars[f"{level}_run_b_mean_{q}"] = (
                    [axis], np.nanmean(blk[b_field], axis=1),
                    {"units": unit,
                     "description": "mean across profiles of run B"})
        data_vars[f"{level}_n_profiles"] = (
            [axis], st["rad"]["n"].astype(np.int32),
            {"units": "1", "description": "valid profiles per frequency"})

    for level in ("mono", "chan"):
        for name, values in levels[level]["profile"].items():
            unit = unit_bt_plain if name.startswith("bt") else unit_rad_plain
            data_vars[f"profile_{level}_{name}"] = (
                ["profile"], values, {"units": unit})

    for role, ex in examples.items():
        for level in ("mono", "chan"):
            suffix = "" if level == "mono" else "_chan"
            axis = f"{level}_wavenumber"
            for side in ("a", "b", "d"):
                q = {"a": "run_a", "b": "run_b", "d": "diff"}[side]
                data_vars[f"{role}_{level}_{q}_radiance{suffix}"] = (
                    [axis], ex[f"{side}_radiance{suffix}"],
                    {"units": unit_rad_plain})
                data_vars[f"{role}_{level}_{q}_bt{suffix}"] = (
                    [axis], ex[f"{side}_bt{suffix}"], {"units": unit_bt_plain})

    for role, pos in sel.items():
        data_vars[f"{role}_profile_idx"] = (
            [], int(profile_idx[pos]),
            {"description": f"profile selected as {role.replace('_', ' ')} "
                            f"by {profile_metric} (monochromatic)"})

    out_ds = xr.Dataset(
        data_vars,
        coords={
            "mono_wavenumber": ("mono_wavenumber", levels["mono"]["wvn"],
                                {"units": "cm^-1"}),
            "mono_frequency": ("mono_wavenumber", levels["mono"]["freq"],
                               {"units": "Hz"}),
            "mono_frequency_ghz": ("mono_wavenumber",
                                   levels["mono"]["freq"] / 1.0e9,
                                   {"units": "GHz"}),
            "chan_wavenumber": ("chan_wavenumber", levels["chan"]["wvn"],
                                {"units": "cm^-1"}),
            "chan_frequency": ("chan_wavenumber", levels["chan"]["freq"],
                               {"units": "Hz"}),
            "chan_frequency_ghz": ("chan_wavenumber",
                                   levels["chan"]["freq"] / 1.0e9,
                                   {"units": "GHz"}),
            "profile": ("profile", profile_idx,
                        {"description": "common atmosphere idx"}),
        },
    )
    out_ds.attrs.update({
        "run_a": run_a,
        "run_b": run_b,
        "comparison_tag": comparison_tag,
        "difference": "run A - run B",
        "convolution_tag": convolution_tag,
        "ranking_metric": profile_metric,
        "ranking_level": "monochromatic window",
        "n_common_profiles": int(profile_idx.size),
        "n_mono_frequencies": int(levels["mono"]["wvn"].size),
        "n_common_channels": int(levels["chan"]["wvn"].size),
        "mono_window_cm": f"{mono_window_cm[0]} to {mono_window_cm[1]}",
        "mono_grid_match": "grids identical point by point",
        "std_convention": "population standard deviation (ddof=0)",
        "source_files": " | ".join(
            f"{run}: {p.name}" for run, p in source_files),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    out_ds.to_netcdf(str(out_file))
    print(f"\n  Exported {out_file}")


# =============================================================================
# %% main
# =============================================================================

def main():
    print("=" * 70)
    print("Direct run comparison: common window, common atmospheres")
    print("=" * 70)

    stats_folder.mkdir(parents=True, exist_ok=True)
    plot_folder.mkdir(parents=True, exist_ok=True)

    data = load_runs()
    levels = compute_statistics(data)
    profile_idx = data["mono"]["idx"]

    if profile_metric not in levels["mono"]["profile"]:
        raise ValueError(f"unknown profile_metric {profile_metric!r}")
    metric_values = levels["mono"]["profile"][profile_metric]
    sel = select_profiles(metric_values)

    print(f"\n  Ranking by mono {profile_metric} over {profile_idx.size} "
          "common profiles:")
    for role in ("worst", "average_like", "best"):
        pos = sel[role]
        print(f"    {role:13s}: idx {int(profile_idx[pos]):5d}  "
              f"{metric_values[pos]:.4f} K")
    print(f"    distribution: mean {np.nanmean(metric_values):.4f} K, "
          f"median {np.nanmedian(metric_values):.4f} K, "
          f"min {np.nanmin(metric_values):.4f} K, "
          f"max {np.nanmax(metric_values):.4f} K")

    print("\n  Spectral difference statistics (run A - run B):")
    for level in ("mono", "chan"):
        st = levels[level]
        for key, unit, fmt in (("rad", unit_rad_plain, ".2e"),
                               ("bt", "K", ".2f")):
            m, s = st[key]["mean"], st[key]["std"]
            print(f"    {level:4s} {key:3s}: mean offset "
                  f"[{np.nanmin(m):{fmt}}, {np.nanmax(m):{fmt}}] {unit}, "
                  f"std [{np.nanmin(s):{fmt}}, {np.nanmax(s):{fmt}}] {unit}")

    examples = build_examples(data, levels, profile_idx, sel)

    if export_stats:
        source_files = (
            [(run_a, p) for p in discover_merged_raw(run_a)]
            + [(run_b, p) for p in discover_merged_raw(run_b)]
        )
        export_netcdf(
            stats_folder / f"run_comparison_{comparison_tag}.nc",
            data, levels, profile_idx, examples, sel, source_files,
        )

    if make_plots:
        ccw.apply_plot_style()
        plot_spectral_stats(
            levels,
            plot_folder / f"fig_run_cmp_spectral_stats_{comparison_tag}",
        )
        plot_examples(
            levels["mono"]["wvn"], levels["chan"]["wvn"], examples,
            levels["mono"]["bt"],
            plot_folder / f"fig_run_cmp_examples_{comparison_tag}",
        )
        metrics_both = {
            "mono_bt_rmsd": levels["mono"]["profile"]["bt_rmsd"],
            "chan_bt_rmsd": levels["chan"]["profile"]["bt_rmsd"],
        }
        plot_profile_histogram(
            profile_idx, metrics_both, sel,
            plot_folder / f"fig_run_cmp_profile_hist_{comparison_tag}",
        )
        print(f"  Figures written to {plot_folder}")

    print("\nDone.")
    print("=" * 70)


if __name__ == "__main__":
    main()
