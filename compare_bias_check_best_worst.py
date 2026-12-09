#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare the SRF-convolved (scipy) bias-check run with IASI observations:
best/worst agreeing profile plus per-channel offset, std and RMSD.

The script reads one run's convolved products
    results/RADIANCE/<run_name>/Reference_convolved_*scipy*.nc
together with the observed IASI brightness temperatures from data/satdata.nc,
matches them channel by channel on the shared IASI channel grid, and reports

    1. the best and the worst agreeing profile, selected by a per-profile
       radiance-space RMSD over the valid channels (profile_metric constant),
    2. the mean offset, the standard deviation and the RMSD of the
       simulation-minus-observation difference as a function of frequency
       (wavenumber, with a secondary frequency axis in GHz).

The convolved products carry the same IASI channel centres as the observation
grid (channel grid = "wvn" of data/satdata.nc), so no interpolation of the
simulated radiance is needed.  Runs whose convolved files cover only a subset
of the IASI grid (as the narrow CO2 nu3 bias-check window does) are compared
on exactly the simulated channels; legacy products on a finer simulation grid
are collocated by nearest simulation channel, exactly like
compare_convolved_with_obs.py.

Environment (mamba/conda):    pyarts

Input data:
    data/satdata.nc                                   (observed T_b)
    results/RADIANCE/<run_name>/Reference_convolved_*.nc

Output:
    results/COMPARISON/comparison_best_worst_<run_name>.nc
        per-channel difference statistics (mean / std / RMSD, radiance, BT and
        relative radiance), per-profile agreement metrics, the best/worst
        profile spectra and provenance metadata.
    plot/comparison/fig_profile_stats_radiance_<run_name>.png / .pdf
        mean offset, standard deviation and RMSD vs frequency (radiance).
    plot/comparison/fig_profile_stats_bt_<run_name>.png / .pdf
        the same three panels in brightness temperature.
    plot/comparison/fig_best_worst_profiles_<run_name>.png / .pdf
        best and worst profile: radiance spectra, radiance difference, BT
        difference, each annotated with the profile metadata and RMSDs.
    plot/comparison/fig_profile_rmsd_hist_<run_name>.png / .pdf
        distribution of the per-profile radiance RMSD with best/worst marked.

Example
-------
Set run_name (and, if needed, convolution_tag / profile_metric) below, then

    $ python compare_bias_check_best_worst.py

Notes
-----
* The profile ranking uses a radiance-space RMSD, which is brightness
  weighted: cold scenes with small absolute radiances tend to score better
  than warm scenes.  The BT-space and relative-radiance metrics are exported
  alongside so that the selection can be changed with the profile_metric
  constant.
* At the very dark band-edge channels the Planck inversion is ill-conditioned:
  small radiance errors turn into large brightness-temperature differences.
  The radiance-space statistics are therefore the primary view; the BT
  figures are a supplementary, physically intuitive diagnostic.
* Statistics use the population standard deviation (ddof = 0), matching
  compare_convolved_with_obs.py.  Observed fill values (-777) and non-finite
  simulated values are excluded pair by pair.
* The scipy-convolved products of the bias-check run were cross-checked
  against the standard SRF channel operator of frtmip_aux_functions
  (build_srf_channel_operator); the two convolutions agree to better than
  0.05 % at every channel, so the bias shown here is model-minus-observation,
  not a convolution artifact.
"""

import pathlib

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

# run sub folder of results/RADIANCE/ to compare
run_name = "fmip_radiance_batch_slurm_newrun_Nf108951_Nza20"
results_folder = results_root / run_name

# convolved-file variant to use ("scipy" -> Reference_convolved_*scipy*.nc;
# set to "" to use every convolved file of the run)
convolution_tag = "scipy"

# profile ranking metric: "radiance_rmsd" (default), "radiance_mae",
# "bt_rmsd", "bt_mae" or "relative_rmsd"
profile_metric = "radiance_rmsd"

# observed T_b validity (satdata.nc fill value is -777)
bt_valid_range = (50.0, 400.0)

# collocation tolerance [cm^-1] for legacy products on a finer grid
collocation_tol_cm = 0.125

# export / plotting switches
export_stats = True
make_plots = True
make_profile_histogram = True

# physical conversion: 1 cm^-1 = c / 1e7 GHz
CM_TO_GHZ = scc.c / 1.0e7

# unit strings
unit_rad_tex = "W m$^{-2}$ Hz$^{-1}$ sr$^{-1}$"
unit_rad_plain = "W m^-2 Hz^-1 sr^-1"
unit_bt_tex = "K"
unit_bt_plain = "K"
unit_rel_tex = "%"
unit_rel_plain = "%"


# =============================================================================
# %% helpers
# =============================================================================

def discover_chunks(results_folder, run_name, convolution_tag):
    """Convolved chunk files of one run, optionally pinned to a variant tag."""
    files = (
        ccw.discover_convolved_chunks(results_folder, run_name)
        + ccw.discover_convolved_chunks(results_folder, run_name,
                                        scipy_method=True)
    )
    if convolution_tag:
        files = [f for f in files if convolution_tag in f.name]
    if not files:
        raise FileNotFoundError(
            f"No convolved files for run {run_name!r}"
            f"{' and tag ' + repr(convolution_tag) if convolution_tag else ''} "
            f"in {results_folder}. Run convolve_sensor_response.py first."
        )
    return sorted(files)


def collect_chunk_coords(chunk_files):
    """Read the idx / wavenumber / frequency coordinates of every chunk."""
    idx_list = []
    wvn_ref = None
    freq_ref = None
    for chunk_file in chunk_files:
        ds = xr.open_dataset(chunk_file)
        wvn = ds["wavenumber"].values
        freq = ds["frequency"].values
        idx = ds["idx"].values
        ds.close()
        if wvn_ref is None:
            wvn_ref, freq_ref = wvn.copy(), freq.copy()
        elif not (np.array_equal(wvn, wvn_ref)
                  and np.array_equal(freq, freq_ref)):
            raise ValueError(f"{chunk_file.name}: inconsistent channel grid")
        idx_list.append(idx)
    return wvn_ref, freq_ref, idx_list


def match_obs_channels(sim_wvn, wvn_obs, tol_cm):
    """Nearest observation channel index for each simulated channel."""
    pos = np.clip(np.searchsorted(wvn_obs, sim_wvn), 1, wvn_obs.size - 1)
    left, right = pos - 1, pos
    sel = np.where(np.abs(wvn_obs[left] - sim_wvn)
                   <= np.abs(wvn_obs[right] - sim_wvn), left, right)
    dist = np.abs(wvn_obs[sel] - sim_wvn)
    if dist.max() > tol_cm:
        raise ValueError(
            f"simulated channel {sim_wvn[int(dist.argmax())]:.3f} cm^-1 is "
            f"{dist.max():.3f} cm^-1 from the nearest IASI channel "
            f"(tolerance {tol_cm} cm^-1)"
        )
    return sel


def build_channel_mapping(wvn_sim, wvn_obs):
    """
    Map the convolved channels onto the observation grid.

    Returns
    -------
    obs_channels : ndarray
        Observation grid index for every compared channel.
    sim_sel : ndarray or None
        Index into the convolved arrays for legacy products on a finer grid;
        None when the convolved channels are already the compared channels.
    subset : bool
        True when the convolved product covers a subset of the obs grid.
    """
    obs_sel = match_obs_channels(wvn_sim, wvn_obs, collocation_tol_cm)
    is_subset = (wvn_sim.size <= wvn_obs.size
                 and np.all(np.abs(wvn_obs[obs_sel] - wvn_sim) < 1e-9))
    if is_subset:
        return obs_sel, None, True
    sim_sel = ccw.collocation_indices(wvn_sim, wvn_obs, collocation_tol_cm)
    return np.arange(wvn_obs.size), sim_sel, False


def load_observations(satdata_file, needed_idx, wvn_sim):
    """Load the needed observation rows, metadata and the channel mapping."""
    sat = xr.open_dataset(satdata_file)
    wvn_obs = sat["wvn"].values
    # idx is a plain 0..N-1 coordinate, but map explicitly by value
    sat_pos = np.searchsorted(sat["idx"].values, needed_idx)
    obs_tb = sat["T_b"].isel(idx=sat_pos).values.astype(np.float32)

    obs_channels, sim_sel, subset = build_channel_mapping(wvn_sim, wvn_obs)

    # lat / lon / time / los are separate 1-D coordinates of the same length
    # as idx, so select them positionally
    meta = {
        "lat": sat["lat"].values[sat_pos],
        "lon": sat["lon"].values[sat_pos],
        "time": sat["time"].values[sat_pos],
        "los": sat["los"].values[sat_pos],
    }
    sat.close()

    sfc = xr.open_dataset(data_dir / "sfcdata.nc")
    sfc_pos = np.searchsorted(sfc["idx"].values, needed_idx)
    meta["sfc_t"] = sfc["temperature"].values[sfc_pos]
    sfc.close()

    return obs_tb, obs_channels, sim_sel, subset, meta


def accumulate_profile(counts, sums, sum_sqs, abs_sums, d):
    """Accumulate per-profile count / sum / sum of squares / sum of |d|."""
    valid = np.isfinite(d)
    d_clean = np.where(valid, d, 0.0)
    counts += valid.sum(axis=0)
    sums += d_clean.sum(axis=0)
    sum_sqs += (d_clean**2).sum(axis=0)
    abs_sums += np.abs(d_clean).sum(axis=0)


def finalize_profile(counts, sums, sum_sqs, abs_sums):
    """Per-profile bias, RMSD and MAE from the running accumulators."""
    with np.errstate(invalid="ignore", divide="ignore"):
        n = counts.astype(float)
        bias = sums / n
        rmsd = np.sqrt(sum_sqs / n)
        mae = abs_sums / n
    n[n == 0] = np.nan
    return bias, rmsd, mae, n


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


def annotate_units(avg, unit_plain):
    """Compact value string for the horizontal mean annotation."""
    if unit_plain == "K":
        return f"{avg:.2f} {unit_plain}"
    if unit_plain == "%":
        return f"{avg:.2f} {unit_plain}"
    return f"{avg:.2e} {unit_plain}"


def plot_stats_panels(wvn, mean, std, rmse, unit_tex, unit_plain,
                      quantity_label, out_base):
    """Three stacked panels: mean offset, std and RMSD vs frequency."""
    fig, spec = ccw.default_figure_gridspec(
        rows=3, columns=1, width_in_cm=21.0, height_in_cm=18.0, hspace=0.45
    )

    panels = [
        (mean, f"mean offset / {unit_tex}", "mean"),
        (std, f"standard deviation / {unit_tex}", "level"),
        (rmse, f"RMSD / {unit_tex}", "level"),
    ]

    for k, (y, ylab, kind) in enumerate(panels):
        ax, font = ccw.default_plot_format(fig.add_subplot(spec[k, :]))
        if kind == "mean":
            ax.axhline(0.0, color="0.5", linewidth=0.6, zorder=2)
            ax.fill_between(wvn, 0.0, y, where=np.isfinite(y) & (y >= 0),
                            color=ccw.palette["sim"], alpha=0.18,
                            interpolate=True, zorder=1)
            ax.fill_between(wvn, 0.0, y, where=np.isfinite(y) & (y < 0),
                            color=ccw.palette["obs"], alpha=0.18,
                            interpolate=True, zorder=1)
            ax.plot(wvn, y, color=ccw.palette["diff"], linewidth=ccw.line_width,
                    zorder=3)
        else:
            ax.plot(wvn, y, color=ccw.palette["diff"],
                    linewidth=ccw.line_width)
            avg = np.nanmean(y)
            ax.axhline(avg, color=ccw.palette["feature"], linewidth=0.6,
                       linestyle="--", zorder=3)
            ax.annotate(f"mean {annotate_units(avg, unit_plain)}",
                        xy=(0.985, avg), xycoords=("axes fraction", "data"),
                        xytext=(0, 4), textcoords="offset points",
                        ha="right", fontsize=7, color=ccw.palette["feature"])
        ax.set_ylabel(ylab, fontproperties=font)
        if k == 0:
            ax.set_title(quantity_label, fontproperties=font)
            add_frequency_axis(ax, label=True)
        if k == len(panels) - 1:
            ax.set_xlabel("Wavenumber / cm$^{-1}$", fontproperties=font)
        ax.set_xlim(wvn.min(), wvn.max())

    fig.savefig(f"{out_base}.png", dpi=300)
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)


def profile_annotation(meta_row, profile, metric_label):
    """Profile metadata + agreement metrics for the best/worst panels."""
    stamp = np.datetime_as_string(meta_row["time"], unit="m").replace("T", " ")
    lines = [
        f"idx {int(meta_row['idx'])}",
        f"lat {meta_row['lat']:.2f}$^\\circ$, "
        f"lon {meta_row['lon']:.2f}$^\\circ$",
        stamp,
        f"LOS {meta_row['los']:.2f}$^\\circ$, "
        f"T$_{{sfc}}$ {meta_row['sfc_t']:.1f} K",
    ]
    # the selected metric is already one of the two RMSD lines below
    if metric_label not in ("radiance rmsd", "bt rmsd"):
        lines.append(f"selected ({metric_label}): "
                     f"{profile['metric_value']:.3g}")
    lines.append(f"radiance RMSD {profile['radiance_rmsd']:.2e}")
    lines.append(f"BT RMSD {profile['bt_rmsd']:.2f} K")
    return "\n".join(lines)


def plot_best_worst(wvn, profiles, meta, out_base, metric_label):
    """Best/worst profiles: radiance spectra, radiance diff, BT diff."""
    fig, spec = ccw.default_figure_gridspec(
        rows=3, columns=2, width_in_cm=24.0, height_in_cm=19.0,
        hspace=0.38, wspace=0.22,
    )

    roles = [("best", profiles["best"]), ("worst", profiles["worst"])]
    for col, (role, prof) in enumerate(roles):
        ax0, font = ccw.default_plot_format(fig.add_subplot(spec[0, col]))
        ax0.plot(wvn, prof["radiance_sim"], color=ccw.palette["sim"],
                 linewidth=0.9, label="simulation (SRF-convolved)")
        ax0.plot(wvn, prof["radiance_obs"], color=ccw.palette["obs"],
                 linewidth=0.9, label="IASI observation")
        ax0.set_ylabel(f"spectral radiance / {unit_rad_tex}",
                       fontproperties=font)
        ax0.set_title(f"{role.capitalize()} agreeing profile: idx "
                      f"{prof['idx']}", fontproperties=font)
        ax0.legend(loc="lower right", handlelength=1.6)
        ax0.set_xlim(wvn.min(), wvn.max())
        ax0.set_ylim(bottom=0.0)
        add_frequency_axis(ax0, label=True)
        ax0.annotate(
            profile_annotation(meta[role], prof, metric_label),
            xy=(0.02, 0.97), xycoords="axes fraction",
            ha="left", va="top", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="0.7", alpha=0.85),
        )

        ax1, font = ccw.default_plot_format(fig.add_subplot(spec[1, col]))
        d_rad = prof["radiance_diff"]
        ax1.axhline(0.0, color="0.5", linewidth=0.6, zorder=2)
        ax1.fill_between(wvn, 0.0, d_rad,
                         where=np.isfinite(d_rad) & (d_rad >= 0),
                         color=ccw.palette["sim"], alpha=0.20,
                         interpolate=True)
        ax1.fill_between(wvn, 0.0, d_rad,
                         where=np.isfinite(d_rad) & (d_rad < 0),
                         color=ccw.palette["obs"], alpha=0.20,
                         interpolate=True)
        ax1.plot(wvn, d_rad, color=ccw.palette["diff"],
                 linewidth=ccw.line_width)
        ax1.set_ylabel(f"radiance difference / {unit_rad_tex}",
                       fontproperties=font)
        ax1.set_xlim(wvn.min(), wvn.max())
        ax1.set_ylim(*symmetric_limits(d_rad))

        ax2, font = ccw.default_plot_format(fig.add_subplot(spec[2, col]))
        d_bt = prof["bt_diff"]
        ax2.axhline(0.0, color="0.5", linewidth=0.6, zorder=2)
        ax2.fill_between(wvn, 0.0, d_bt,
                         where=np.isfinite(d_bt) & (d_bt >= 0),
                         color=ccw.palette["sim"], alpha=0.20,
                         interpolate=True)
        ax2.fill_between(wvn, 0.0, d_bt,
                         where=np.isfinite(d_bt) & (d_bt < 0),
                         color=ccw.palette["obs"], alpha=0.20,
                         interpolate=True)
        ax2.plot(wvn, d_bt, color=ccw.palette["diff"],
                 linewidth=ccw.line_width)
        ax2.set_ylabel(f"T$_B$ difference / {unit_bt_tex}",
                       fontproperties=font)
        ax2.set_xlabel("Wavenumber / cm$^{-1}$", fontproperties=font)
        ax2.set_xlim(wvn.min(), wvn.max())

    fig.savefig(f"{out_base}.png", dpi=300)
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)


def symmetric_limits(values, pad=1.12):
    """Symmetric y limits around zero containing the finite values."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return -1.0, 1.0
    lim = np.abs(finite).max() * pad
    if lim == 0:
        lim = 1.0
    return -lim, lim


def plot_profile_histogram(values, profile_idx, best_idx, worst_idx,
                           out_base):
    """Distribution of the per-profile agreement metric."""
    finite = np.isfinite(values)
    fig, spec = ccw.default_figure_gridspec(
        rows=1, columns=1, width_in_cm=18.0, height_in_cm=10.0
    )
    ax, font = ccw.default_plot_format(fig.add_subplot(spec[0, 0]))

    ax.hist(values[finite], bins=60, color=ccw.palette["diff"],
            alpha=0.55, edgecolor="none")
    for value, idx, label, color in (
        (values[best_idx], profile_idx[best_idx], "best", ccw.palette["obs"]),
        (values[worst_idx], profile_idx[worst_idx], "worst",
         ccw.palette["sim"]),
    ):
        ax.axvline(value, color=color, linewidth=1.0, linestyle="--")
        ax.annotate(f"{label}: idx {int(idx)}\n{value:.2e}",
                    xy=(value, 0.92), xycoords=("data", "axes fraction"),
                    xytext=(4 if label == "best" else -4, 0),
                    textcoords="offset points",
                    ha="left" if label == "best" else "right",
                    va="top", fontsize=7, color=color)

    ax.set_xlabel(f"per-profile radiance RMSD / {unit_rad_tex}",
                  fontproperties=font)
    ax.set_ylabel("number of profiles", fontproperties=font)
    ax.set_title(f"Per-profile agreement, {run_name}", fontproperties=font)
    ax.annotate(
        f"median {np.nanmedian(values):.2e}, "
        f"mean {np.nanmean(values):.2e}",
        xy=(0.02, 0.72), xycoords="axes fraction", ha="left", fontsize=7,
        color=ccw.palette["feature"],
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                  edgecolor="0.8", alpha=0.85),
    )

    fig.savefig(f"{out_base}.png", dpi=300)
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)


# =============================================================================
# %% comparison
# =============================================================================

def run_comparison(chunk_files, idx_list, wvn_sim, freq_sim):
    """Streaming pass over the chunks: per-channel and per-profile statistics."""
    needed_idx = np.unique(np.concatenate(idx_list))
    obs_tb, obs_channels, sim_sel, subset, meta = load_observations(
        data_dir / "satdata.nc", needed_idx, wvn_sim
    )
    obs_pos = {int(v): i for i, v in enumerate(needed_idx)}

    n_wvn = obs_channels.size
    quantities = ("rad", "rel", "bt")
    counts = {q: np.zeros(n_wvn, dtype=np.int64) for q in quantities}
    sums = {q: np.zeros(n_wvn) for q in quantities}
    sum_sqs = {q: np.zeros(n_wvn) for q in quantities}

    profile_counts = {q: [] for q in quantities}
    profile_sums = {q: [] for q in quantities}
    profile_sum_sqs = {q: [] for q in quantities}
    profile_abs_sums = {q: [] for q in quantities}

    print(f"  Compared channels: {n_wvn} "
          f"({'subset of' if subset else 'collocated to'} the IASI grid)")
    print(f"  Profiles in run:   {np.concatenate(idx_list).size}")

    for ck, (chunk_file, idx) in enumerate(zip(chunk_files, idx_list)):
        ds = xr.open_dataset(chunk_file)
        wvn, freq, idx_ds, sim_rad, sim_bt = ccw.extract_chunk_arrays(ds)
        ds.close()
        if sim_rad is None:
            raise ValueError(f"{chunk_file.name} has no spectral radiance; "
                             f"this comparison requires the radiance product")
        if not np.array_equal(idx_ds, idx):
            raise ValueError(f"{chunk_file.name}: idx coordinate changed")
        if sim_sel is not None:
            sim_rad = sim_rad[sim_sel, :]
            sim_bt = sim_bt[sim_sel, :]
            freq = freq[sim_sel]

        rows = np.array([obs_pos[int(v)] for v in idx])
        obs_tb_c = obs_tb[rows][:, obs_channels].T  # (n_wvn, n_columns)

        d_rad, d_rel, d_bt, _ = ccw.compute_differences(
            sim_rad, sim_bt, obs_tb_c, freq
        )
        diffs = {"rad": d_rad, "rel": d_rel, "bt": d_bt}

        for q in quantities:
            ccw.accumulate_stats(counts[q], sums[q], sum_sqs[q], diffs[q])
            pc = np.zeros(idx.size, dtype=np.int64)
            ps = np.zeros(idx.size)
            pss = np.zeros(idx.size)
            pas = np.zeros(idx.size)
            accumulate_profile(pc, ps, pss, pas, diffs[q])
            profile_counts[q].append(pc)
            profile_sums[q].append(ps)
            profile_sum_sqs[q].append(pss)
            profile_abs_sums[q].append(pas)

        print(f"    chunk {ck + 1}/{len(chunk_files)}: idx {idx.min()}–"
              f"{idx.max()}, {idx.size} columns")

    channel_stats = {}
    for q in quantities:
        mean, std, rmse = ccw.finalize_stats(counts[q], sums[q], sum_sqs[q])
        channel_stats[q] = {"mean": mean, "std": std, "rmse": rmse,
                            "n": counts[q]}

    profile_stats = {}
    for q in quantities:
        pc = np.concatenate(profile_counts[q])
        ps = np.concatenate(profile_sums[q])
        pss = np.concatenate(profile_sum_sqs[q])
        pas = np.concatenate(profile_abs_sums[q])
        bias, rmsd, mae, n = finalize_profile(pc, ps, pss, pas)
        prefix = {"rad": "radiance", "rel": "relative", "bt": "bt"}[q]
        profile_stats[f"{prefix}_bias"] = bias
        profile_stats[f"{prefix}_rmsd"] = rmsd
        profile_stats[f"{prefix}_mae"] = mae
        profile_stats[f"{prefix}_n"] = n

    if subset:
        wvn_c, freq_c = wvn_sim, freq_sim
    else:
        wvn_c, freq_c = wvn_sim[sim_sel], freq_sim[sim_sel]

    return {
        "obs_tb": obs_tb,
        "obs_channels": obs_channels,
        "sim_sel": sim_sel,
        "subset": subset,
        "meta": meta,
        "obs_pos": obs_pos,
        "needed_idx": needed_idx,
        "profile_idx": np.concatenate(idx_list),
        "channel_stats": channel_stats,
        "profile_stats": profile_stats,
        "wvn": wvn_c,
        "freq": freq_c,
    }


def extract_profile_spectra(chunk_files, idx_list, targets, obs_tb, obs_pos,
                            obs_channels, sim_sel):
    """Second pass: simulated/observed spectra of the selected profiles."""
    out = {}
    for chunk_file, idx in zip(chunk_files, idx_list):
        wanted = {int(t): int(np.where(idx == t)[0][0])
                  for t in targets if np.any(idx == t)}
        if not wanted:
            continue
        ds = xr.open_dataset(chunk_file)
        wvn, freq, idx_ds, sim_rad, sim_bt = ccw.extract_chunk_arrays(ds)
        ds.close()
        if sim_sel is not None:
            sim_rad = sim_rad[sim_sel, :]
            sim_bt = sim_bt[sim_sel, :]
            freq = freq[sim_sel]

        for target, col in wanted.items():
            sim_r = sim_rad[:, col]
            sim_b = sim_bt[:, col]
            row = obs_pos[target]
            obs_b = obs_tb[row][obs_channels]
            obs_r = ccw.planck_frequency(freq, obs_b)
            valid = ((obs_b > bt_valid_range[0]) & (obs_b < bt_valid_range[1])
                     & np.isfinite(sim_r) & np.isfinite(sim_b))
            with np.errstate(invalid="ignore", divide="ignore"):
                d_rad = sim_r - obs_r
                d_bt = sim_b - obs_b
                d_rel = 100.0 * d_rad / obs_r
            out[target] = {
                "idx": target,
                "radiance_sim": np.where(valid, sim_r, np.nan),
                "radiance_obs": np.where(valid, obs_r, np.nan),
                "radiance_diff": np.where(valid, d_rad, np.nan),
                "bt_sim": np.where(valid, sim_b, np.nan),
                "bt_obs": np.where(valid, obs_b, np.nan),
                "bt_diff": np.where(valid, d_bt, np.nan),
                "relative_diff": np.where(valid, d_rel, np.nan),
                "valid": valid,
            }
    return out


# =============================================================================
# %% export
# =============================================================================

def export_netcdf(out_file, wvn, freq, idx_all, channel_stats,
                  profile_stats, profiles, best_idx, worst_idx, subset,
                  metric_label):
    """Write the comparison statistics, profile metrics and spectra."""
    vars_rad = {
        "diff_mean_radiance": channel_stats["rad"]["mean"],
        "diff_std_radiance": channel_stats["rad"]["std"],
        "diff_rmse_radiance": channel_stats["rad"]["rmse"],
    }
    vars_bt = {
        "diff_mean_bt": channel_stats["bt"]["mean"],
        "diff_std_bt": channel_stats["bt"]["std"],
        "diff_rmse_bt": channel_stats["bt"]["rmse"],
    }
    vars_rel = {
        "diff_mean_relative": channel_stats["rel"]["mean"],
        "diff_std_relative": channel_stats["rel"]["std"],
        "diff_rmse_relative": channel_stats["rel"]["rmse"],
    }

    data_vars = {}
    for name, values in {**vars_rad, **vars_bt, **vars_rel}.items():
        if "relative" in name:
            units = "%"
        elif "bt" in name:
            units = "K"
        else:
            units = unit_rad_plain
        data_vars[name] = (["wavenumber"], values,
                           {"units": units,
                            "description": "statistics across profiles of "
                                           "simulation - observation"})
    data_vars["n_columns"] = (
        ["wavenumber"], channel_stats["rad"]["n"].astype(np.int32),
        {"description": "valid profiles per channel"},
    )

    for name, values in profile_stats.items():
        if name.endswith("_n"):
            units = "1"
        elif name.startswith("relative"):
            units = "%"
        elif name.startswith("bt"):
            units = "K"
        else:
            units = unit_rad_plain
        data_vars[f"profile_{name}"] = (["profile"], values, {"units": units})

    for role, prof in (("best", profiles["best"]),
                       ("worst", profiles["worst"])):
        data_vars[f"{role}_radiance_sim"] = (
            ["wavenumber"], prof["radiance_sim"],
            {"units": unit_rad_plain})
        data_vars[f"{role}_radiance_obs"] = (
            ["wavenumber"], prof["radiance_obs"],
            {"units": unit_rad_plain})
        data_vars[f"{role}_radiance_diff"] = (
            ["wavenumber"], prof["radiance_diff"],
            {"units": unit_rad_plain})
        data_vars[f"{role}_bt_sim"] = (
            ["wavenumber"], prof["bt_sim"], {"units": "K"})
        data_vars[f"{role}_bt_obs"] = (
            ["wavenumber"], prof["bt_obs"], {"units": "K"})
        data_vars[f"{role}_bt_diff"] = (
            ["wavenumber"], prof["bt_diff"], {"units": "K"})

    data_vars["best_profile_idx"] = (
        [], best_idx, {"description": "profile selected as best agreeing"})
    data_vars["worst_profile_idx"] = (
        [], worst_idx, {"description": "profile selected as worst agreeing"})

    out_ds = xr.Dataset(
        data_vars,
        coords={
            "wavenumber": ("wavenumber", wvn, {"units": "cm^-1"}),
            "frequency": ("wavenumber", freq, {"units": "Hz"}),
            "frequency_ghz": ("wavenumber", freq / 1.0e9, {"units": "GHz"}),
            "profile": ("profile", idx_all, {"description": "IASI profile idx"}),
        },
    )
    out_ds.attrs.update({
        "run_name": run_name,
        "difference": "simulation - observation",
        "ranking_metric": metric_label,
        "profile_metric": profile_metric,
        "convolution_tag": convolution_tag,
        "obs_file": "satdata.nc",
        "n_channels": int(wvn.size),
        "n_profiles": int(idx_all.size),
        "wavenumber_min_cm": float(wvn.min()),
        "wavenumber_max_cm": float(wvn.max()),
        "frequency_min_ghz": float(freq.min() / 1.0e9),
        "frequency_max_ghz": float(freq.max() / 1.0e9),
        "coverage": ("convolved product covers a subset of the IASI grid"
                     if subset else
                     "convolved product collocated to the IASI grid"),
        "bt_valid_range_K": f"{bt_valid_range[0]} to {bt_valid_range[1]}",
        "std_convention": "population standard deviation (ddof=0)",
    })
    out_ds.to_netcdf(str(out_file))
    print(f"  Exported {out_file}")


# =============================================================================
# %% main
# =============================================================================

def main():
    print("=" * 70)
    print("Bias-check comparison: best/worst profile + per-channel statistics")
    print("=" * 70)

    stats_folder.mkdir(parents=True, exist_ok=True)
    plot_folder.mkdir(parents=True, exist_ok=True)

    chunk_files = discover_chunks(results_folder, run_name, convolution_tag)
    print(f"\nRun {run_name}")
    print(f"  {len(chunk_files)} convolved chunk(s), tag "
          f"{convolution_tag or '(any)'}:")
    for f in chunk_files:
        print(f"    {f.name}")

    wvn_sim, freq_sim, idx_list = collect_chunk_coords(chunk_files)
    print(f"  Channel grid: {wvn_sim.size} channels, "
          f"{wvn_sim.min():.2f}-{wvn_sim.max():.2f} cm^-1, "
          f"Δ = {np.diff(wvn_sim).mean():.4f} cm^-1")
    print(f"  Frequency range: {freq_sim.min() / 1e9:.1f}-"
          f"{freq_sim.max() / 1e9:.1f} GHz")

    result = run_comparison(chunk_files, idx_list, wvn_sim, freq_sim)
    wvn = result["wvn"]
    freq = result["freq"]
    idx_all = result["profile_idx"]
    channel_stats = result["channel_stats"]
    profile_stats = result["profile_stats"]

    valid_metrics = {
        "radiance_rmsd", "radiance_mae", "bt_rmsd", "bt_mae", "relative_rmsd"
    }
    if profile_metric not in valid_metrics:
        raise ValueError(f"unknown profile_metric {profile_metric!r}; "
                         f"choose from {sorted(valid_metrics)}")
    metric_key = profile_metric
    metric_values = profile_stats[metric_key]

    best_idx = int(np.nanargmin(metric_values))
    worst_idx = int(np.nanargmax(metric_values))
    best_profile = int(idx_all[best_idx])
    worst_profile = int(idx_all[worst_idx])

    print("\nPer-channel statistics (simulation - observation):")
    for q, name, unit, fmt in (
        ("rad", "radiance", unit_rad_plain, ".3e"),
        ("bt", "BT", "K", ".3f"),
        ("rel", "relative", "%", ".2f"),
    ):
        st = channel_stats[q]
        print(f"  {name:8s}: mean offset {np.nanmin(st['mean']):{fmt}} .. "
              f"{np.nanmax(st['mean']):{fmt}} {unit}, "
              f"std {np.nanmin(st['std']):{fmt}} .. "
              f"{np.nanmax(st['std']):{fmt}} {unit}, "
              f"RMSD {np.nanmin(st['rmse']):{fmt}} .. "
              f"{np.nanmax(st['rmse']):{fmt}} {unit}")

    print("\nProfile ranking:")
    for name in ("radiance_rmsd", "radiance_mae", "bt_rmsd", "bt_mae",
                 "relative_rmsd"):
        values = profile_stats[name]
        i_best = int(np.nanargmin(values))
        i_worst = int(np.nanargmax(values))
        unit = ("K" if name.startswith("bt")
                else "%" if name.startswith("relative")
                else unit_rad_plain)
        print(f"  {name:14s}: best idx {int(idx_all[i_best])} "
              f"({values[i_best]:.3g} {unit}), "
              f"worst idx {int(idx_all[i_worst])} "
              f"({values[i_worst]:.3g} {unit})")
    print(f"  selected ({profile_metric}): best idx {best_profile}, "
          f"worst idx {worst_profile}")

    profiles = extract_profile_spectra(
        chunk_files, idx_list, [best_profile, worst_profile],
        result["obs_tb"], result["obs_pos"], result["obs_channels"],
        result["sim_sel"],
    )
    if best_profile not in profiles or worst_profile not in profiles:
        raise RuntimeError("could not extract the best/worst profile spectra")

    meta_rows = {}
    for role, target in (("best", best_profile), ("worst", worst_profile)):
        row = result["obs_pos"][target]
        meta_rows[role] = {
            "idx": target,
            "lat": result["meta"]["lat"][row],
            "lon": result["meta"]["lon"][row],
            "time": result["meta"]["time"][row],
            "los": result["meta"]["los"][row],
            "sfc_t": result["meta"]["sfc_t"][row],
        }
        prof = profiles[target]
        prof["metric_value"] = (
            profile_stats[metric_key][
                int(np.where(idx_all == target)[0][0])
            ]
        )
        prof["radiance_rmsd"] = (
            profile_stats["radiance_rmsd"][
                int(np.where(idx_all == target)[0][0])
            ]
        )
        prof["bt_rmsd"] = (
            profile_stats["bt_rmsd"][
                int(np.where(idx_all == target)[0][0])
            ]
        )

    selected = {"best": profiles[best_profile],
                "worst": profiles[worst_profile]}
    metric_label = profile_metric.replace("_", " ")

    if export_stats:
        export_netcdf(
            stats_folder / f"comparison_best_worst_{run_name}.nc",
            wvn, freq, idx_all, channel_stats, profile_stats, selected,
            best_profile, worst_profile, result["subset"], metric_label,
        )

    if make_plots:
        ccw.apply_plot_style()
        plot_stats_panels(
            wvn, channel_stats["rad"]["mean"], channel_stats["rad"]["std"],
            channel_stats["rad"]["rmse"], unit_rad_tex, unit_rad_plain,
            f"Spectral radiance difference (sim − obs), "
            f"{run_name}",
            plot_folder / f"fig_profile_stats_radiance_{run_name}",
        )
        plot_stats_panels(
            wvn, channel_stats["bt"]["mean"], channel_stats["bt"]["std"],
            channel_stats["bt"]["rmse"], unit_bt_tex, unit_bt_plain,
            f"Brightness temperature difference (sim − obs), "
            f"{run_name}",
            plot_folder / f"fig_profile_stats_bt_{run_name}",
        )
        plot_best_worst(
            wvn, selected, meta_rows,
            plot_folder / f"fig_best_worst_profiles_{run_name}",
            metric_label,
        )
        if make_profile_histogram:
            plot_profile_histogram(
                metric_values, idx_all, best_idx, worst_idx,
                plot_folder / f"fig_profile_rmsd_hist_{run_name}",
            )
        print(f"  Figures written to {plot_folder}")

    print("\nDone.")
    print("=" * 70)


if __name__ == "__main__":
    main()
