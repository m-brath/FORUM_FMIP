#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive HTML companion of compare_runs_direct.py.

Re-renders the three run-comparison figures as a single self-contained
plotly HTML page (zoom, pan, hover with wavenumber + frequency + value,
legend toggling, log-scale buttons for the std panels, and a bin-count
slider for the histograms):

    1. spectral difference statistics (mean / std of Δ vs frequency,
       radiance and BT, monochromatic and IASI-channel level),
    2. example profiles (worst / average-like / best, radiance and BT
       spectra of both runs plus ΔT_B against the all-profile mean ± σ band),
    3. per-profile BT RMSD histograms with the three selected profiles marked.

The script reads only the compact statistics products exported by
compare_runs_direct.py (results/COMPARISON/run_comparison_<tag>.nc), so it
never touches the large merged run files; the example-profile lat / lon /
time / los metadata are fetched from data/satdata.nc and data/sfcdata.nc.

Environment (mamba/conda):    pyarts  (requires plotly, pip-installable)

Input data:
    results/COMPARISON/run_comparison_<comparison_tag>.nc
    data/satdata.nc, data/sfcdata.nc    (example-profile metadata only)

Output:
    plot/comparison/run_comparison_<comparison_tag>_interactive.html

Example
-------
Run compare_runs_direct.py first, then

    $ python plot_runs_direct_interactive.py

Notes
-----
* The page embeds the plotly.js bundle once (in the first figure) and is
  fully usable offline; the secondary GHz axis of the static figures is
  replaced by the frequency (GHz) shown in every hover tooltip.
* The ΔT_B panels of the examples figure draw the ±σ band from the
  monochromatic difference statistics (mono_diff_mean_bt /
  mono_diff_std_bt), exactly like the static figure.
"""

import numpy as np
import xarray as xr

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

import compare_runs_direct as crd


# =============================================================================
# %% paths / constants  (edit here)
# =============================================================================

comparison_tag = crd.comparison_tag
in_file = crd.stats_folder / f"run_comparison_{comparison_tag}.nc"
out_html = crd.plot_folder / f"run_comparison_{comparison_tag}_interactive.html"

# page figure sizes [px]
fig_width = 1180
stats_height = 880
examples_height = 1320
hist_height = 500

# colours matching the static figures
color_a = crd.color_a
color_b = crd.color_b
color_d = crd.color_d
color_feature = crd.ccw.palette["feature"]

# example roles, in figure order
roles = ("worst", "average_like", "best")
role_titles = {"worst": "Worst agreeing",
               "average_like": "Closest to the mean profile",
               "best": "Best agreeing"}


# =============================================================================
# %% helpers
# =============================================================================

def rgba(hex_color, alpha):
    """hex colour -> plotly rgba string."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def hover_template(unit_fmt):
    """Shared hover layout: wavenumber, frequency, value."""
    return ("ν̃ %{x:.2f} cm⁻¹ · ν %{customdata:.0f} GHz<br>"
            f"%{{y:{unit_fmt}}}<extra>%{{fullData.name}}</extra>")


def style_fig(fig, height, hovermode="x unified"):
    """Common plotly layout tweaks for all three figures."""
    fig.update_layout(
        width=fig_width,
        height=height,
        hovermode=hovermode,
        template="plotly_white",
        margin=dict(l=95, r=40, t=120, b=80),
        font=dict(size=12),
    )
    fig.update_xaxes(showline=True, linecolor="black", ticks="inside",
                     showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    fig.update_yaxes(showline=True, linecolor="black", ticks="inside",
                     showgrid=True, gridcolor="rgba(0,0,0,0.08)")


def meta_text(idx, meta, rmsd_mono, rmsd_chan):
    """Three-line profile metadata string for the examples panels."""
    m = meta[idx]
    stamp = np.datetime_as_string(m["time"], unit="m").replace("T", " ")
    return "<br>".join([
        f"<b>{idx} · {stamp}</b>",
        f"lat {m['lat']:.2f}°, lon {m['lon']:.2f}°, "
        f"LOS {m['los']:.2f}°, T_sfc {m['sfc_t']:.1f} K",
        f"BT RMSD {rmsd_mono:.2f} K (mono) / {rmsd_chan:.2f} K (chan)",
    ])


# =============================================================================
# %% figure 1: spectral difference statistics
# =============================================================================

def build_stats_figure(nc):
    """2x2: mean (top) / std (bottom), radiance (left) / BT (right)."""
    fig = make_subplots(
        rows=2, cols=2, shared_xaxes="all",
        horizontal_spacing=0.09, vertical_spacing=0.14,
        subplot_titles=(
            "Δ spectral radiance (A − B), mean", "Δ T<sub>B</sub> (A − B), mean",
            "Δ spectral radiance, std", "Δ T<sub>B</sub>, std"),
    )
    wvn_m = nc["mono_wavenumber"].values
    wvn_c = nc["chan_wavenumber"].values
    ghz_m = nc["mono_frequency_ghz"].values
    ghz_c = nc["chan_frequency_ghz"].values
    units = {"rad": ("W m⁻² Hz⁻¹ sr⁻¹", ".3e"), "bt": ("K", ".3f")}

    std_y_axes = []
    for col, q in enumerate(("rad", "bt"), start=1):
        unit_txt, fmt = units[q]
        qname = "radiance" if q == "rad" else "bt"
        for row, stat in enumerate(("mean", "std"), start=1):
            y_m = nc[f"mono_diff_{stat}_{qname}"].values
            y_c = nc[f"chan_diff_{stat}_{qname}"].values

            if stat == "mean":
                for y_fill, fill_color in (
                        (np.where(np.isfinite(y_m) & (y_m >= 0), y_m, np.nan),
                         rgba(color_a, 0.18)),
                        (np.where(np.isfinite(y_m) & (y_m < 0), y_m, np.nan),
                         rgba(color_b, 0.18))):
                    fig.add_trace(go.Scatter(
                        x=wvn_m, y=y_fill, mode="lines", line=dict(width=0),
                        fill="tozeroy", fillcolor=fill_color,
                        hoverinfo="skip", showlegend=False), row=row, col=col)
            else:
                avg = float(np.nanmean(y_m))
                fig.add_trace(go.Scatter(
                    x=[wvn_m.min(), wvn_m.max()], y=[avg, avg], mode="lines",
                    line=dict(color=color_feature, width=1, dash="dash"),
                    name=f"mean {avg:.2e}" if q == "rad"
                         else f"mean {avg:.2f} K",
                    hoverinfo="skip", showlegend=False), row=row, col=col)

            show = (row == 1 and col == 1)
            fig.add_trace(go.Scatter(
                x=wvn_m, y=y_m, customdata=ghz_m, mode="lines",
                line=dict(color=color_d, width=1.5), name="monochromatic",
                hovertemplate=hover_template(fmt),
                showlegend=show), row=row, col=col)
            fig.add_trace(go.Scatter(
                x=wvn_c, y=y_c, customdata=ghz_c, mode="lines",
                line=dict(color=color_a, width=1.4, shape="hvh"),
                name="IASI channels (scipy)",
                hovertemplate=hover_template(fmt),
                showlegend=show), row=row, col=col)
            if stat == "std":
                std_y_axes.append(fig.data[-1].yaxis)

            fig.update_yaxes(title_text=f"{stat} of Δ / {unit_txt}",
                             row=row, col=col)

    fig.update_xaxes(title_text="Wavenumber / cm⁻¹", row=2, col="all")
    fig.update_xaxes(range=[float(wvn_m.min()), float(wvn_m.max())])
    # one legend click toggles the trace type in all four panels
    fig.update_traces(legendgroup="mono", selector=dict(name="monochromatic"))
    fig.update_traces(legendgroup="chan",
                      selector=dict(name="IASI channels (scipy)"))

    fig.update_layout(updatemenus=[dict(
        type="buttons", direction="left", x=0.0, y=1.10, xanchor="left",
        buttons=[
            dict(label="y linear", method="relayout",
                 args=[{f"{a}.type": "linear" for a in std_y_axes}]),
            dict(label="y log (std panels)", method="relayout",
                 args=[{f"{a}.type": "log" for a in std_y_axes}]),
        ])])
    style_fig(fig, stats_height)
    return fig


# =============================================================================
# %% figure 2: example profiles
# =============================================================================

def build_examples_figure(nc, meta):
    """3x3: worst / average-like / best, radiance / BT / ΔT_B."""
    titles = []
    for role in roles:
        titles += [f"<b>{role_titles[role]}</b>",
                   "brightness temperature",
                   "ΔT<sub>B</sub> vs all-profile mean ± σ"]
    fig = make_subplots(
        rows=3, cols=3, shared_xaxes="all",
        horizontal_spacing=0.07, vertical_spacing=0.11,
        subplot_titles=tuple(titles),
    )
    wvn_m = nc["mono_wavenumber"].values
    wvn_c = nc["chan_wavenumber"].values
    ghz_m = nc["mono_frequency_ghz"].values
    ghz_c = nc["chan_frequency_ghz"].values
    profile_axis = nc["profile"].values
    d_mean = nc["mono_diff_mean_bt"].values
    d_std = nc["mono_diff_std_bt"].values

    for row, role in enumerate(roles, start=1):
        idx = int(nc[f"{role}_profile_idx"].values)
        pos = int(np.where(profile_axis == idx)[0][0])
        rmsd_mono = float(nc["profile_mono_bt_rmsd"].values[pos])
        rmsd_chan = float(nc["profile_chan_bt_rmsd"].values[pos])

        for col, q in ((1, "radiance"), (2, "bt")):
            fmt = ".3e" if q == "radiance" else ".2f"
            unit = "W m⁻² Hz⁻¹ sr⁻¹" if q == "radiance" else "K"
            for side, name, color in (("a", crd.label_a, color_a),
                                      ("b", crd.label_b, color_b)):
                group = "runA" if side == "a" else "runB"
                fig.add_trace(go.Scatter(
                    x=wvn_m, y=nc[f"{role}_mono_run_{side}_{q}"].values,
                    customdata=ghz_m, mode="lines",
                    line=dict(color=color, width=1.2), name=name,
                    showlegend=(row == 1 and col == 1), legendgroup=group,
                    hovertemplate=hover_template(fmt)), row=row, col=col)
                t_mono = fig.data[-1]
                fig.add_trace(go.Scatter(
                    x=wvn_c,
                    y=nc[f"{role}_chan_run_{side}_{q}_chan"].values,
                    customdata=ghz_c, mode="markers",
                    marker=dict(color=color, size=3.5),
                    name=f"{name} (channels)", showlegend=False,
                    legendgroup=group,
                    hovertemplate=hover_template(fmt)), row=row, col=col)
                if q == "radiance":
                    fig.update_yaxes(range=[0, None], row=row, col=col)
                fig.update_yaxes(
                    title_text=f"spectral radiance / {unit}" if q == "radiance"
                               else f"T<sub>B</sub> / {unit}",
                    row=row, col=col)
            # metadata box in the radiance panels
            if col == 1:
                fig.add_annotation(
                    x=0.02, y=0.97,
                    xref=f"{t_mono.xaxis} domain",
                    yref=f"{t_mono.yaxis} domain",
                    text=meta_text(idx, meta, rmsd_mono, rmsd_chan),
                    showarrow=False, align="left",
                    xanchor="left", yanchor="top", font=dict(size=9),
                    bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="grey", borderwidth=1)

        # col 3: ΔT_B against the all-profile mean ± σ band
        fig.add_trace(go.Scatter(
            x=wvn_m, y=d_mean + d_std, mode="lines", line=dict(width=0),
            hoverinfo="skip", showlegend=False), row=row, col=3)
        fig.add_trace(go.Scatter(
            x=wvn_m, y=d_mean - d_std, mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor=rgba(color_d, 0.15), hoverinfo="skip",
            showlegend=(row == 1), name="all-profile mean ± σ"),
            row=row, col=3)
        fig.add_trace(go.Scatter(
            x=wvn_m, y=d_mean, customdata=ghz_m, mode="lines",
            line=dict(color=color_d, width=1, dash="dash"),
            name="all-profile mean", showlegend=(row == 1),
            hovertemplate=hover_template(".2f")), row=row, col=3)
        fig.add_trace(go.Scatter(
            x=wvn_m, y=nc[f"{role}_mono_diff_bt"].values, customdata=ghz_m,
            mode="lines", line=dict(color=color_d, width=1.7),
            name=f"ΔT<sub>B</sub> idx {idx}", showlegend=False,
            hovertemplate=hover_template(".2f")), row=row, col=3)
        fig.add_trace(go.Scatter(
            x=wvn_c, y=nc[f"{role}_chan_diff_bt_chan"].values,
            customdata=ghz_c, mode="markers",
            marker=dict(color=color_a, size=5, symbol="x"),
            name="channels", showlegend=(row == 1),
            hovertemplate=hover_template(".2f")), row=row, col=3)
        fig.update_yaxes(title_text="ΔT<sub>B</sub> (A − B) / K",
                         row=row, col=3)
        fig.update_xaxes(range=[float(wvn_m.min()), float(wvn_m.max())])

    fig.update_xaxes(title_text="Wavenumber / cm⁻¹", row=3, col="all")
    # one legend click toggles the run in all panels
    fig.update_traces(legendgroup="runA", selector=dict(name=crd.label_a))
    fig.update_traces(legendgroup="runB", selector=dict(name=crd.label_b))
    style_fig(fig, examples_height)
    return fig


# =============================================================================
# %% figure 3: per-profile histograms
# =============================================================================

def build_hist_figure(nc, sel):
    """BT RMSD histograms (mono + channel) with marker lines and a slider."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.12,
        subplot_titles=("monochromatic level, 2350–2500 cm⁻¹",
                        "IASI channels level, 345 scipy-convolved"),
    )
    marks = [("best", "best", color_b, 0.96),
             ("average-like", "average_like", color_feature, 0.78),
             ("worst", "worst", color_a, 0.96)]
    profile_axis = nc["profile"].values
    for col, level in enumerate(("mono", "chan"), start=1):
        values = nc[f"profile_{level}_bt_rmsd"].values
        xname = "x" if col == 1 else f"x{col}"
        yname = "y" if col == 1 else f"y{col}"
        fig.add_trace(go.Histogram(
            x=values, nbinsx=60, marker_color=rgba(color_d, 0.6),
            name="profiles", showlegend=False), row=1, col=col)
        for label, sel_key, color, y_frac in marks:
            pos = sel[sel_key]
            v = float(values[pos])
            fig.add_shape(
                type="line", x0=v, x1=v, y0=0, y1=1, yref="paper",
                xref=xname, line=dict(color=color, width=1.2, dash="dash"))
            fig.add_annotation(
                x=v, y=y_frac, yref=f"{yname} domain", xref=xname,
                text=f"{label}: idx {int(profile_axis[pos])}",
                showarrow=False,
                xanchor="left" if label == "best" else "right",
                yanchor="top", font=dict(size=10, color=color))
        fig.add_annotation(
            x=0.98, y=0.92, xref=f"{xname} domain", yref=f"{yname} domain",
            xanchor="right", yanchor="top", showarrow=False,
            text=(f"mean {np.nanmean(values):.2f} K, "
                  f"median {np.nanmedian(values):.2f} K"),
            bgcolor="rgba(255,255,255,0.85)", bordercolor="grey",
            borderwidth=1, font=dict(size=10))
        fig.update_xaxes(title_text="per-profile BT RMSD / K", row=1, col=col)
        fig.update_yaxes(title_text="number of profiles", row=1, col=col)

    fig.update_layout(sliders=[dict(
        active=4, x=0.5, xanchor="center", y=-0.25, len=0.55,
        currentvalue=dict(prefix="bins: ", xanchor="center"),
        steps=[dict(label=str(n), method="restyle", args=[{"nbinsx": n}])
               for n in range(20, 141, 10)])])
    style_fig(fig, hist_height, hovermode="closest")
    return fig


# =============================================================================
# %% page assembly
# =============================================================================

def page_header(nc, sel):
    """Title block with provenance and the profile ranking summary."""
    n_mono = nc["profile_mono_bt_rmsd"].values
    n_chan = nc["profile_chan_bt_rmsd"].values
    rows = "".join(
        f"<tr><td>{role.replace('_', ' ')}</td>"
        f"<td>{int(nc[f'{role}_profile_idx'].values)}</td>"
        f"<td>{nc['profile_mono_bt_rmsd'].values[sel[role]]:.2f} K</td>"
        f"<td>{nc['profile_chan_bt_rmsd'].values[sel[role]]:.2f} K</td></tr>"
        for role in roles)
    return f"""
    <h1>FORUM FMIP — direct run comparison (interactive)</h1>
    <p><b>run A:</b> {nc.attrs['run_a']}<br>
       <b>run B:</b> {nc.attrs['run_b']}<br>
       <b>difference:</b> {nc.attrs['difference']} —
       {nc.attrs['n_common_profiles']} common atmospheres, monochromatic
       {nc.attrs['mono_window_cm']} cm⁻¹ at 0.02 cm⁻¹,
       {nc.attrs['n_common_channels']} common IASI channels
       ({nc.attrs['convolution_tag']} convolution)<br>
       <b>source:</b> {in_file.name} · created {nc.attrs['created_utc']}</p>
    <table>
      <tr class="head">
        <th>profile (ranking by {nc.attrs['ranking_metric']})</th>
        <th>idx</th><th>BT RMSD mono</th><th>BT RMSD channels</th></tr>
      {rows}
      <tr class="foot">
        <td>all profiles</td><td>{int(nc['profile'].size)}</td>
        <td>mean {np.nanmean(n_mono):.2f} / median {np.nanmedian(n_mono):.2f} K</td>
        <td>mean {np.nanmean(n_chan):.2f} / median {np.nanmedian(n_chan):.2f} K</td>
      </tr>
    </table>
    <p class="hint">Every panel supports zoom (drag), pan (shift+drag),
    hover readout (wavenumber, frequency, value) and legend toggling;
    figure 1 has log-scale buttons for the std panels and figure 3 a
    bin-count slider. Double-click resets the view.</p>
    """


# =============================================================================
# %% main
# =============================================================================

def main():
    print("=" * 70)
    print("Interactive HTML companion of the run comparison")
    print("=" * 70)

    if not in_file.exists():
        raise FileNotFoundError(
            f"{in_file} not found — run compare_runs_direct.py first")

    with xr.open_dataset(in_file) as nc:
        sel = {role: int(np.where(
            nc["profile"].values == int(nc[f"{role}_profile_idx"].values))[0][0])
            for role in ("best", "average_like", "worst")}
        meta = crd.load_profile_metadata(np.array(
            [int(nc[f"{role}_profile_idx"].values) for role in
             ("best", "average_like", "worst")]))

        figs = [
            ("1 · Spectral difference statistics", build_stats_figure(nc)),
            ("2 · Example profiles", build_examples_figure(nc, meta)),
            ("3 · Per-profile agreement", build_hist_figure(nc, sel)),
        ]
        header = page_header(nc, sel)

    cfg = dict(displaylogo=False, responsive=True,
               modeBarButtonsToRemove=["lasso2d", "select2d", "autoscale"])
    blocks = []
    for i, (title, fig) in enumerate(figs):
        html = pio.to_html(
            fig, include_plotlyjs=("inline" if i == 0 else False),
            full_html=False, config=cfg)
        blocks.append(f"<h2>{title}</h2>\n{html}")

    page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>run comparison {comparison_tag} (interactive)</title>
<style>
 body {{ font-family: Helvetica, Arial, sans-serif; margin: 2em auto;
         max-width: 1240px; color: #1a1a1a; }}
 h1 {{ font-size: 1.5em; }} h2 {{ margin-top: 2.2em; }}
 table {{ border-collapse: collapse; margin: 0.8em 0; }}
 table td, table th {{ padding: 0.3em 1.6em 0.3em 0; }}
 tr.head {{ border-bottom: 1px solid #999; text-align: left; }}
 tr.foot {{ border-top: 1px solid #999; }}
 p.hint {{ color: #666; }}
</style></head>
<body>
{header}
{"".join(blocks)}
</body></html>"""

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page)
    size_mb = out_html.stat().st_size / 1e6
    print(f"\n  Wrote {out_html} ({size_mb:.1f} MB)")
    print("Done.")
    print("=" * 70)


if __name__ == "__main__":
    main()
