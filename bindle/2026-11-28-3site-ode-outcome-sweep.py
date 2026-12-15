import marimo

__generated_with = "0.23.2"
app = marimo.App(width="full")


@app.cell
def import_std():
    import pathlib

    return (pathlib,)


@app.cell
def import_pkg():
    import marimo as mo
    import matplotlib.colors as mcolors
    import matplotlib.legend_handler as mlegend_handler
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np
    import pandas as pd
    import requests
    import seaborn as sns
    from teeplot import teeplot as tp
    from watermark import watermark

    return (
        mcolors,
        mlegend_handler,
        mlines,
        mo,
        mpatches,
        mticker,
        np,
        pd,
        plt,
        requests,
        sns,
        tp,
        watermark,
    )


@app.cell(hide_code=True)
def do_watermark(mo, watermark):
    mo.md(f"""
    ```Text
    {watermark(
        current_date=True,
        iso8601=True,
        machine=True,
        updated=True,
        python=True,
        iversions=True,
        globals_=globals(),
    )}
    ```
    """)
    return


@app.cell(hide_code=True)
def delimit_data(mo):
    mo.md("""
    ## Data

    Final-state strain prevalences from the 3-site ODE model, swept
    over mutation rate at ten extinction thresholds.
    Each threshold is read here as an effective population size of
    `1 / threshold`.
    Each OSF file holds one threshold: column `x` is the mutation rate
    and `J***(final)` columns give the final prevalence of each 3-site
    strain (some files also carry `TotI(final)`, which is not used).

    | OSF | file | threshold | population size | mutation rates |
    |---|---|---|---|---|
    | https://osf.io/tcdwr | `3site-thresh-5-11-25-26.csv` | `1e-5` | `1e5` | `1e-6`–`1e-1` |
    | https://osf.io/rmwh7 | `3Site-Thresh-000005.csv` | `5e-6` | `2e5` | `5e-6`–`1e-1` |
    | https://osf.io/yn9wf | `3site-Thresh-6-11-26-26.csv` | `1e-6` | `1e6` | `1e-7`–`1e-1` |
    | https://osf.io/en685 | `3Site-Thresh=0000005.csv` | `5e-7` | `2e6` | `1e-7`–`1e-1` |
    | https://osf.io/4suqe | `3site-Thresh-5--11-25-26.Csv` | `1e-7` (see note) | `1e7` | `1e-7`–`1e-1` |
    | https://osf.io/xh2jb | `3site-Threshold-8-11-26-26.Csv` | `1e-8` | `1e8` | `1e-8`–`1e-1` |
    | https://osf.io/ckhv9 | `5Site-Thresh-9.csv` | `1e-9` | `1e9` | `1e-9`–`1e-1` |
    | https://osf.io/4fqxe | `5Site-Thresh-10.txt` (tab-separated) | `1e-10` | `1e10` | `1e-11`–`1e-1` |
    | https://osf.io/nkdhm | `5Site-Thresh-11.csv` | `1e-11` | `1e11` | `1e-12`–`1e-1` |
    | https://osf.io/65c2e | `5Site-Thresh-12.csv` | `1e-12` | `1e12` | `1e-13`–`1e-1` |

    Each file's mutation rates are 80 log-spaced values,
    `np.logspace(start, -1, 80)`, written rounded to 8 decimals.
    For grids reaching below `1e-8`, that rounding collapses the low end
    to `0` and to repeated values, so the exact grid is rebuilt from the
    start rate above (checked to round back to the file's values).

    Site count is taken from the strain column names (`J` plus one
    digit per site), not from file names, which can be wrong.
    All ten files have the eight 3-site strains `J000`-`J111`, so the
    `5Site-Thresh-*` files are 3-site runs despite their names; the
    notebook asserts this on load.
    Their founder-only equilibrium prevalence (`0.031314`) differs
    slightly from the `3site` files' (`0.031307`).

    The `rmwh7` and `en685` file names give the threshold as a decimal
    with the leading point dropped (`000005` = `0.000005`,
    `0000005` = `0.0000005`).
    Consistent with that reading, the mutation rate at which the founder
    strain `000` loses its majority roughly halves relative to the
    whole-decade threshold above each (`3.3e-5` -> `1.5e-5`,
    `3.3e-6` -> `1.6e-6`), and drops tenfold per decade of threshold
    across the `5Site` files (`3.2e-9`, `3.3e-10`, `3.4e-11`,
    `3.3e-12`).

    Note: the `4suqe` file name says threshold 5, but its contents are
    identical to two separately shared `3site-Thresh-7` files
    (`3site-Thresh-7-11-27-26.csv`, and a run with stop time 100,000,
    `3site-Thresh-7-100000stoptime-11-26-26.csv`), so it is treated as
    threshold `1e-7`.

    Strains are lumped by Hamming weight (number of mutated sites):
    `hw0` = `000`; `hw1` = `001`, `010`, `100`; `hw2` = `011`, `101`,
    `110`; `hw3` = `111`.
    The outcome distribution is each class's summed final prevalence,
    plotted unscaled (not normalized to total prevalence).
    """)
    return


@app.cell
def def_fetch(pathlib, pd, requests):
    def fetch_osf(slug, sep=","):
        cache_path = pathlib.Path("/tmp") / slug
        url = f"https://osf.io/{slug}/download"
        if not cache_path.exists():
            print(f"downloading {url} -> {cache_path}")
            resp = requests.get(url, allow_redirects=True, timeout=120)
            resp.raise_for_status()
            cache_path.write_bytes(resp.content)
        else:
            print(f"reusing cached {cache_path}")
        print(f"size: {cache_path.stat().st_size} bytes")
        df = pd.read_csv(cache_path, sep=sep)
        # Strip "(final):<run>" suffixes, e.g., "J011(final):3" -> "J011".
        df.columns = [col.split("(")[0] for col in df.columns]
        return df

    return (fetch_osf,)


@app.cell
def load_data(fetch_osf, np, pd):
    # threshold: (OSF slug, delimiter, log10 of the first mutation rate).
    # Every file's mutation rates are np.logspace(start, -1, 80), written
    # rounded to 8 decimals, which collapses the low end of grids reaching
    # below 1e-8 to 0 and to repeats; rebuild the exact grid instead.
    THRESHOLD_FILES = {
        1e-5: ("tcdwr", ",", -6),
        5e-6: ("rmwh7", ",", np.log10(5e-6)),
        1e-6: ("yn9wf", ",", -7),
        5e-7: ("en685", ",", -7),
        1e-7: ("4suqe", ",", -7),
        1e-8: ("xh2jb", ",", -8),
        1e-9: ("ckhv9", ",", -9),
        1e-10: ("4fqxe", "\t", -11),
        1e-11: ("nkdhm", ",", -12),
        1e-12: ("65c2e", ",", -13),
    }
    _dfs = []
    for _threshold, (_slug, _sep, _start) in THRESHOLD_FILES.items():
        _df = fetch_osf(_slug, sep=_sep)
        _grid = np.logspace(_start, -1, len(_df))
        assert np.array_equal(np.round(_grid, 8), _df["x"].to_numpy()), _slug
        _df["x"] = _grid
        # Site count comes from strain column names (J + one digit per
        # site), not from file names, which can be wrong.
        _strains = [col for col in _df.columns if col[:1] == "J"]
        _site_counts = {len(col) - 1 for col in _strains}
        assert len(_site_counts) == 1, (_slug, _site_counts)
        _n_sites = _site_counts.pop()
        assert len(_strains) == 2**_n_sites, (_slug, len(_strains))
        # This notebook lumps 3-site strains; a 5-site file needs hw0-hw5.
        assert _n_sites == 3, f"{_slug} has {_n_sites}-site strains"
        _df["sites"] = _n_sites
        _df["threshold"] = _threshold
        _df["population size"] = round(1 / _threshold)
        _df["osf"] = _slug
        _df["grid index"] = range(len(_df))
        _dfs.append(_df)
    wide_df = pd.concat(_dfs, ignore_index=True).rename(
        columns={"x": "mutation rate"},
    )
    wide_df
    return (wide_df,)


@app.cell
def lump_hw(np, pd, wide_df):
    HW_ORDER = ["hw0", "hw1", "hw2", "hw3"]
    _strain_cols = [col for col in wide_df.columns if col[:1] == "J"]
    _id_cols = [
        "threshold",
        "population size",
        "osf",
        "grid index",
        "mutation rate",
    ]
    _long = wide_df.melt(
        id_vars=_id_cols,
        value_vars=_strain_cols,
        var_name="strain",
        value_name="prevalence",
    )
    _long["hw"] = "hw" + _long["strain"].str[1:].str.count("1").astype(str)
    assert (_long.groupby(_id_cols).size() == len(_strain_cols)).all()
    hw_df = (
        _long.groupby([*_id_cols, "hw"], sort=False)["prevalence"]
        .sum()
        .reset_index()
    )
    # Normalize by the sum of lumped classes rather than TotI, which is
    # rounded independently in the source files.
    _total = hw_df.groupby(_id_cols, sort=False)["prevalence"].transform("sum")
    hw_df["share"] = hw_df["prevalence"] / _total
    hw_df["hw"] = pd.Categorical(hw_df["hw"], categories=HW_ORDER)
    assert np.allclose(
        hw_df.groupby(_id_cols, sort=False, observed=True)["share"].sum(),
        1.0,
    )
    hw_df
    return HW_ORDER, hw_df


@app.cell(hide_code=True)
def delimit_hold(mo):
    mo.md("""
    ## Held-Constant Conditions

    - **Population-size sweep** holds mutation rate at `10^-3.5` ~
      `3.2e-4`, the geometric midpoint of `1e-6` to `1e-1` (the range
      shared by all whole-decade thresholds, and inside every file's
      sweep).
      Because mutation-rate grids differ between files, each threshold
      uses its own grid point nearest to that midpoint (in log space);
      values actually used are listed below.
      A second population-size sweep holds mutation rate at `1e-5`,
      inside every file's sweep, the same way.
    - **Mutation-rate sweep** holds population size at `1e6`
      (threshold `1e-6`), matching the
      `POP_SIZE=1,000,000` used in the ABM sweeps.
    """)
    return


@app.cell
def pick_held(hw_df, np):
    MID_MUTATION_RATE = 10**-3.5
    LOW_MUTATION_RATE = 10**-5
    MID_POPULATION_SIZE = 10**6

    def hold_mutation_rate(rate):
        # Each threshold's grid point nearest (in log space) to rate.
        rates = hw_df[["threshold", "mutation rate"]].drop_duplicates()
        rates["log distance"] = np.abs(
            np.log10(rates["mutation rate"]) - np.log10(rate),
        )
        held = rates.loc[
            rates.groupby("threshold")["log distance"].idxmin()
        ].reset_index(drop=True)
        sweep = hw_df.merge(
            held[["threshold", "mutation rate"]],
            on=["threshold", "mutation rate"],
        )
        return held, sweep

    held_rates, popsweep_df = hold_mutation_rate(MID_MUTATION_RATE)
    held_low_rates, popsweep_low_df = hold_mutation_rate(LOW_MUTATION_RATE)
    ratesweep_df = hw_df[hw_df["population size"] == MID_POPULATION_SIZE]
    held_rates, held_low_rates
    return (
        LOW_MUTATION_RATE,
        MID_MUTATION_RATE,
        MID_POPULATION_SIZE,
        popsweep_df,
        popsweep_low_df,
        ratesweep_df,
    )


@app.cell(hide_code=True)
def delimit_plot(mo):
    mo.md("""
    ## Renders

    Line styles reuse the strain-dynamics rendering from the ODE
    manuscript-figure notebooks (`2026-09-26-figrender.py`,
    `2026-09-29-manuscript-figures.py`): the same four named colors and
    dash patterns, mapped in order onto Hamming-weight classes (`hw2`
    takes the dotted line with a thin solid underlay, `hw3` the dashed
    line), `1.2` base linewidth, compact `4.6`-inch-wide figures,
    despined axes, and a single-row legend above the axes with its
    title folded in as the first entry.
    """)
    return


@app.cell
def def_plot(
    HW_ORDER,
    mcolors,
    mlegend_handler,
    mlines,
    mticker,
    np,
    pd,
    plt,
    sns,
    tp,
):
    # Same named-color palette and dash patterns as the ODE
    # manuscript-figure notebooks (2026-09-26-figrender.py,
    # 2026-09-29-manuscript-figures.py), mapped in order onto hw classes
    # in place of strains 02, 03, 12, 13.
    PALETTE = dict(
        zip(HW_ORDER, ["#373061", "#3cb371", "#1e90ff", "#ff8671"]),
    )
    DASHES = dict(zip(HW_ORDER, ["", "", (0.8, 2.6), (4, 1.5)]))
    DOTTED_RGB = mcolors.to_rgb(PALETTE["hw2"])

    def style_dotted_class(ax):
        # Widen hw2's dotted line beyond the shared base linewidth so its
        # sparser dots stay legible, and add a thin solid underlay so
        # the trajectory still reads as continuous between dots.
        for line in list(ax.lines):
            if mcolors.to_rgb(line.get_color()) == DOTTED_RGB:
                xdata, ydata = line.get_data()
                ax.plot(
                    xdata,
                    ydata,
                    color=line.get_color(),
                    linewidth=0.6,
                    zorder=line.get_zorder() - 0.1,
                    solid_capstyle="round",
                )
                line.set_linewidth(2.8)

    def add_hw_legend(fig, legend_ax, figheight, legend=None, relayout=False):
        # Fold the "Strain Class" title into the legend's single row as a
        # label-only dummy entry, rather than a separate title line.
        if legend is None:
            legend = legend_ax.get_legend()
        handles = legend.legend_handles
        labels = [t.get_text() for t in legend.get_texts()]
        legend.remove()
        if relayout:
            # Reclaim space a FacetGrid reserved for its side legend.
            fig.tight_layout()
        for i, (handle, label) in enumerate(zip(handles, labels)):
            if label == "hw2":
                # Denser dashes than the plotted line so the short
                # legend key still reads clearly as dotted.
                handle.set_linewidth(2.8)
                handle.set_dashes([0.8, 1.2])
                # Pair with a thin solid proxy so the key matches the
                # plotted line's solid-underlay treatment.
                solid_proxy = mlines.Line2D(
                    [],
                    [],
                    color=handle.get_color(),
                    linewidth=0.6,
                    solid_capstyle="round",
                )
                handles[i] = (solid_proxy, handle)
        dummy = mlines.Line2D([], [], linestyle="none", label="Strain Class")
        fig.legend(
            handles=[dummy, *handles],
            labels=["Strain Class", *labels],
            loc="upper center",
            # Hold the legend a fixed physical distance above the axes,
            # regardless of figure height.
            bbox_to_anchor=(0.5, 1 + 0.23 / figheight),
            ncol=len(labels) + 1,
            frameon=False,
            handlelength=1.8,
            handletextpad=0.6,
            columnspacing=1.2,
            handler_map={tuple: mlegend_handler.HandlerTuple(ndivide=1)},
        )

    def format_population(n):
        # Render a population size as 10^{e}, or m x 10^{e} off-decade.
        exponent = int(np.floor(np.log10(n)))
        mantissa = round(n / 10**exponent)
        if mantissa == 1:
            return f"$10^{{{exponent}}}$"
        return f"${mantissa} \\times 10^{{{exponent}}}$"

    def set_population_axis(ax, sizes):
        # Log x with ticks labeled 10^{e} at whole decades only, so
        # off-decade sizes (e.g., 2 x 10^5) show as markers between ticks.
        lo, hi = np.log10(sizes.min()), np.log10(sizes.max())
        decades = 10.0 ** np.arange(np.ceil(lo), np.floor(hi) + 1)
        # Label at most ~4 decades; tick the rest unlabeled.
        step = int(np.ceil(len(decades) / 4))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xticks(decades)
        ax.set_xticklabels(
            [
                format_population(d) if i % step == 0 else ""
                for i, d in enumerate(decades)
            ],
        )
        ax.set_xlim(10 ** (lo - 0.25), 10 ** (hi + 0.25))

    def draw_prevalence(ax, df, xcol, legend, marker=None):
        # Plot raw points rather than aggregating, since rounded mutation
        # rates repeat at the low end of some grids.
        df = df.sort_values([xcol, "grid index"], kind="stable")
        sns.lineplot(
            data=df,
            x=xcol,
            y="prevalence",
            estimator=None,
            sort=False,
            hue="hw",
            hue_order=HW_ORDER,
            style="hw",
            style_order=HW_ORDER,
            dashes=DASHES,
            palette=PALETTE,
            linewidth=1.2,
            marker=marker,
            markeredgecolor="none",
            markersize=4,
            legend=legend,
            ax=ax,
        )
        ax.set_xscale("log")
        # Few enough major ticks that labels stay legible over 13 decades.
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=8))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=3))
        ax.set_ylabel("Total\nPrevalence")
        style_dotted_class(ax)

    def plot_popsweep(df, mutation_rate, pathlib_stem):
        figheight = 2.2
        with tp.teed(
            plt.subplots,
            figsize=(4.6, figheight),
            teeplot_outattrs={
                "a": "hw-outcome-popsweep",
                "mutation-rate": f"{mutation_rate:.1e}",
            },
            teeplot_show=True,
            teeplot_subdir=pathlib_stem,
        ) as (fig, ax):
            draw_prevalence(ax, df, "population size", legend=True, marker="o")
            set_population_axis(ax, df["population size"])
            ax.set_xlabel("Population Size (1 / Threshold)")
            sns.despine(fig=fig)
            fig.tight_layout()
            add_hw_legend(fig, ax, figheight)
        return fig

    def plot_ratesweep(df, population_size, pathlib_stem):
        figheight = 2.2
        with tp.teed(
            plt.subplots,
            figsize=(4.6, figheight),
            teeplot_outattrs={
                "a": "hw-outcome-ratesweep",
                "population-size": f"1e{int(np.log10(population_size))}",
            },
            teeplot_show=True,
            teeplot_subdir=pathlib_stem,
        ) as (fig, ax):
            draw_prevalence(ax, df, "mutation rate", legend=True)
            ax.set_xlim(df["mutation rate"].min(), df["mutation rate"].max())
            ax.set_xlabel("Mutation Rate")
            sns.despine(fig=fig)
            fig.tight_layout()
            add_hw_legend(fig, ax, figheight)
        return fig

    def plot_ratesweep_panels(df, pathlib_stem):
        # One prevalence-vs-rate panel per population size, sharing axes.
        sizes = sorted(df["population size"].unique())
        nrows = len(sizes)
        figheight = 1.3 * nrows
        with tp.teed(
            plt.subplots,
            nrows=nrows,
            ncols=1,
            sharex=True,
            sharey=True,
            squeeze=False,
            figsize=(4.6, figheight),
            teeplot_outattrs={"a": "hw-outcome-ratesweep-by-popsize"},
            teeplot_show=True,
            teeplot_subdir=pathlib_stem,
        ) as (fig, axes_grid):
            axes = axes_grid.flatten()
            for i, (ax, size) in enumerate(zip(axes, sizes)):
                draw_prevalence(
                    ax,
                    df[df["population size"] == size],
                    "mutation rate",
                    legend=(i == 0),
                )
                ax.set_xlim(
                    df["mutation rate"].min(), df["mutation rate"].max()
                )
                ax.set_ylabel("")
                ax.set_xlabel("")
                ax.text(
                    1.02,
                    0.5,
                    f"N = {format_population(size)}",
                    transform=ax.transAxes,
                    va="center",
                    ha="left",
                )
            # Shared y: set limits from all panels' data, not just the
            # first panel's autoscale.
            axes[0].set_ylim(0, 1.05 * df["prevalence"].max())
            fig.supylabel("Total Prevalence", fontsize="medium")
            axes[-1].set_xlabel("Mutation Rate")
            sns.despine(fig=fig)
            fig.tight_layout(h_pad=0.4)
            add_hw_legend(fig, axes[0], figheight)
        return fig

    def plot_popsweep_panels(df, rate_exponents, pathlib_stem, col_wrap=4):
        # One prevalence-vs-population-size panel per mutation rate,
        # wrapped into a grid sharing axes. Each population size
        # contributes its grid point nearest to the target rate, if one
        # lies within 0.08 decades (about half the coarsest grid spacing,
        # 12/79 ~ 0.15 decades for the 1e-13 to 1e-1 grid).
        log_rate = np.log10(df["mutation rate"])
        col_order = []
        panel_dfs = []
        for exponent in rate_exponents:
            distance = (log_rate - exponent).abs()
            near = df[distance <= 0.08].assign(
                distance=distance[distance <= 0.08],
            )
            nearest = near.loc[
                near.groupby(["population size", "hw"], observed=True)[
                    "distance"
                ].idxmin()
            ]
            label = f"$\\mu = 10^{{{exponent:g}}}$"
            col_order.append(label)
            panel_dfs.append(nearest.assign(panel=label))
        panel_df = pd.concat(panel_dfs, ignore_index=True).sort_values(
            ["panel", "population size"],
        )
        with tp.teed(
            sns.relplot,
            data=panel_df,
            x="population size",
            y="prevalence",
            kind="line",
            col="panel",
            col_order=col_order,
            col_wrap=col_wrap,
            hue="hw",
            hue_order=HW_ORDER,
            style="hw",
            style_order=HW_ORDER,
            dashes=DASHES,
            palette=PALETTE,
            linewidth=1.2,
            marker="o",
            markeredgecolor="none",
            markersize=4,
            estimator=None,
            height=1.5,
            aspect=1.2,
            facet_kws={"sharex": True, "sharey": True},
            teeplot_outattrs={"a": "hw-outcome-popsweep-by-mutation-rate"},
            teeplot_show=True,
            teeplot_subdir=pathlib_stem,
        ) as g:
            g.set_titles("{col_name}")
            g.set_axis_labels("Population Size", "Total\nPrevalence")
            for ax in g.axes.flat:
                ax.set_xscale("log")
                set_population_axis(ax, df["population size"])
                ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=3))
                style_dotted_class(ax)
            g.axes.flat[0].set_ylim(0, 1.05 * df["prevalence"].max())
            sns.despine(fig=g.figure)
            add_hw_legend(
                g.figure,
                None,
                g.figure.get_figheight(),
                legend=g.legend,
                relayout=True,
            )
        return g

    return (
        PALETTE,
        format_population,
        plot_popsweep,
        plot_popsweep_panels,
        plot_ratesweep,
        plot_ratesweep_panels,
        set_population_axis,
    )


@app.cell(hide_code=True)
def delimit_popsweep(mo):
    mo.md("""
    ### Sweep Population Size, Hold Mutation Rate
    """)
    return


@app.cell
def render_popsweep(MID_MUTATION_RATE, pathlib, plot_popsweep, popsweep_df):
    plot_popsweep(popsweep_df, MID_MUTATION_RATE, pathlib.Path(__file__).stem)
    return


@app.cell(hide_code=True)
def delimit_popsweep_low(mo):
    mo.md("""
    Same sweep, holding mutation rate at `1e-5` instead.
    """)
    return


@app.cell
def render_popsweep_low(
    LOW_MUTATION_RATE,
    pathlib,
    plot_popsweep,
    popsweep_low_df,
):
    plot_popsweep(
        popsweep_low_df, LOW_MUTATION_RATE, pathlib.Path(__file__).stem
    )
    return


@app.cell(hide_code=True)
def delimit_popsweep_panels(mo):
    mo.md("""
    ### Supplementary: Population-Size Sweep at Every Mutation Rate

    One panel per mutation rate, at half-decade steps from `1e-6` to
    `1e-1`, wrapped into a grid four panels wide.
    Lower rates are dropped: only the larger population sizes' sweeps
    reach below `1e-6`.
    Population size `2e5` (threshold `5e-6`) was swept only from
    `5e-6` up, so it is absent from the `1e-6` and `10^-5.5` panels.
    Each population size uses its grid point nearest to the panel's
    rate, if within 0.08 decades (about half the coarsest grid's
    spacing).
    """)
    return


@app.cell
def render_popsweep_panels(hw_df, np, pathlib, plot_popsweep_panels):
    plot_popsweep_panels(
        hw_df,
        np.arange(-6, -0.75, 0.5),
        pathlib.Path(__file__).stem,
    )
    return


@app.cell(hide_code=True)
def delimit_ratesweep(mo):
    mo.md("""
    ### Sweep Mutation Rate, Hold Population Size
    """)
    return


@app.cell
def render_ratesweep(
    MID_POPULATION_SIZE,
    pathlib,
    plot_ratesweep,
    ratesweep_df,
):
    plot_ratesweep(
        ratesweep_df,
        MID_POPULATION_SIZE,
        pathlib.Path(__file__).stem,
    )
    return


@app.cell(hide_code=True)
def delimit_panels(mo):
    mo.md("""
    ### Supplementary: Mutation-Rate Sweep at Every Population Size
    """)
    return


@app.cell
def render_panels(hw_df, pathlib, plot_ratesweep_panels):
    plot_ratesweep_panels(hw_df, pathlib.Path(__file__).stem)
    return


@app.cell(hide_code=True)
def delimit_stack(mo):
    mo.md("""
    ## Per-Strain Stackplots

    Every line plot above, redrawn as stacked areas of each strain's
    final prevalence, so the stack's top is total prevalence: both
    population-size sweeps (mutation rate `10^-3.5` and `1e-5`), the
    population-size trellis, the mutation-rate sweep at population size
    `1e6` (plus `1e5`), and the mutation-rate sweep at every population
    size.
    Strains within a Hamming-weight class share that class's hue in
    different shades, and complementary strains (e.g., `001` and `110`)
    take the same shade: `001`/`110` darkest, `010`/`101` mid,
    `100`/`011` lightest.
    Each grid point is drawn as a flat step reaching halfway (on the log
    scale) to its neighbors, so strain boundaries are vertical rather than
    diagonals interpolated between points.
    """)
    return


@app.cell
def def_stackplot(
    HW_ORDER,
    MID_POPULATION_SIZE,
    PALETTE,
    format_population,
    mcolors,
    mpatches,
    mticker,
    np,
    plt,
    popsweep_df,
    popsweep_low_df,
    set_population_axis,
    sns,
    tp,
    wide_df,
):
    def complement(strain):
        return strain.translate(str.maketrans("01", "10"))

    def canonical(strain):
        # The lower-weight member of a strain's complement pair (000 for
        # 000/111, 001 for 001/110, ...), so complements sort and shade
        # alike: 001 & 110 darkest, 010 & 101 mid, 100 & 011 lightest.
        n_ones = strain.count("1")
        return strain if 2 * n_ones <= len(strain) else complement(strain)

    STRAIN_ORDER = sorted(
        (col[1:] for col in wide_df.columns if col[:1] == "J"),
        key=lambda st: (st.count("1"), canonical(st)),
    )

    def shades(color, n):
        # n shades of color, from darkened to lightened, by mixing
        # toward black or white.
        rgb = np.array(mcolors.to_rgb(color))
        if n == 1:
            return [tuple(rgb)]
        out = []
        for t in np.linspace(-0.18, 0.22, n):
            target = np.zeros(3) if t < 0 else np.ones(3)
            out.append(tuple(rgb + abs(t) * (target - rgb)))
        return out

    STRAIN_COLORS = {}
    for _hw in HW_ORDER:
        _members = [st for st in STRAIN_ORDER if f"hw{st.count('1')}" == _hw]
        STRAIN_COLORS.update(
            zip(_members, shades(PALETTE[_hw], len(_members)))
        )

    def draw_strain_stack(ax, df, xcol):
        # Draw each grid point as a flat step spanning to the
        # log-midpoints of its neighbors, so boundaries between strains
        # are vertical instead of interpolated diagonals.
        df = df.sort_values([xcol, "grid index"], kind="stable")
        logx = np.log10(df[xcol].to_numpy())
        edges = 10 ** np.concatenate(
            [[logx[0]], (logx[:-1] + logx[1:]) / 2, [logx[-1]]]
        )
        step_x = np.column_stack([edges[:-1], edges[1:]]).ravel()
        ax.stackplot(
            step_x,
            *[np.repeat(df[f"J{st}"].to_numpy(), 2) for st in STRAIN_ORDER],
            colors=[STRAIN_COLORS[st] for st in STRAIN_ORDER],
            edgecolor="white",
            linewidth=0.3,
        )
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=3))

    def stack_top(df):
        # Largest total prevalence, for shared y limits across panels.
        return df[[f"J{st}" for st in STRAIN_ORDER]].sum(axis=1).max()

    def add_strain_legend(fig, x=1.0):
        handles = [
            mpatches.Patch(
                facecolor=STRAIN_COLORS[st],
                edgecolor="white",
                label=f"{st} (hw{st.count('1')})",
            )
            for st in STRAIN_ORDER
        ]
        fig.legend(
            handles=handles,
            title="Strain",
            loc="center left",
            bbox_to_anchor=(x, 0.5),
            frameon=False,
            handlelength=1.4,
            handletextpad=0.6,
        )

    def plot_strain_stack(df, xcol, xlabel, outattrs, pathlib_stem):
        figheight = 2.2
        with tp.teed(
            plt.subplots,
            figsize=(4.6, figheight),
            teeplot_outattrs=outattrs,
            teeplot_show=True,
            teeplot_subdir=pathlib_stem,
        ) as (fig, ax):
            draw_strain_stack(ax, df, xcol)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Total\nPrevalence")
            sns.despine(fig=fig)
            fig.tight_layout()
            add_strain_legend(fig)
        return fig

    def plot_strain_stack_ratesweep_panels(df, pathlib_stem):
        # One stack-vs-rate panel per population size, sharing axes.
        sizes = sorted(df["population size"].unique())
        nrows = len(sizes)
        figheight = 1.3 * nrows
        with tp.teed(
            plt.subplots,
            nrows=nrows,
            ncols=1,
            sharex=True,
            sharey=True,
            squeeze=False,
            figsize=(4.6, figheight),
            teeplot_outattrs={"a": "strain-stack-ratesweep-by-popsize"},
            teeplot_show=True,
            teeplot_subdir=pathlib_stem,
        ) as (fig, axes_grid):
            axes = axes_grid.flatten()
            for ax, size in zip(axes, sizes):
                draw_strain_stack(
                    ax, df[df["population size"] == size], "mutation rate"
                )
                ax.text(
                    1.02,
                    0.5,
                    f"N = {format_population(size)}",
                    transform=ax.transAxes,
                    va="center",
                    ha="left",
                )
            axes[0].set_xlim(
                df["mutation rate"].min(), df["mutation rate"].max()
            )
            axes[0].set_ylim(0, 1.05 * stack_top(df))
            fig.supylabel("Total Prevalence", fontsize="medium")
            axes[-1].set_xlabel("Mutation Rate")
            sns.despine(fig=fig)
            fig.tight_layout(h_pad=0.4)
            fig.subplots_adjust(right=0.8)
            add_strain_legend(fig)
        return fig

    def plot_strain_stack_popsweep_panels(
        df, rate_exponents, pathlib_stem, col_wrap=4
    ):
        # One stack-vs-population-size panel per mutation rate, wrapped
        # into a grid; each population size contributes its grid point
        # nearest to the panel's rate, if within 0.08 decades (as for
        # the line-plot trellis).
        log_rate = np.log10(df["mutation rate"])
        panels = []
        for exponent in rate_exponents:
            distance = (log_rate - exponent).abs()
            near = df[distance <= 0.08].assign(
                distance=distance[distance <= 0.08],
            )
            nearest = near.loc[
                near.groupby("population size")["distance"].idxmin()
            ]
            panels.append((exponent, nearest))
        ncols = col_wrap
        nrows = int(np.ceil(len(panels) / ncols))
        with tp.teed(
            plt.subplots,
            nrows=nrows,
            ncols=ncols,
            sharex=True,
            sharey=True,
            squeeze=False,
            figsize=(1.8 * ncols, 1.5 * nrows),
            teeplot_outattrs={"a": "strain-stack-popsweep-by-mutation-rate"},
            teeplot_show=True,
            teeplot_subdir=pathlib_stem,
        ) as (fig, axes_grid):
            axes = axes_grid.flatten()
            for ax, (exponent, panel_df) in zip(axes, panels):
                draw_strain_stack(ax, panel_df, "population size")
                ax.set_title(f"$\\mu = 10^{{{exponent:g}}}$")
            for ax in axes[len(panels) :]:
                ax.set_visible(False)
            # Bottom panel of each column carries the x tick labels,
            # including columns whose bottom cell is hidden.
            for col in range(ncols):
                last = max(i for i in range(col, len(panels), ncols))
                axes[last].xaxis.set_tick_params(labelbottom=True)
                axes[last].set_xlabel("Population Size")
            sizes = df["population size"]
            set_population_axis(axes[0], sizes)
            axes[0].set_xlim(sizes.min(), sizes.max())
            axes[0].set_ylim(0, 1.05 * stack_top(df))
            for row in range(nrows):
                axes[row * ncols].set_ylabel("Total\nPrevalence")
            sns.despine(fig=fig)
            # Reserve a right-hand margin for the legend.
            fig.tight_layout(rect=(0, 0, 0.84, 1))
            add_strain_legend(fig, x=0.85)
        return fig

    # Strain-level rows for the held conditions.
    def held_rows(held_df):
        out = wide_df.merge(
            held_df[["threshold", "mutation rate"]].drop_duplicates(),
            on=["threshold", "mutation rate"],
        )
        assert out["threshold"].is_unique
        return out

    stack_ratesweep_df = wide_df[
        wide_df["population size"] == MID_POPULATION_SIZE
    ]
    stack_popsweep_df = held_rows(popsweep_low_df)
    stack_popsweep_mid_df = held_rows(popsweep_df)
    return (
        plot_strain_stack,
        plot_strain_stack_popsweep_panels,
        plot_strain_stack_ratesweep_panels,
        stack_popsweep_df,
        stack_popsweep_mid_df,
        stack_ratesweep_df,
    )


@app.cell
def render_stack_popsweep_mid(
    MID_MUTATION_RATE,
    pathlib,
    plot_strain_stack,
    stack_popsweep_mid_df,
):
    plot_strain_stack(
        stack_popsweep_mid_df,
        "population size",
        "Population Size (1 / Threshold)",
        {
            "a": "strain-stack-popsweep",
            "mutation-rate": f"{MID_MUTATION_RATE:.1e}",
        },
        pathlib.Path(__file__).stem,
    )
    return


@app.cell
def render_stack_popsweep(
    LOW_MUTATION_RATE,
    pathlib,
    plot_strain_stack,
    stack_popsweep_df,
):
    plot_strain_stack(
        stack_popsweep_df,
        "population size",
        "Population Size (1 / Threshold)",
        {
            "a": "strain-stack-popsweep",
            "mutation-rate": f"{LOW_MUTATION_RATE:.1e}",
        },
        pathlib.Path(__file__).stem,
    )
    return


@app.cell
def render_stack_popsweep_panels(
    np,
    pathlib,
    plot_strain_stack_popsweep_panels,
    wide_df,
):
    plot_strain_stack_popsweep_panels(
        wide_df,
        np.arange(-6, -0.75, 0.5),
        pathlib.Path(__file__).stem,
    )
    return


@app.cell
def render_stack_ratesweep(
    MID_POPULATION_SIZE,
    np,
    pathlib,
    plot_strain_stack,
    stack_ratesweep_df,
):
    plot_strain_stack(
        stack_ratesweep_df,
        "mutation rate",
        "Mutation Rate",
        {
            "a": "strain-stack-ratesweep",
            "population-size": f"1e{int(np.log10(MID_POPULATION_SIZE))}",
        },
        pathlib.Path(__file__).stem,
    )
    return


@app.cell
def render_stack_ratesweep_small(np, pathlib, plot_strain_stack, wide_df):
    # Same mutation-rate stackplot at the smallest population size.
    _size = 10**5
    plot_strain_stack(
        wide_df[wide_df["population size"] == _size],
        "mutation rate",
        "Mutation Rate",
        {
            "a": "strain-stack-ratesweep",
            "population-size": f"1e{int(np.log10(_size))}",
        },
        pathlib.Path(__file__).stem,
    )
    return


@app.cell
def render_stack_ratesweep_panels(
    pathlib,
    plot_strain_stack_ratesweep_panels,
    wide_df,
):
    plot_strain_stack_ratesweep_panels(wide_df, pathlib.Path(__file__).stem)
    return


if __name__ == "__main__":
    app.run()
