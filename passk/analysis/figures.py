"""The paper's figures, generated from raw (n, c).

Every figure here answers one question the prose cannot answer on its own, and each is
built from the tested analysis primitives (`surface`, `power`, `prereg`, `curves`,
`trajectory`) rather than from a private reimplementation of pass@k. Two rules are
structural rather than stylistic and are enforced at the point of plotting:

- **Recompute from raw `(n, c)`.** The surface parquets carry materialized `pass@k`
  columns; nothing here reads them (ADR-0011). A figure must not depend on which k
  columns happened to exist when the surface was written.
- **Never plot pass@k at k == n.** There it degenerates to the coverage indicator
  `1{c > 0}` -- a count with zero variance reduction. `_check_ks` raises rather than
  letting a degenerate point onto an axis. Where docs/STATUS.md quotes a k == n number
  the caption states it in text instead of drawing it.

Every comparison is paired on problem_id (the caller passes row-aligned matrices from
`surface.load_counts` + `surface.assert_paired`), and every difference is drawn with a
bootstrap interval. A difference without an interval is not a result.

The figures, in the order the paper makes the argument:

  1. `fig_format_confound`   -- a prompt string moves the base model +24 pp of pass@1
                                and the RL model -1 pp. The paper's hard positive result.
  2. `fig_crossing`          -- base vs RL across k: where the curves cross, and how
                                little the crossing licenses.
  3. `fig_benchmark_power`   -- MATH-500 is structurally unable to answer the coverage
                                question; IMO-AnswerBench is not.
  4. `fig_temperature`       -- base and RL want different decoding settings, replicated.
  5. `fig_trajectory`        -- when during training coverage turns over. Renders from
                                `trajectory.delta_rows` output; placeholder until the
                                in-flight checkpoint sweep lands.

Style is the dataviz house method: categorical hues assigned in fixed slot order for
identity (base vs RL), a single-hue ordinal ramp for ordered scales (temperature, k),
de-emphasis grey plus one accent for emphasis compositions, hairline recessive chrome,
and secondary encoding (dash pattern, marker shape, direct labels) on every colour
distinction so the figures survive greyscale printing. The palette is validated, not
eyeballed -- see `paper/figures/README.md` for the validator invocations and results.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from passk.analysis.curves import crossing_location
from passk.analysis.power import MIN_DISCORDANT_FOR_SIG, benchmark_power, saturation_curve
from passk.analysis.surface import TEMPS, exact_mcnemar, pass_at_k, paired_bootstrap
from passk.analysis.trajectory import turnover_step

# --------------------------------------------------------------------------------------
# Palette. Categorical slots 1-2 carry identity (base vs RL); the blue ramp carries
# ordered scales; grey is the de-emphasis token. Validated with the dataviz validator
# against a white page surface: categorical pair PASS on all six checks (worst adjacent
# CVD dE 24.7, normal-vision dE 33.6, both >= 3:1 contrast); the ordinal ramp PASS on
# monotone lightness, adjacent dL, light-end contrast 2.11:1 and single hue.
# --------------------------------------------------------------------------------------
BASE_HUE = "#2a78d6"     # categorical slot 1 -- the base model, everywhere
RL_HUE = "#eb6834"       # categorical slot 2 -- the RL model, everywhere
ACCENT = "#eb6834"       # emphasis accent (same slot 2; never used beside RL_HUE)
RAMP = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")  # blue 250/400/550/700, ordinal
DEEMPH = "#e1e0d9"       # de-emphasis fill (the "nothing is happening here" token)

SURFACE = "#ffffff"      # the page; figures sit on paper, not on a card
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

# IEEEtran geometry, so a figure is included at its natural size and the point sizes
# below are the point sizes on the page. Never let LaTeX rescale a figure.
COL_W = 3.487            # \columnwidth
TEXT_W = 7.16            # \textwidth (figure*)

RC = {
    "pdf.fonttype": 42,          # embed TrueType, not Type 3 -- several venues reject Type 3
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "serif",
    # Match the IEEEtran body face. The fallbacks are ordered by how close they sit to
    # Times; DejaVu Serif is the always-present last resort so CI can still render.
    "font.serif": ["Times New Roman", "Nimbus Roman", "STIX Two Text", "STIXGeneral",
                   "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.transparent": False,
    "axes.edgecolor": BASELINE,
    "axes.linewidth": 0.5,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titlepad": 4.0,
    "text.color": INK,
    "xtick.color": BASELINE,
    "ytick.color": BASELINE,
    "xtick.labelcolor": SECONDARY,
    "ytick.labelcolor": SECONDARY,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",           # never dashed: a dashed grid reads as a threshold
    "axes.grid": False,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.columnspacing": 1.2,
    "legend.borderpad": 0.0,
    "lines.linewidth": 1.1,
    "lines.solid_capstyle": "round",
    "lines.dash_capstyle": "round",
    "patch.linewidth": 0.0,
}

# Dash pattern and marker shape are the greyscale channel. The base arm owns the only
# solid line with a round marker; every RL line is dashed with a non-round marker, so an
# arm is identifiable with the colour thrown away (which is what a photocopy does).
BASE_DASH, BASE_MARKER = (), "o"
RL_DASHES = ((3.2, 1.4), (1.2, 1.2), (5.0, 1.4, 1.0, 1.4))
RL_MARKERS = ("s", "^", "D")


def _temp_label(t: float) -> str:
    """Temperatures are printed to one decimal so T=1.0 does not render as T=1."""
    return f"{t:.1f}"


def min_attainable_p(n_discordant: int) -> float:
    """The smallest two-sided exact-test p a comparison with this many discordant pairs COULD reach.

    This is the structural power quantity: the discordant TOTAL, evaluated at the all-one-way
    split, `2 * 0.5**n_d`. It answers "could this benchmark have produced a significant result at
    all", which is a property of the benchmark and the sample budget, not of the outcome.

    It deliberately does NOT read the verdict off `power.benchmark_power`: the figure computes the
    quantity from the value so that a reader checking the panel checks arithmetic, not a name.
    `power.py` used to test `max(lost, gained) >= 6` -- conditioning on the OBSERVED split to decide
    whether the test could have detected anything, which is circular as a power statement and
    reported "unattainable" for MATH-500 pooled, a comparison holding exactly the six discordant
    pairs significance requires (docs/results-audit.md D14). That is fixed;
    `power.min_attainable_p` now agrees with this function everywhere.
    """
    if n_discordant <= 0:
        return 1.0
    return min(1.0, 2.0 * 0.5 ** n_discordant)


def _label_ink(fill_hex: str) -> str:
    """Ink or surface for a label set INSIDE a filled mark, picked by the fill's luminance.

    A label on a colour fill is the one place text may leave the ink tokens; it has to,
    or a light ramp step swallows white text.
    """
    r, g, b = (int(fill_hex[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return INK if (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]) > 0.32 else SURFACE


def _plt():
    """Import pyplot lazily and under a non-interactive backend.

    `passk.analysis` is imported by the test suite and by CPU-only jobs that have no
    display and, in some images, no matplotlib at all. Keeping the import inside the
    figure functions means `import passk.analysis.figures` never fails for a caller that
    only wanted `placeholder_trajectory_rows`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _check_ks(ks, n: int):
    """Reject a k-grid that touches k == n before it reaches an axis.

    pass@n is the coverage indicator 1{c > 0}: no variance reduction, no estimate. It is
    fine as a count in prose and never fine as a plotted point (docs/STATUS.md). Returns
    the grid sorted.
    """
    ks = sorted(ks)
    bad = [k for k in ks if k >= n]
    if bad:
        raise ValueError(f"k values {bad} reach the sampling budget n={n}; pass@n degenerates "
                         "to the coverage indicator and must not be plotted")
    return ks


def _mean_ci(values, reps: int, seed: int):
    """Percentile bootstrap interval for a mean over problems.

    Delegates to `surface.paired_bootstrap`, which is exactly this routine. Calling it
    with a fixed `seed` for both arms of a comparison makes the two arms share their
    resample indices, so the marginal bands are drawn off a common problem resample
    rather than off two independent ones.
    """
    return paired_bootstrap(np.asarray(values, dtype=float), reps=reps, seed=seed)


def _delta_curve(a_c, b_c, n: int, ks, reps: int, seed: int):
    """Paired (b - a) pass@k difference in percentage points at every k, with its CI.

    a_c, b_c: per-problem correct-counts, row-aligned on problem_id. Returns
    (mean, lo, hi) arrays over `ks`. This is the only difference routine in the module;
    every delta drawn anywhere below comes through it, so every delta carries an interval.
    """
    a_c, b_c = np.asarray(a_c, dtype=float), np.asarray(b_c, dtype=float)
    if len(a_c) != len(b_c):
        raise ValueError("arms must be paired on problem_id; got different lengths")
    m, lo, hi = [], [], []
    for k in ks:
        d = (pass_at_k(b_c, n, k) - pass_at_k(a_c, n, k)) * 100.0
        mu, l, h = paired_bootstrap(d, reps=reps, seed=seed)
        m.append(mu)
        lo.append(l)
        hi.append(h)
    return np.array(m), np.array(lo), np.array(hi)


def _panel(ax, letter: str, title: str):
    """Panel letter plus a sentence-case title that states what the panel shows."""
    ax.set_title(f"({letter})  {title}", color=INK, loc="left")


def _log2_axis(ax, ks):
    """A log2 k-axis labelled with the k values actually sampled, not with powers."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ks))
    ax.set_xticklabels([str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlim(min(ks) * 0.85, max(ks) * 1.18)


def _zero_rule(ax):
    """The reference line a difference is read against. Hairline, solid, recessive."""
    ax.axhline(0.0, color=BASELINE, lw=0.6, zorder=1)


def _grid_y(ax):
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)


def _band(ax, x, lo, hi, color, alpha=0.13):
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0, zorder=2)


def _end_label(ax, x, y, text, color, dx=1.10, va="center", ha="left"):
    """A direct label riding the end of a line. Text wears ink, never the series hue."""
    ax.annotate(text, xy=(x, y), xytext=(x * dx, y), textcoords="data",
                color=INK, va=va, ha=ha, fontsize=7, annotation_clip=False)


def _dot_ring(ax, x, y, color, size=16, zorder=6):
    """A marker with a 2px surface ring, so it stays legible where marks overlap."""
    ax.scatter(x, y, s=size, color=color, zorder=zorder, edgecolors=SURFACE, linewidths=0.9)


# ======================================================================================
# Figure 1 -- the prompt-format confound
# ======================================================================================

def fig_format_confound(fmt_counts, n: int, ks=(1, 2, 4, 8, 16, 32, 64, 128),
                        matched_temp: float = 0.6, reps: int = 4000, seed: int = 0):
    """Does the headline RL gain measure capability, or does it measure a prompt string?

    Both arms were evaluated in the format the RL model was trained on. The base model was
    not trained on it either, and it responds enormously to being told to emit \\boxed{},
    which the scorer requires -- so a protocol chosen to be fair to the RL model silently
    handicaps the base. This figure is the paper's hard positive result: the same prompt
    string is worth +24 pp of pass@1 to the base model and about -1 pp to the RL model.

    fmt_counts: {(model, format): problem_id x temperature matrix of raw c}, with model in
        {"base", "rl"} and format in {"abel", "bare", "boxed"}, all row-aligned.

    Panel (a) is the correction itself, drawn as part-to-whole: the reported RL-minus-base
    gain split into the part that survives giving each arm its own best format and the part
    that does not. Panel (b) is the asymmetry -- the SAME boxed-minus-abel contrast applied
    to both arms, which is the apples-to-apples version of the effect (docs/STATUS.md quotes
    bare-minus-abel for the RL arm; both are reported in the caption). Panel (c) shows why
    the large-k conclusions survive it: the effect is a pass@1 effect and is gone by k = 32.
    """
    plt = _plt()
    ks = _check_ks(ks, n)
    formats = ("abel", "bare", "boxed")

    def env(model, fmt, k):
        """Max over temperature of mean pass@k -- the best-temperature envelope."""
        mat = fmt_counts[(model, fmt)]
        return max(pass_at_k(mat[t].values, n, k).mean() for t in TEMPS)

    fixed = np.array([(env("rl", "abel", k) - env("base", "abel", k)) * 100 for k in ks])
    best = np.array([(max(env("rl", f, k) for f in formats)
                      - max(env("base", f, k) for f in formats)) * 100 for k in ks])

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.32), layout="constrained")
        ax_a, ax_b, ax_c = axes

        # (a) the reported gain, split into what survives and what does not --------------
        # A stacked column rather than two lines: the quantity the reader has to take away
        # is a ratio (how much of the bar is real), and part-to-whole is the form for that.
        # Mono-hue on purpose -- these are two components of one number, not two entities,
        # so neither may wear the base/RL slots that panels (b) and (c) use.
        _grid_y(ax_a)
        _zero_rule(ax_a)
        xs = np.arange(len(ks), dtype=float)
        artifact = fixed - best
        ax_a.bar(xs, best, width=0.62, color=RAMP[3], zorder=3, edgecolor=SURFACE,
                 linewidth=0.9)
        ax_a.bar(xs, artifact, bottom=best, width=0.62, color=RAMP[0], zorder=3,
                 edgecolor=SURFACE, linewidth=0.9)
        # Above each column: the share of the reported gain that the prompt string bought.
        # That share is the quantity the panel exists to deliver, and putting it on the cap
        # keeps every label outside its mark -- these bars are far too narrow to hold text.
        for x, f_, a_ in zip(xs, fixed, artifact):
            if f_ > 0.5:
                ax_a.annotate(f"{a_ / f_ * 100:.0f}%", xy=(x, f_), xytext=(0, 2.5),
                              textcoords="offset points", color=SECONDARY, fontsize=6.0,
                              ha="center")
        # One callout, keyed by naming its k, so it needs no leader line to cross the bars.
        ax_a.annotate(f"$k=1$:  ${fixed[0]:+.2f} \\rightarrow {best[0]:+.2f}$\n"
                      "once each arm gets\nits own best format",
                      xy=(len(ks) - 0.55, fixed[0] * 0.97), color=INK, fontsize=7,
                      va="top", ha="right")
        ax_a.set_xticks(xs)
        ax_a.set_xticklabels([str(k) for k in ks])
        ax_a.set_xlim(-0.7, len(ks) - 0.4)
        ax_a.set_ylim(0, fixed[0] * 1.16)
        ax_a.set_xlabel("$k$")
        ax_a.set_ylabel("RL $-$ base pass@$k$ (pp)")
        _panel(ax_a, "a", "Two thirds of the reported gain")

        # (b) the asymmetry, by temperature ---------------------------------------------
        _grid_y(ax_b)
        _zero_rule(ax_b)
        xs = np.arange(len(TEMPS), dtype=float)
        for model, hue, mk, off in [("base", BASE_HUE, BASE_MARKER, -0.13),
                                    ("rl", RL_HUE, RL_MARKERS[0], +0.13)]:
            mu, lo, hi = [], [], []
            for t in TEMPS:
                d = (pass_at_k(fmt_counts[(model, "boxed")][t].values, n, 1)
                     - pass_at_k(fmt_counts[(model, "abel")][t].values, n, 1)) * 100
                a, b, c = paired_bootstrap(d, reps=reps, seed=seed)
                mu.append(a)
                lo.append(b)
                hi.append(c)
            mu, lo, hi = np.array(mu), np.array(lo), np.array(hi)
            ax_b.vlines(xs + off, lo, hi, color=hue, lw=1.1, zorder=4)
            ax_b.scatter(xs + off, mu, s=15, color=hue, marker=mk, zorder=5,
                         edgecolors=SURFACE, linewidths=0.8)
            above = model == "base"
            for x, v, h in zip(xs, mu, hi if above else lo):
                ax_b.annotate(f"{v:+.1f}", xy=(x + off, h), xytext=(0, 4 if above else -9),
                              textcoords="offset points", color=INK, fontsize=6.5,
                              ha="center")
        lo_y, hi_y = ax_b.get_ylim()
        ax_b.set_ylim(lo_y - 1.5, hi_y + 2.5)   # room for the value labels
        ax_b.set_xticks(xs)
        ax_b.set_xticklabels([_temp_label(t) for t in TEMPS])
        ax_b.set_xlim(-0.55, len(TEMPS) - 0.45)
        ax_b.set_xlabel("temperature")
        ax_b.set_ylabel(r"$\mathtt{boxed}-\mathtt{abel}$ pass@1 (pp)")
        _panel(ax_b, "b", "Who the prompt string helps")

        # (c) and only at small k --------------------------------------------------------
        _grid_y(ax_c)
        _zero_rule(ax_c)
        for model, hue, dash, mk in [("base", BASE_HUE, BASE_DASH, BASE_MARKER),
                                     ("rl", RL_HUE, RL_DASHES[0], RL_MARKERS[0])]:
            mu, lo, hi = _delta_curve(fmt_counts[(model, "abel")][matched_temp].values,
                                      fmt_counts[(model, "boxed")][matched_temp].values,
                                      n, ks, reps=reps, seed=seed)
            _band(ax_c, ks, lo, hi, hue)
            ax_c.plot(ks, mu, color=hue, dashes=dash, marker=mk, ms=3.0, mfc=hue,
                      mec=SURFACE, mew=0.7, zorder=5)
        _log2_axis(ax_c, ks)
        ax_c.set_xlabel(f"$k$   (matched $T={matched_temp:.1f}$)")
        ax_c.set_ylabel(r"$\mathtt{boxed}-\mathtt{abel}$ pass@$k$ (pp)")
        _panel(ax_c, "c", "and only at small $k$")

        # One figure-level legend, panel-scoped, so no panel has to carry a box that
        # collides with its own callouts.
        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=RAMP[3],
                          label="(a) survives best format per arm"),
            plt.Rectangle((0, 0), 1, 1, facecolor=RAMP[0],
                          label="(a) attributable to prompt format"),
            plt.Line2D([], [], color=BASE_HUE, dashes=BASE_DASH, marker=BASE_MARKER,
                       ms=3.4, mec=SURFACE, mew=0.7, label="(b, c) base model"),
            plt.Line2D([], [], color=RL_HUE, dashes=RL_DASHES[0], marker=RL_MARKERS[0],
                       ms=3.4, mec=SURFACE, mew=0.7, label="(b, c) RL model (step 150)"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=4)
    return fig


# ======================================================================================
# Figure 2 -- the pass@k curves and the crossing
# ======================================================================================

def fig_crossing(base_pooled_c, rl_pooled_c, n_pooled: int, seed_rows,
                 ks=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
                 crossing_ks=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024),
                 zoom_from: int = 32, seed_ks=(1, 8, 32, 64, 128), n_seed: int = 256,
                 reps: int = 4000, seed: int = 0, boot_reps: int = 1000):
    """Do the base and RL pass@k curves cross, and does the crossing license a contraction?

    The stylized fact is that RL buys reliability and sells coverage, so the curves cross
    and the RL model ends up *below* the base at large k. On a pooled temperature-mixture
    policy the crossing is real and reproduces in almost every bootstrap resample. What
    does not reproduce is the part everyone quotes: past the crossing the gap is negative
    but its interval spans zero at every k. The figure has to show both, or it overstates.

    base_pooled_c, rl_pooled_c: per-problem counts summed across temperatures (the
        model-free mixture policy), paired on problem_id, at budget `n_pooled`.
    seed_rows: {seed_name: {k: (delta_pp, lo, hi)}} from `prereg.summarize`, the
        pre-registered calibration-split protocol at n=256 -- the replication evidence.

    `crossing_ks` deliberately runs to k == n_pooled: the crossing statistic is a location
    on the curve and its interval is right-censored at the grid edge, which is a fact the
    caption must report. Nothing is *plotted* at k == n (see `_check_ks`).

    Panel (b) is drawn from `zoom_from` rather than from k = 1 on purpose. Over the full
    range the delta runs 0 to +47 pp and the crossing -- a sub-pp event -- is a flat line
    on the axis. Panel (a) already carries the small-k story; the panel that claims a
    crossing has to be able to show one.
    """
    plt = _plt()
    ks = _check_ks(ks, n_pooled)
    seed_ks = _check_ks(seed_ks, n_seed)
    base_pooled_c = np.asarray(base_pooled_c, dtype=float)
    rl_pooled_c = np.asarray(rl_pooled_c, dtype=float)

    base_mu = np.array([pass_at_k(base_pooled_c, n_pooled, k).mean() * 100 for k in ks])
    rl_mu = np.array([pass_at_k(rl_pooled_c, n_pooled, k).mean() * 100 for k in ks])
    base_ci = np.array([_mean_ci(pass_at_k(base_pooled_c, n_pooled, k) * 100, reps, seed)[1:]
                        for k in ks])
    rl_ci = np.array([_mean_ci(pass_at_k(rl_pooled_c, n_pooled, k) * 100, reps, seed)[1:]
                      for k in ks])
    zoom_ks = [k for k in ks if k >= zoom_from]
    d_mu, d_lo, d_hi = _delta_curve(base_pooled_c, rl_pooled_c, n_pooled, zoom_ks,
                                    reps=reps, seed=seed)
    star, star_lo, star_hi, star_frac = crossing_ci(base_pooled_c, rl_pooled_c, n_pooled,
                                                    crossing_ks, B=boot_reps, seed=seed)

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.42), layout="constrained")
        ax_a, ax_b, ax_c = axes

        # (a) the curves ------------------------------------------------------------------
        _grid_y(ax_a)
        _band(ax_a, ks, base_ci[:, 0], base_ci[:, 1], BASE_HUE)
        _band(ax_a, ks, rl_ci[:, 0], rl_ci[:, 1], RL_HUE)
        ax_a.plot(ks, base_mu, color=BASE_HUE, dashes=BASE_DASH, marker=BASE_MARKER,
                  ms=2.8, mfc=BASE_HUE, mec=SURFACE, mew=0.6, zorder=5, label="base model")
        ax_a.plot(ks, rl_mu, color=RL_HUE, dashes=RL_DASHES[0], marker=RL_MARKERS[0],
                  ms=2.8, mfc=RL_HUE, mec=SURFACE, mew=0.6, zorder=5,
                  label="RL model (step 150)")
        ax_a.axvspan(zoom_from, max(ks) * 1.18, color=DEEMPH, alpha=0.5, lw=0, zorder=1)
        ax_a.annotate("magnified in (b)", xy=(zoom_from * 1.12, 2), color=SECONDARY,
                      fontsize=6.5, ha="left", va="bottom")
        _log2_axis(ax_a, ks)
        ax_a.set_ylim(0, 112)
        ax_a.set_yticks([0, 25, 50, 75, 100])
        ax_a.set_xlabel("$k$")
        ax_a.set_ylabel("pass@$k$ (%)")
        ax_a.legend(loc="lower left", ncol=1, borderaxespad=0.3,
                    bbox_to_anchor=(0.02, 0.40))
        _panel(ax_a, "a", "Coverage, pooled over temperature")

        # (b) the difference, magnified where the crossing actually lives -----------------
        _grid_y(ax_b)
        _zero_rule(ax_b)
        _band(ax_b, zoom_ks, d_lo, d_hi, BASE_HUE)
        ax_b.plot(zoom_ks, d_mu, color=BASE_HUE, dashes=BASE_DASH, marker=BASE_MARKER,
                  ms=3.0, mfc=BASE_HUE, mec=SURFACE, mew=0.7, zorder=5)
        ax_b.set_ylim(min(d_lo.min(), 0) - 1.4, max(d_hi.max(), 0) + 0.6)
        if star is not None:
            y0, y1 = ax_b.get_ylim()
            yerr = y0 + 0.10 * (y1 - y0)
            x_right = max(zoom_ks) * 1.18
            lo_x = max(min(zoom_ks), star_lo or min(zoom_ks))
            hi_x = min(x_right, star_hi or max(zoom_ks))
            ax_b.hlines(yerr, lo_x, hi_x, color=ACCENT, lw=1.2, zorder=5)
            _dot_ring(ax_b, star, yerr, ACCENT, size=20)
            ax_b.annotate(f"$k^{{*}}={star:.0f}$", xy=(star, yerr), xytext=(0, 5),
                          textcoords="offset points", color=INK, fontsize=7, ha="center")
            if star_hi and star_hi > x_right:
                # The interval runs past the plotted range; an arrowhead says so rather
                # than a silently truncated bar.
                ax_b.annotate("", xy=(x_right, yerr), xytext=(x_right / 1.35, yerr),
                              arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.2,
                                              shrinkA=0, shrinkB=0, mutation_scale=6))
                ax_b.annotate(f"CI to {star_hi:.0f}", xy=(x_right, yerr), xytext=(-1, -10),
                              textcoords="offset points", color=SECONDARY, fontsize=6.5,
                              ha="right")
        # The panel plots ONE protocol. Other protocols at their own k <= n/2 land on the other
        # side of zero, so the negative tail here must not be read as a direction the data
        # support -- see fig_protocol_sweep, which is that claim's actual home.
        ax_b.annotate("one protocol; others flip sign", xy=(0.97, 0.955),
                      xycoords="axes fraction", color=SECONDARY, fontsize=6.5, ha="right",
                      va="top")
        _log2_axis(ax_b, zoom_ks)
        ax_b.set_xlabel("$k$")
        ax_b.set_ylabel("RL $-$ base pass@$k$ (pp)")
        _panel(ax_b, "b", f"Crossing in {star_frac * 100:.1f}% of resamples")

        # (c) three seeds, pre-registered protocol ----------------------------------------
        _grid_y(ax_c)
        _zero_rule(ax_c)
        for i, (name, rows) in enumerate(sorted(seed_rows.items())):
            mu = np.array([rows[k][0] for k in seed_ks])
            lo = np.array([rows[k][1] for k in seed_ks])
            hi = np.array([rows[k][2] for k in seed_ks])
            _band(ax_c, seed_ks, lo, hi, RL_HUE, alpha=0.09)
            ax_c.plot(seed_ks, mu, color=RL_HUE, dashes=RL_DASHES[i],
                      marker=RL_MARKERS[i], ms=3.0, mfc=RL_HUE, mec=SURFACE, mew=0.7,
                      zorder=5, label=name)
        _log2_axis(ax_c, seed_ks)
        ax_c.set_xlabel(f"$k$   (pre-registered, $n={n_seed}$)")
        ax_c.set_ylabel("RL $-$ base pass@$k$ (pp)")
        ax_c.legend(loc="upper right", ncol=1, borderaxespad=0.3)
        _panel(ax_c, "c", "Replicated over three seeds")
    return fig


def crossing_ci(base_c, rl_c, n: int, ks, B: int = 1000, seed: int = 0):
    """Bootstrap the crossing location k* over problems.

    Returns (point, lo, hi, fraction_of_resamples_that_crossed). Uses
    `curves.crossing_location` on the mean curves, resampling problems only -- so the
    interval reflects problem-to-problem variance, not generation variance in c. A
    resample with no crossing contributes to the fraction and is dropped from the
    interval, which is why the fraction has to be reported alongside it: a k* with a
    tight interval and a 60% crossing rate would not be evidence of a crossing.
    """
    base_c, rl_c = np.asarray(base_c, dtype=float), np.asarray(rl_c, dtype=float)
    ks = sorted(ks)
    pb = {k: pass_at_k(base_c, n, k) for k in ks}
    pr = {k: pass_at_k(rl_c, n, k) for k in ks}
    point = crossing_location({k: pb[k].mean() for k in ks}, {k: pr[k].mean() for k in ks}, ks)
    rng = np.random.default_rng(seed)
    m = len(base_c)
    got = []
    for _ in range(B):
        idx = rng.integers(0, m, m)
        x = crossing_location({k: pb[k][idx].mean() for k in ks},
                              {k: pr[k][idx].mean() for k in ks}, ks)
        if x is not None:
            got.append(x)
    if not got:
        return point, None, None, 0.0
    lo, hi = np.percentile(got, [2.5, 97.5])
    return point, float(lo), float(hi), len(got) / B


# ======================================================================================
# Figure 3 -- can the benchmark answer the question at all
# ======================================================================================

def fig_benchmark_power(sets, n_pooled: int, comparisons, policy=None,
                        sat_ks=(64, 128, 256, 512), fringe: int = 5, immovable: int = 20,
                        threshold: int = MIN_DISCORDANT_FOR_SIG):
    """Is a coverage null on this benchmark evidence of absence, or absence of evidence?

    A coverage difference at k = n is an exact conditional test on discordant pairs, so
    its power is set by how many problems sit near the sampling detection floor -- not by
    how many samples were drawn. On MATH-500 almost every problem is solved abundantly by
    both arms and cannot flip in either direction, so the comparison is dead before it
    starts. This is the paper's most transferable contribution and it needs to be felt,
    not tabulated: panel (a) draws one cell per problem so the reader can see the handful
    of live problems in a field of immovable ones.

    sets: {display_name: (base_counts, rl_counts)} at the pooled budget `n_pooled`, each
        pair row-aligned on problem_id. Two entries (MATH, IMO) is the intended use; the
        contrast between a saturated benchmark and an unsaturated one is the argument.
    comparisons: [(label, a_only, b_only), ...] -- discordant splits to place on the same
        power axis, ours and the literature's together. Counts transcribed from a published
        table are the caller's to source and label; nothing here reads them from a surface.
    policy: {set_name: short protocol string}, printed under each grid. A count without
        its policy is not interpretable and the same benchmark gives different ones: MATH-500
        has six discordant problems under the `abel` arm pooled over temperature and three
        under the fullest all-formats envelope, and both are correct. The draft has already
        been caught putting one protocol's envelope beside another protocol's problem count,
        so the label travels with the number rather than living only in a caption.

    The last panel is what makes this a contribution rather than a complaint about our own
    null: it puts our comparisons and the published ones on one axis against the six
    discordant pairs an exact sign test needs. The bar is the discordant TOTAL, not the
    observed one-way count -- see `min_attainable_p` for why conditioning on the realised
    split is circular, and docs/results-audit.md D14 for the defect that reading produced in
    the draft's own power table.

    The figure is deliberately mono-hue -- one blue ordinal ramp for the zones, de-emphasis
    grey for the immovable field, and the accent used only for what cannot reach
    significance at all. Nothing here is a base-vs-RL series, so nothing wears the base/RL
    slots that carry that identity in every other figure.
    """
    plt = _plt()
    _check_ks(sat_ks, n_pooled)
    names = list(sets)
    stats = {nm: benchmark_power(b, r, n=n_pooled, fringe=fringe, immovable=immovable)
             for nm, (b, r) in sets.items()}
    cols = 25
    # One ylim for every grid so a cell is the same physical size in both: the reader is
    # meant to compare areas, and rescaling the cells would make 500 problems and 400
    # problems look like the same amount of benchmark.
    rows_max = max(int(np.ceil(len(sets[nm][0]) / cols)) for nm in names)

    with plt.rc_context(RC):
        # Two rows: the per-problem field on top, the two independent readings of the same
        # claim underneath. One row of four would squeeze the grids below legibility.
        fig = plt.figure(figsize=(TEXT_W, 4.45), layout="constrained")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.32, 1.0])
        grid_axes = [fig.add_subplot(gs[0, i]) for i in range(len(names))]
        ax_cmp = fig.add_subplot(gs[1, 0])
        ax_sat = fig.add_subplot(gs[1, 1])

        titles = [f"{nm}, one cell per problem" if len(names) == 1 else nm
                  for nm in names]
        for gi, (ax, nm) in enumerate(zip(grid_axes, names)):
            b, r = (np.asarray(x) for x in sets[nm])
            st = stats[nm]
            # Zone per problem, ordered so the grid reads as a stacked bar: an immovable
            # field, then the movable middle, then the at-risk fringe, then the problems
            # that actually flipped. Discordant is a subset of at-risk drawn in the accent.
            at_risk = (b <= fringe) | (r <= fringe)
            immov = (b > immovable) & (r > immovable)
            disc = ((b > 0) & (r == 0)) | ((b == 0) & (r > 0))
            zone = np.full(len(b), 1)          # movable middle
            zone[immov] = 0
            zone[at_risk] = 2
            zone[disc] = 3
            order = np.argsort(zone, kind="stable")
            rows = int(np.ceil(len(b) / cols))
            fills = (DEEMPH, RAMP[0], RAMP[2], ACCENT)
            for cell, pid in enumerate(order):
                cx, cy = cell % cols, rows - 1 - cell // cols
                z = zone[pid]
                # The discordant cells also carry an ink stroke. Greyscale collapses the
                # accent onto the at-risk step, and these are the handful of cells the
                # whole figure is about -- they cannot be allowed to vanish in print.
                ax.add_patch(plt.Rectangle(
                    (cx + 0.09, cy + 0.09), 0.82, 0.82, facecolor=fills[z],
                    edgecolor=INK if z == 3 else "none", lw=0.55 if z == 3 else 0.0,
                    zorder=4 if z == 3 else 3))
            ax.set_xlim(-0.4, cols + 0.4)
            ax.set_ylim(-3.4, rows_max + 0.4)
            ax.set_aspect("equal")
            ax.axis("off")
            # Two separate facts, kept separate. STRUCTURAL: how many pairs could have moved,
            # and the best p that many pairs could ever have produced. OBSERVED: how they
            # actually split, and the p that split gives. Collapsing them -- reading power off
            # the realised split -- is the D14 defect.
            n_d = st["lost"] + st["gained"]
            _, _, p_obs = exact_mcnemar(b > 0, r > 0)
            ax.annotate(f"{st['immovable']} immovable ({st['immovable_frac'] * 100:.0f}%)"
                        f"    {st['at_risk']} at risk ({st['at_risk_frac'] * 100:.0f}%)"
                        f"\n{n_d} discordant, {st['lost']} v {st['gained']}"
                        f"  $\\Rightarrow$  observed $p={p_obs:.3f}$"
                        f"\nbest $p$ attainable at {n_d} discordant: "
                        f"{min_attainable_p(n_d):.3g}"
                        + (f"\npolicy: {(policy or {}).get(nm, '')}"
                           if (policy or {}).get(nm) else ""),
                        xy=(0.0, -0.9), xycoords=("axes fraction", "data"),
                        color=SECONDARY, fontsize=6.5, va="top", ha="left")
            _panel(ax, "ab"[gi], titles[gi])

        # (c) the same power question, ours and the literature's on one axis ---------------
        _grid_y(ax_cmp)
        ax_cmp.grid(axis="y", visible=False)
        ax_cmp.grid(axis="x")
        ys = np.arange(len(comparisons), dtype=float)[::-1]
        # Mono-hue on purpose. Whether a comparison could ever have reached p<0.05 is read
        # off the threshold line, which is what a threshold line is for -- colouring it in
        # would put the accent to a second job in a figure where it already means
        # "discordant problem" in panels (a) and (b).
        for y, (label, a, bb) in zip(ys, comparisons):
            n_d = a + bb
            ax_cmp.barh(y, n_d, height=0.56, color=RAMP[2], zorder=3, edgecolor=SURFACE,
                        linewidth=0.9)
            note = "" if n_d >= threshold else "  cannot reach $p<0.05$"
            ax_cmp.annotate(f"{a} v {bb},  $p={p_obs_fmt(a, bb)}${note}", xy=(n_d, y),
                            xytext=(4, 0), textcoords="offset points", color=INK,
                            fontsize=6.5, va="center", ha="left")
        ax_cmp.axvline(threshold, color=INK, lw=0.8, zorder=5)
        ax_cmp.annotate(f"{threshold} discordant pairs: the minimum\nat which $p<0.05$ is "
                        "reachable at all", xy=(threshold, ys[-1] - 0.55), xytext=(4, 0),
                        textcoords="offset points", color=SECONDARY, fontsize=6.5,
                        va="top", ha="left")
        ax_cmp.set_yticks(ys)
        ax_cmp.set_yticklabels([c[0] for c in comparisons], fontsize=6.5)
        ax_cmp.set_ylim(ys[-1] - 1.7, ys[0] + 0.55)
        ax_cmp.set_xlim(0, max(a + bb for _, a, bb in comparisons) * 1.42)
        ax_cmp.set_xlabel("discordant problems (total, both directions)")
        ax_cmp.tick_params(axis="y", length=0)
        ax_cmp.spines["left"].set_visible(False)
        _panel(ax_cmp, "c", "Could the comparison have detected anything?")

        # (d) the same claim read off the coverage curve rather than the discordant pairs.
        _grid_y(ax_sat)
        width = 0.36
        xs = np.arange(len(sat_ks) - 1, dtype=float)
        sat_fills = (RAMP[3], RAMP[0])
        for j, nm in enumerate(names):
            sat = saturation_curve(np.asarray(sets[nm][0]), n=n_pooled, ks=sat_ks)
            inc = np.array(sat["per_doubling_increment"]) * 100
            off = (j - 0.5) * (width + 0.03)
            ax_sat.bar(xs + off, inc, width=width, color=sat_fills[j], zorder=3,
                       edgecolor=SURFACE, linewidth=0.9, label=nm)
            for x, v in zip(xs, inc):
                ax_sat.annotate(f"{v:.1f}", xy=(x + off, v), xytext=(0, 2),
                                textcoords="offset points", color=INK, fontsize=6.0,
                                ha="center")
        ax_sat.set_xticks(xs)
        ax_sat.set_xticklabels([f"{a}$\\to${b}" for a, b in zip(sat_ks, sat_ks[1:])])
        ax_sat.set_ylim(0, max(ax_sat.get_ylim()[1] * 1.28, 1.0))
        ax_sat.set_xlabel("$k$ doubling")
        ax_sat.set_ylabel("base coverage gained (pp)")
        ax_sat.legend(loc="upper left", ncol=1, borderaxespad=0.2, handlelength=1.1,
                      handleheight=0.9)
        _panel(ax_sat, "d", "Headroom per doubling")

        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=DEEMPH, label="immovable (both $c>20$)"),
            plt.Rectangle((0, 0), 1, 1, facecolor=RAMP[0], label="movable middle"),
            plt.Rectangle((0, 0), 1, 1, facecolor=RAMP[2], label="at risk (either $c\\leq5$)"),
            plt.Rectangle((0, 0), 1, 1, facecolor=ACCENT, edgecolor=INK, lw=0.55,
                          label="discordant (flipped)"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=4)
    return fig


def p_obs_fmt(a: int, b: int) -> str:
    """Observed exact p as a compact string, switching to scientific notation when it is tiny."""
    p = exact_mcnemar_counts(a, b)
    return f"{p:.3f}" if p >= 1e-3 else f"{p:.0e}"


def exact_mcnemar_counts(a: int, b: int) -> float:
    """Two-sided exact conditional p from the two one-way discordant counts alone.

    `surface.exact_mcnemar` takes boolean coverage vectors; a published contingency table gives
    only the counts. This reconstructs the same test from them by handing the vectors back, so
    the literature rows and our own rows go through one implementation rather than two.
    """
    solved_a = np.array([True] * a + [False] * b, dtype=bool)
    solved_b = np.array([False] * a + [True] * b, dtype=bool)
    return exact_mcnemar(solved_a, solved_b)[2]


# ======================================================================================
# Figure 4 -- base and RL want different decoding settings
# ======================================================================================

def fig_temperature(counts_by_model, selected, n: int, criterion_k: int = 64,
                    reps: int = 4000, seed: int = 0):
    """Is a temperature a property of the experiment, or a property of the model?

    Fixing one temperature for both arms looks like a fairness measure and is not: the
    base model's coverage peaks at T=0.6 and falls off a cliff by T=1.2, while all three
    RL seeds peak at T=1.0 and barely care. Selecting the setting out of sample, on a
    calibration split, recovers that split cleanly and replicates across seeds -- which is
    the evidence for the paper's thesis that pass@k is a property of a
    (model, temperature, prompt format, scorer) tuple rather than of a model.

    counts_by_model: {display_name: problem_id x temperature matrix of raw c}; the first
        entry is treated as the base arm and drawn in the base hue.
    selected: {display_name: Counter over temperature} from `prereg.repeated_prereg`'s
        "selected" field -- the out-of-sample selection distribution over calibration
        splits, which is the honest version of "which temperature does this model want".
    """
    plt = _plt()
    _check_ks([criterion_k], n)
    names = list(counts_by_model)

    with plt.rc_context(RC):
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(COL_W, 3.55), layout="constrained",
                                         height_ratios=[1.35, 1.0])

        # (a) the curve the selection is reading ------------------------------------------
        # Full range plus an inset. The base model's collapse at T=1.2 is 28 pp deep and
        # dominates any shared axis, but the fact that decides the selection -- where each
        # arm PEAKS -- lives in a 1.5 pp band. Both have to be on the page.
        _grid_y(ax_a)
        xs = np.arange(len(TEMPS), dtype=float)
        ax_in = ax_a.inset_axes([0.06, 0.09, 0.42, 0.42], zorder=9)
        ax_in.set_facecolor(SURFACE)      # opaque, or the outer curves read through it
        ax_in.patch.set_alpha(1.0)
        curves = {}
        for i, nm in enumerate(names):
            mat = counts_by_model[nm]
            is_base = i == 0
            hue = BASE_HUE if is_base else RL_HUE
            dash = BASE_DASH if is_base else RL_DASHES[(i - 1) % len(RL_DASHES)]
            mk = BASE_MARKER if is_base else RL_MARKERS[(i - 1) % len(RL_MARKERS)]
            mu, lo, hi = [], [], []
            for t in TEMPS:
                v = pass_at_k(mat[t].values, n, criterion_k) * 100
                a, b, c = _mean_ci(v, reps, seed)
                mu.append(a)
                lo.append(b)
                hi.append(c)
            mu, lo, hi = np.array(mu), np.array(lo), np.array(hi)
            curves[nm] = (mu, lo, hi, hue, dash, mk)
            for ax, alpha in ((ax_a, 0.11), (ax_in, 0.06)):
                # Lighter wash inside the inset: its y-window is ~2 pp tall, so a band that
                # is legible in the outer panel becomes a solid block in there.
                ax.fill_between(xs, lo, hi, color=hue, alpha=alpha, lw=0, zorder=2)
                ax.plot(xs, mu, color=hue, dashes=dash, marker=mk, ms=3.2, mfc=hue,
                        mec=SURFACE, mew=0.7, zorder=4, label=nm)
            _dot_ring(ax_in, xs[int(np.argmax(mu))], mu.max(), hue, size=26, zorder=6)
        ax_a.set_xticks(xs)
        ax_a.set_xticklabels([_temp_label(t) for t in TEMPS])
        ax_a.set_xlim(-0.25, len(TEMPS) - 0.75)
        lo_y, _ = ax_a.get_ylim()
        ax_a.set_ylim(lo_y, 104)          # headroom so the legend clears every curve
        ax_a.set_xlabel("temperature")
        ax_a.set_ylabel(f"coverage at pass@{criterion_k} (%)")
        ax_a.legend(loc="upper right", ncol=len(names), borderaxespad=0.2,
                    columnspacing=0.7, handlelength=1.4, handletextpad=0.4)
        _panel(ax_a, "a", "The curve each arm is climbing")

        # The inset carries the peaks: same data, y clipped to the band they live in. The
        # bands stay visible in there on purpose -- the peaks are separated by less than
        # the interval, which is exactly why the selection in panel (b) is the evidence.
        peak_lo = min(c[0].max() for c in curves.values()) - 1.1
        peak_hi = max(c[0].max() for c in curves.values()) + 0.5
        ax_in.set_ylim(peak_lo, peak_hi)
        ax_in.set_xlim(-0.15, len(TEMPS) - 0.85)
        ax_in.set_xticks(xs)
        ax_in.set_xticklabels([_temp_label(t) for t in TEMPS], fontsize=6.0)
        ax_in.tick_params(labelsize=6.0, length=1.8, pad=1.5)
        ax_in.grid(axis="y")
        ax_in.set_axisbelow(True)
        for s in ("top", "right"):
            ax_in.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax_in.spines[s].set_color(BASELINE)
        ax_in.set_title("peaks, magnified", fontsize=6, color=SECONDARY, pad=1.5)

        # (b) what an out-of-sample selection actually picks --------------------------------
        ys = np.arange(len(names), dtype=float)[::-1]
        for y, nm in zip(ys, names):
            counter = selected[nm]
            total = sum(counter.values()) or 1
            left = 0.0
            for j, t in enumerate(TEMPS):
                w = 100.0 * counter.get(t, 0) / total
                if w <= 0:
                    continue
                ax_b.barh(y, w, left=left, height=0.62, color=RAMP[j], zorder=3,
                          edgecolor=SURFACE, linewidth=0.9)
                if w >= 26:  # only label a segment the text actually fits inside
                    ax_b.annotate(f"$T$={_temp_label(t)}", xy=(left + w / 2, y),
                                  color=_label_ink(RAMP[j]), fontsize=6.5, ha="center",
                                  va="center", zorder=5)
                left += w
        ax_b.set_yticks(ys)
        ax_b.set_yticklabels(names)
        ax_b.set_xlim(0, 100)
        ax_b.set_xticks([0, 25, 50, 75, 100])
        ax_b.set_xlabel("share of calibration splits selecting $T$ (%)")
        ax_b.tick_params(axis="y", length=0)
        ax_b.spines["left"].set_visible(False)
        _panel(ax_b, "b", "What an out-of-sample selection picks")

        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=RAMP[j],
                                 label=f"$T$={_temp_label(t)}") for j, t in enumerate(TEMPS)]
        fig.legend(handles=handles, loc="outside lower center", ncol=4)
    return fig


# ======================================================================================
# Figure 5 -- when during training does coverage turn over
# ======================================================================================

def fig_trajectory(rows, ks=None, placeholder: bool = False,
                   first_expected_step: int | None = None):
    """Are the reliability gain and the coverage loss one process or two?

    The literature reports base-versus-final, which collapses training into one arrow. If
    the paired coverage delta peaks at step 10 and decays monotonically, RL is trading
    breadth for reliability continuously and there is one process. If it stays flat or
    rises while pass@1 climbs and only later turns over, there are two, and the turnover
    step is a measurable event that tells a follow-up sweep exactly where to look.

    rows: `trajectory.delta_rows` output -- {k: [(step, delta_pp, lo, hi), ...]} ascending.
    placeholder: stamp the render as synthetic. Set this whenever the input is not real
        eval output; an unstamped figure is indistinguishable from a result once it is a
        PDF in a directory.
    first_expected_step: the earliest checkpoint the sweep REQUESTED, which is not always the
        earliest one that has landed. Supply it whenever the sweep is partial.

    Both ends of the x-axis are guarded, because both can manufacture a verdict out of a
    truncated axis:

    - RIGHT: a peak sitting on the last step is not the two-process signature, it is a sweep
      that has not run long enough to see a turnover.
    - LEFT: `turnover_step` reports `monotone_decay` when the peak sits at the first row it was
      handed, silently assuming that row is the start of training. With a partial sweep it is
      not. On a trajectory that genuinely peaks at step 90, an arm missing its step-30
      checkpoint reads as monotone decay -- the opposite scientific conclusion, and it lands on
      the seed-averaged row that is most likely to be quoted. When `first_expected_step` says
      early checkpoints are missing, the panel shades the gap and refuses the verdict rather
      than drawing a clean decline. The guard clears itself when they land.

    One small multiple per k rather than four bands on one axis: the bands overlap and the
    per-k turnover is the thing being read, so separating them is what makes it readable.
    """
    plt = _plt()
    ks = list(ks or sorted(rows))
    ncol = 2
    nrow = int(np.ceil(len(ks) / ncol))

    with plt.rc_context(RC):
        fig, axes = plt.subplots(nrow, ncol, figsize=(COL_W, 1.35 * nrow + 0.75),
                                 layout="constrained", squeeze=False, sharex=True)
        flat = [ax for row in axes for ax in row]
        for ax in flat[len(ks):]:
            ax.axis("off")
        for i, (k, ax) in enumerate(zip(ks, flat)):
            data = rows[k]
            steps = np.array([r[0] for r in data], dtype=float)
            mu = np.array([r[1] for r in data])
            lo = np.array([r[2] for r in data])
            hi = np.array([r[3] for r in data])
            t = turnover_step(data)
            missing_early = (first_expected_step is not None
                             and steps[0] > first_expected_step)
            _grid_y(ax)
            _zero_rule(ax)
            if missing_early:
                ax.axvspan(first_expected_step, steps[0], color=DEEMPH, alpha=0.75, lw=0,
                           zorder=1)
            _band(ax, steps, lo, hi, BASE_HUE)
            ax.plot(steps, mu, color=BASE_HUE, marker="o", ms=2.6, mfc=BASE_HUE,
                    mec=SURFACE, mew=0.6, zorder=5)
            _dot_ring(ax, t["peak_step"], t["peak_delta"], ACCENT, size=22)
            ax.annotate(f"peak @ {t['peak_step']:g}", xy=(t["peak_step"], t["peak_delta"]),
                        xytext=(0, 6), textcoords="offset points", color=INK, fontsize=6.5,
                        ha="right" if t["peak_step"] == steps[-1] else "center")
            if t["peak_step"] == steps[-1]:
                verdict = "no turnover yet"
            elif missing_early and t["peak_step"] == steps[0]:
                # The peak is on the first step we HAVE, not the first the sweep asked for.
                # `monotone_decay` cannot be verified against data that has not landed.
                verdict = "no early data"
            elif t["monotone_decay"]:
                verdict = "one process"
            else:
                verdict = "two processes"
            ax.annotate(verdict, xy=(0.97, 0.06), xycoords="axes fraction", color=SECONDARY,
                        fontsize=6.5, ha="right", va="bottom")
            _panel(ax, "abcdefgh"[i], f"$k={k}$")
            if i >= len(ks) - ncol:
                ax.set_xlabel("training step")
            if i % ncol == 0:
                ax.set_ylabel("RL $-$ base (pp)")
        if placeholder:
            # A banner, not a rotated watermark: the axes are opaque, so a figure-level
            # watermark hides behind the panels and only shows in the gutters. This has to
            # be unmissable -- an unmarked render is indistinguishable from a result.
            fig.suptitle("PLACEHOLDER  ·  SYNTHETIC DATA, NOT AN EVAL RESULT",
                         color=SURFACE, fontsize=7,
                         bbox=dict(facecolor=ACCENT, edgecolor="none", pad=3.0))
    return fig


# ======================================================================================
# Figure 6 -- the null is robust, its sign is not
# ======================================================================================

def fig_protocol_sweep(protocols, reps: int = 4000, seed: int = 0):
    """Does the coverage null hold under every protocol, and does it lean in one direction?

    The draft's protocol table is read entirely at k = n, where pass@k is the coverage indicator.
    Moving each row to its k <= n/2 companion leaves the null exactly where it was -- every
    interval still spans zero -- but does not leave the DIRECTION where it was: some protocols
    flip sign. So "every protocol leans slightly negative" is a claim about k = n, not a property
    of the models, and a figure that draws a consistent negative lean would be asserting
    something these data do not support.

    protocols: [(label, base_counts, rl_counts, n, k), ...] -- each row already reduced to the
        two per-problem count vectors its protocol implies (matched temperature, pooled over
        temperature, pooled over temperature and format, ...) with the k it is to be read at.
        `_check_ks` refuses any row whose k reaches its n.

    Drawn as a dot-and-interval on a zero rule, sorted as given. There is no colour scale on the
    sign: colouring negative rows red would re-assert the lean this figure exists to retire.
    """
    plt = _plt()
    rows = []
    for label, b, r, n, k in protocols:
        _check_ks([k], n)
        mu, lo, hi = _delta_curve(b, r, n, [k], reps=reps, seed=seed)
        rows.append((label, k, n, float(mu[0]), float(lo[0]), float(hi[0])))

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(COL_W, 0.34 * len(rows) + 1.15), layout="constrained")
        ys = np.arange(len(rows), dtype=float)[::-1]
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.axvline(0.0, color=INK, lw=0.8, zorder=2)   # the only rule; the rows are horizontal
        for y, (label, k, n, mu, lo, hi) in zip(ys, rows):
            ax.hlines(y, lo, hi, color=RAMP[2], lw=1.2, zorder=4)
            _dot_ring(ax, mu, y, RAMP[3], size=24)
            ax.annotate(f"{mu:+.2f}", xy=(hi, y), xytext=(5, 0), textcoords="offset points",
                        color=INK, fontsize=6.5, va="center", ha="left")
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{lbl}\n$k={k}$ of $n={n}$" for lbl, k, n, *_ in rows],
                           fontsize=6.5)
        lo_x = min(r[4] for r in rows)
        hi_x = max(r[5] for r in rows)
        pad = 0.28 * (hi_x - lo_x)
        ax.set_xlim(lo_x - pad * 0.4, hi_x + pad)
        ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
        ax.set_xlabel("RL $-$ base coverage (pp), paired, 95% CI")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        signs = {mu > 0 for *_, mu, _, _ in rows}
        ax.set_title("Every interval spans zero; the sign does not hold"
                     if len(signs) > 1 else "Every interval spans zero",
                     color=INK, loc="left")
    return fig


# ======================================================================================
# Figure 7 -- what the unreadable completions actually are
# ======================================================================================

# The 2x2 of two measured facts about an unreadable completion, in the order the stacked bar
# lays them out. Neither fact is a threshold anybody chose: "boxed" is a substring test, and
# `lenient_correct` is trace_stats' permissive scorer. The names are descriptions, not labels
# for a cause -- the length panel is what lets a reader attribute the first cell.
FAILURE_CELLS = (
    (False, False, "no delimiter, no answer found"),
    (False, True, "answer stated, not delimited"),
    (True, True, "delimited, strict parse still failed"),
    (True, False, "delimited, wrong anyway"),
)


def fig_truncation(arms, pairs=None, reps: int = 4000, seed: int = 0):
    """Is the base model's \\boxed{} gain a scorer artifact, or is it a token budget?

    The paper's mechanism is that the strict scorer cannot read reasoning the base model already
    got right, so a delimiter instruction converts existing capability into score. That story
    requires the unreadable completions to be answers the scorer missed. On the first real trace
    arm they are mostly not: 10.65% of completions are unreadable, 94% of those neither attempt
    the delimiter nor contain a recoverable answer, and they run roughly twice the length of the
    readable ones against a max_tokens cap the whole format grid also ran under. That is a
    truncation floor, and it is a SECOND mechanism sitting underneath the first.

    arms: {arm_name: DataFrame} as returned by `trace_stats.score_arm` -- needs the
        `strict_parse_failed`, `lenient_correct` and `trace` columns. Renders with one arm and
        takes all four unchanged.
    pairs: [(model_label, abel_arm, boxed_arm), ...] -- which arms are the same model in two
        prompt formats. Panel (c) needs them and is a stub without them.

    The two mechanisms make DIFFERENT joint predictions, and panel (c) exists so a reader can
    see which one holds rather than compare two columns of numbers:

      length mechanism    the delimiter makes completions terse enough to finish inside the
                          cap, so abel -> boxed drops the unreadable RATE *and* shortens the
                          unreadable completions. Down and to the left.
      delimiter mechanism the answers were always there and merely undelimited, so abel ->
                          boxed drops the rate while the unreadable completions that remain
                          are the same length as before. Left, and flat.

    Panel (a) partitions each arm's unreadable completions by two measured facts, so the
    scorer-artifact cell and the never-finished cell are separated without anyone inventing a
    truncation threshold. Panel (b) is the per-arm length evidence.
    """
    plt = _plt()
    names = list(arms)
    pairs = list(pairs or [])

    def profile(nm):
        """(unreadable rate %, median chars of the unreadable, median chars of the readable)."""
        df = arms[nm]
        bad = df["strict_parse_failed"]
        return (float(df[bad].shape[0]) / len(df) * 100,
                float(df.loc[bad, "trace"].str.len().median()),
                float(df.loc[~bad, "trace"].str.len().median()))

    with plt.rc_context(RC):
        fig, (ax_a, ax_b, ax_c) = plt.subplots(
            1, 3, figsize=(TEXT_W, max(2.45, 1.15 + 0.42 * len(names))),
            layout="constrained", width_ratios=[1.5, 0.95, 1.15])
        ys = np.arange(len(names), dtype=float)[::-1]
        fills = (ACCENT, RAMP[2], RAMP[1], RAMP[0])

        for y, nm in zip(ys, names):
            df = arms[nm]
            pf = df[df["strict_parse_failed"]]
            unread = _per_problem_rate(df, "strict_parse_failed")
            rate, lo, hi = paired_bootstrap(unread, reps=reps, seed=seed)
            has_box = pf["trace"].str.contains("boxed")
            lenient = pf["lenient_correct"].astype(bool)
            left = 0.0
            for (want_box, want_len, _), fill in zip(FAILURE_CELLS, fills):
                share = float(((has_box == want_box) & (lenient == want_len)).mean() * 100) \
                    if len(pf) else 0.0
                if share <= 0:
                    continue
                ax_a.barh(y, share, left=left, height=0.52, color=fill, zorder=3,
                          edgecolor=SURFACE, linewidth=0.9)
                if share >= 22:
                    ax_a.annotate(f"{share:.0f}%", xy=(left + share / 2, y),
                                  color=_label_ink(fill), fontsize=6.5, ha="center",
                                  va="center", zorder=5)
                left += share
            ax_a.annotate(f"{len(pf)} of {len(df)} completions unreadable  "
                          f"({rate * 100:.2f}% [{lo * 100:.2f}, {hi * 100:.2f}])",
                          xy=(0, y + 0.34), color=SECONDARY, fontsize=6.5, va="bottom",
                          ha="left")
        ax_a.set_yticks(ys)
        ax_a.set_yticklabels(names, fontsize=7)
        ax_a.set_xlim(0, 100)
        ax_a.set_xticks([0, 25, 50, 75, 100])
        ax_a.set_ylim(ys[-1] - 0.5, ys[0] + 0.85)
        ax_a.set_xlabel("share of that arm's unreadable completions (%)")
        ax_a.tick_params(axis="y", length=0)
        ax_a.spines["left"].set_visible(False)
        _panel(ax_a, "a", "What the unreadable completions are")

        # (b) length: a dumbbell, one hue in two shades -- same measure, two populations.
        _grid_y(ax_b)
        ax_b.grid(axis="y", visible=False)
        ax_b.grid(axis="x")
        for y, nm in zip(ys, names):
            df = arms[nm]
            med_ok = float(df.loc[~df["strict_parse_failed"], "trace"].str.len().median())
            med_bad = float(df.loc[df["strict_parse_failed"], "trace"].str.len().median())
            ax_b.plot([med_ok, med_bad], [y, y], color=RAMP[1], lw=1.1, zorder=3)
            _dot_ring(ax_b, med_ok, y, RAMP[0], size=26)
            _dot_ring(ax_b, med_bad, y, RAMP[3], size=26)
            # Outward, not centred: the two medians converge in the arms where the
            # delimiter mechanism dominates, and centred labels collide exactly there.
            lo_x, hi_x = min(med_ok, med_bad), max(med_ok, med_bad)
            for val, x, ha, dx in ((med_ok, med_ok, "right" if med_ok == lo_x else "left",
                                    -3 if med_ok == lo_x else 3),
                                   (med_bad, med_bad, "right" if med_bad == lo_x else "left",
                                    -3 if med_bad == lo_x else 3)):
                ax_b.annotate(f"{val:.0f}", xy=(x, y), xytext=(dx, -8),
                              textcoords="offset points", color=INK, fontsize=6.5, ha=ha)
        ax_b.set_yticks(ys)
        ax_b.set_yticklabels([])
        ax_b.set_ylim(ys[-1] - 0.5, ys[0] + 0.85)
        ax_b.set_xlim(0, None)
        ax_b.set_xlabel("median completion length (characters)")
        ax_b.tick_params(axis="y", length=0)
        ax_b.spines["left"].set_visible(False)
        _panel(ax_b, "b", "and how long they run")

        # (c) which mechanism? The abel -> boxed move, drawn in the plane where the two
        # predictions point in different directions.
        _grid_y(ax_c)
        ax_c.grid(axis="x")
        if pairs:
            for i, (label, a_arm, b_arm) in enumerate(pairs):
                (ra, la, _), (rb, lb, _) = profile(a_arm), profile(b_arm)
                ax_c.annotate("", xy=(rb, lb), xytext=(ra, la),
                              arrowprops=dict(arrowstyle="-|>", color=RAMP[2], lw=1.2,
                                              shrinkA=3.5, shrinkB=3.5, mutation_scale=7))
                _dot_ring(ax_c, ra, la, RAMP[0], size=30)
                _dot_ring(ax_c, rb, lb, RAMP[3], size=30)
                ax_c.annotate(label, xy=((ra + rb) / 2, (la + lb) / 2), xytext=(7, 3),
                              textcoords="offset points", color=INK, fontsize=6.5,
                              ha="left")
            ax_c.annotate("length mechanism: down and left\ndelimiter mechanism: left, flat",
                          xy=(0.97, 0.04), xycoords="axes fraction", color=SECONDARY,
                          fontsize=6.5, ha="right", va="bottom")
        else:
            for nm in names:
                r, l, _ = profile(nm)
                _dot_ring(ax_c, r, l, RAMP[3], size=30)
                ax_c.annotate(nm, xy=(r, l), xytext=(0, 6), textcoords="offset points",
                              color=INK, fontsize=6.5, ha="center")
            # Bottom, not centre: with one arm the single point sits dead centre and a
            # centred note lands on top of its label.
            ax_c.annotate("paired arms pending: the abel$\\,\\to\\,$boxed\nmove is what "
                          "separates the mechanisms", xy=(0.5, 0.04),
                          xycoords="axes fraction", color=SECONDARY, fontsize=6.5,
                          ha="center", va="bottom")
        ax_c.set_xlabel("unreadable completions (%)")
        ax_c.set_ylabel("median length of the unreadable (chars)")
        ax_c.margins(0.30, 0.30)
        _panel(ax_c, "c", "Which mechanism moved?")

        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=f, label=f"(a) {lbl}")
                   for f, (_, _, lbl) in zip(fills, FAILURE_CELLS)]
        handles += [
            plt.Line2D([], [], color=RAMP[0], marker="o", ls="none", ms=4, mec=SURFACE,
                       mew=0.8, label="(b, c) readable / abel arm"),
            plt.Line2D([], [], color=RAMP[3], marker="o", ls="none", ms=4, mec=SURFACE,
                       mew=0.8, label="(b, c) unreadable / boxed arm"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=3)
    return fig


def _per_problem_rate(df, col):
    """Per-problem mean of a per-completion flag.

    Mirrors `trace_stats._per_problem`: the bootstrap unit is the PROBLEM, because the n
    completions of one problem are not independent draws and resampling completions would give
    intervals that are too narrow.
    """
    return df.groupby("problem_id")[col].mean().sort_index().values


def placeholder_trajectory_rows(ks=(1, 8, 32, 64), steps=range(10, 160, 10)):
    """Synthetic `delta_rows`-shaped data so figure 5 renders before the sweep lands.

    NOT a result. The shapes are a two-process cartoon -- pass@1 saturating, coverage
    rising then turning over around step 70 -- chosen so the plotting code exercises both
    `turnover_step` verdicts. Anything rendered from this must pass `placeholder=True`.
    """
    steps = list(steps)
    out = {}
    for k in ks:
        peak = 1.0 if k == 1 else 0.45 + 0.12 * np.log2(k)
        rows = []
        for s in steps:
            x = s / max(steps)
            if k == 1:
                d = 36.0 * (1 - np.exp(-4.2 * x))
            else:
                amp = 9.5 / (1 + 0.55 * np.log2(k)) ** 1.6
                d = amp * np.sin(np.pi * min(x / peak, 1.0 + (x - peak))) - 0.9 * max(0.0, x - peak)
            half = 0.55 + 0.28 * np.sqrt(abs(d) + 0.4)
            rows.append((s, float(d), float(d - half), float(d + half)))
        out[k] = rows
    return out


# ======================================================================================
# CLI
# ======================================================================================

MATH_FORMATS = {
    ("base", "abel"): "surface_grid_base.parquet",
    ("base", "bare"): "surface_fmt_base_bare.parquet",
    ("base", "boxed"): "surface_fmt_base_boxed.parquet",
    ("rl", "abel"): "surface_grid_s1_step150.parquet",
    ("rl", "bare"): "surface_fmt_s1_step150_bare.parquet",
    ("rl", "boxed"): "surface_fmt_s1_step150_boxed.parquet",
}
MATH_SEEDS = {"seed1": "surface_grid_s1_step150.parquet",
              "seed2": "surface_grid_s2_step150.parquet",
              "seed3": "surface_grid_s3_step150.parquet"}
N = 256

# Discordant splits for the cross-literature power panel. OUR rows are recomputed from the
# surfaces at render time; the two Yue rows are transcribed from the published Table 2 and are
# the prior-art lane's to verify -- they trace to a PDF, not to a parquet in this repo. They are
# listed here rather than inside the figure so that provenance stays visible.
YUE_COMPARISONS = (("Yue T2, MATH500 $k$=128", 18, 5),
                   ("Yue T2, AIME24 $k$=1024", 4, 0))


def save(fig, path, close: bool = True):
    """Write the figure at its natural size, format taken from the suffix.

    PDF is the deliverable; PNG exists so a raster proof can be eyeballed (the validator
    checks colour, not layout -- label collisions and overflow only show up when you look
    at the render).

    No `bbox_inches="tight"`: it silently changes the width, and a figure that LaTeX then
    rescales no longer has the point sizes it was designed with.
    """
    plt = _plt()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The rc context has to be re-entered here: `pdf.fonttype` is read at SAVE time, not
    # at draw time, so a figure built under RC and saved outside it silently ships Type 3
    # fonts -- which several venues' submission checks reject outright.
    with plt.rc_context(RC):
        fig.savefig(path, dpi=220 if path.suffix == ".png" else None)
    if close:
        plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True, help="directory of synced surface parquets")
    ap.add_argument("--out", default="paper/figures", help="output directory for the PDFs")
    ap.add_argument("--reps", type=int, default=4000, help="bootstrap resamples per interval")
    ap.add_argument("--boot-reps", type=int, default=1000,
                    help="bootstrap resamples for the crossing location")
    ap.add_argument("--traces", default=None,
                    help="directory of traces_*.parquet (fig7 only; see trace_stats --s3)")
    ap.add_argument("--only", default=None, help="render one figure by stem, e.g. fig2-crossing")
    a = ap.parse_args(argv)

    from passk.analysis.prereg import repeated_prereg, summarize
    from passk.analysis.surface import assert_paired, load_counts

    d, out = Path(a.dir), Path(a.out)
    want = (lambda stem: a.only in (None, stem))

    fmt = {key: load_counts(d / f) for key, f in MATH_FORMATS.items()}
    assert_paired(*fmt.values())
    base, rl = fmt[("base", "abel")], fmt[("rl", "abel")]

    if want("fig1-format-confound"):
        print("fig1", save(fig_format_confound(fmt, n=N, reps=a.reps), out / "fig1-format-confound.pdf"))

    if want("fig2-crossing"):
        seed_rows = {}
        for name, f in MATH_SEEDS.items():
            r = repeated_prereg(base, load_counts(d / f), n=N, ks=(1, 8, 32, 64, 128),
                                criterion_k=64)
            seed_rows[name] = {row[0]: (row[3], row[4], row[5])
                               for row in summarize(r, ks=(1, 8, 32, 64, 128))}
        print("fig2", save(fig_crossing(base.values.sum(axis=1), rl.values.sum(axis=1),
                                        n_pooled=N * len(TEMPS), seed_rows=seed_rows,
                                        reps=a.reps, boot_reps=a.boot_reps),
                           out / "fig2-crossing.pdf"))

    if want("fig3-benchmark-power"):
        imo_b = load_counts(d / "surface_imo_base_full.parquet")
        imo_r = load_counts(d / "surface_imo_s1_step150_full.parquet")
        assert_paired(imo_b, imo_r)
        sets = {"MATH-500": (base.values.sum(axis=1), rl.values.sum(axis=1)),
                "IMO-AnswerBench-400": (imo_b.values.sum(axis=1), imo_r.values.sum(axis=1))}
        ours = []
        for label, bc, rc in (("ours, MATH-500 $T$=0.6", base[0.6].values, rl[0.6].values),
                              ("ours, MATH-500 pooled", *sets["MATH-500"])):
            st = benchmark_power(bc, rc, n=N if "0.6" in label else N * len(TEMPS))
            ours.append((label, st["lost"], st["gained"]))
        print("fig3", save(fig_benchmark_power(
            sets, n_pooled=N * len(TEMPS), comparisons=[*YUE_COMPARISONS, *ours],
            policy={"MATH-500": "abel arm, pooled over 4 temperatures",
                    "IMO-AnswerBench-400": "bare arm, pooled over 4 temperatures"}),
            out / "fig3-benchmark-power.pdf"))

    if want("fig4-temperature"):
        by_model = {"base": base}
        selected = {}
        for name, f in MATH_SEEDS.items():
            m = load_counts(d / f)
            by_model[name] = m
            r = repeated_prereg(base, m, n=N, ks=(64,), criterion_k=64)
            selected[name] = r["selected"]["rl"]
            selected.setdefault("base", r["selected"]["base"])
        print("fig4", save(fig_temperature(by_model, selected, n=N, reps=a.reps),
                           out / "fig4-temperature.pdf"))

    if want("fig5-trajectory"):
        print("fig5", save(fig_trajectory(placeholder_trajectory_rows(), placeholder=True),
                           out / "fig5-trajectory-PLACEHOLDER.pdf"))

    if want("fig6-protocol-sweep"):
        def best_t(mat, k):
            """Counts at the temperature that maximizes mean pass@k -- the in-sample envelope."""
            t = max(TEMPS, key=lambda t: pass_at_k(mat[t].values, N, k).mean())
            return mat[t].values

        pooled_b, pooled_r = base.values.sum(axis=1), rl.values.sum(axis=1)
        full_b = sum(fmt[("base", f)].values.sum(axis=1) for f in ("abel", "bare", "boxed"))
        full_r = sum(fmt[("rl", f)].values.sum(axis=1) for f in ("abel", "bare", "boxed"))
        # MATH only, and the naive envelope row is not optional: it is the protocol that leans
        # the other way, and a sweep drawn without it would assert the negative lean that
        # docs/results-audit.md D13 retires. The split-half honest envelope (+0.48 at k=128) is
        # the second positive row and is omitted only because its procedure is not yet pinned
        # to a committed primitive -- say so in the caption rather than dropping it silently.
        protocols = [
            ("naive max-over-$T$ (in-sample)", best_t(base, N // 2), best_t(rl, N // 2),
             N, N // 2),
            ("matched $T$=0.6", base[0.6].values, rl[0.6].values, N, N // 2),
            ("union over $T$", pooled_b, pooled_r, N * 4, N * 2),
            ("union over $T$ and format", full_b, full_r, N * 12, N * 6),
        ]
        print("fig6", save(fig_protocol_sweep(protocols, reps=a.reps),
                           out / "fig6-protocol-sweep.pdf"))

    if want("fig7-truncation"):
        from passk.eval.trace_stats import discover, load_traces, score_arm
        if a.traces is None:
            print("fig7 skipped: pass --traces DIR (sync s3://.../traces/ first)")
        else:
            arms = {nm: score_arm(load_traces(p))
                    for nm, p in sorted(discover(a.traces).items())}
            # trace_stats names arms "{model}_{format}"; a pair is one model in both formats.
            models = {nm.rsplit("_", 1)[0] for nm in arms}
            pairs = [(m, f"{m}_abel", f"{m}_boxed") for m in sorted(models)
                     if f"{m}_abel" in arms and f"{m}_boxed" in arms]
            print("fig7", save(fig_truncation(arms, pairs=pairs, reps=a.reps),
                               out / "fig7-truncation.pdf"),
                  f"({len(arms)} arms, {len(pairs)} format pairs)")


if __name__ == "__main__":
    main()
