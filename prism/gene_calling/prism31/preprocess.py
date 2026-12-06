"""PR31 legacy-v1 preprocessing; two layers, SG3, fixed raw pure-Cy3 ratio1.

Promoted numerical source: the established 20260819 PR31 implementation.
Panel, paths and optional run controls are explicit. PRISM46 calibration is not used.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.signal import argrelextrema
from scipy.stats import gaussian_kde
from sklearn.mixture import GaussianMixture as _GMM
from prism.channels import read_intensity_csv, require_prism_channels
from .codebook import COLOR_GRADE, GLAYER, PURE_G_PROBE, build_label_to_probe, code_tag, grades_by_slot
from ..prism46.context import plain
from ..prism46.colorspace import choose_g_layer_cuts

def run(context):
    read_dir = context.read_dir
    work_dir = context.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = read_dir / 'figures'
    figure_dir.mkdir(parents=True, exist_ok=True)
    PRISM_PANEL = 'PRISM31'
    Q_CHNS = ['chn01/A', 'chn02/A', 'chn03/A']
    Q_NUM = int(COLOR_GRADE * (COLOR_GRADE + 1) / 2)
    XRANGE, YRANGE = [-0.8, 0.8], [-0.6, 0.8]
    s = 0.05
    alpha = 0.05
    percentile_thre = 99.5
    bins = (500, 500)

    PANEL = context.panel                      # probe_no -> gene, all 31
    LABEL_TO_PROBE = build_label_to_probe()   # GMM label -> probe_no, derived
    GENES = {lbl: PANEL[probe] for lbl, probe in LABEL_TO_PROBE.items()}

    intensity = read_intensity_csv(read_dir / 'intensity.csv', index_col=0)
    require_prism_channels(intensity.columns)

    # ---------------------------------------------------------------------------
    # COLOUR-CORRECTION CONSTANTS - system-level (one microscope + dye set), reusable
    # across all groups/batches; carried over from exp15 unchanged.
    #   CT   : G->B crosstalk (B -= CT*G), applied to BOTH the G-layer denominator
    #          (sum) and the colour triangle (csum). 0.25 is the physical value.
    #   FG/FB: FRET, G/A *= exp(FG*Ye/sum) ; B/A *= exp(FB*G/A).
    #   Colour triangle is BALANCED (1/1/1) - no per-group colour hack.
    CT = 0.25
    FG, FB = 0.6, 0.05
    ARCSINH_COFACTOR = 0.3
    SR_C = SYE_C = SB_C = 1.0

    # COLOUR-RELIABILITY FLOOR - system-level minimum `sum` (the colour photon budget
    # R+Ye+B) below which the colour grades are not separable. SUM_THRESHOLD itself is
    # data-driven below (max of this floor and the per-run noise/signal valley).
    COLOR_RELIABILITY_FLOOR = 500

    # PURE-CY3 SELECTION (probe 31). A pure-Cy3 barcode has no colour segments, so it
    # is defined by Cy3 brightness together with the ABSENCE of colour: Cy3 above the
    # data-driven G threshold while the colour budget R+Ye+B is background only.
    #
    # The ratio is deliberately on RAW Cy3, not on Scaled_G: the testis pilot's cut
    # (`G/A > 3`, i.e. SG*G/sum > 3) means raw G/sum > 3/SG, so retuning SG for the
    # G-layer split would silently move which spots get called probe 31. 1.0 is the
    # same effective cut that batch used at SG = 3.
    PURE_G_RATIO = float(context.options.get('pure_g_ratio', 1.0))

    # PER-BATCH INTENSITY NORMALISATION - SG spreads G/A into GLAYER layers. Override
    # from the command line (`--sg 2.5`) while tuning; the printed G/rawsum median is
    # the diagnostic (exp15: G/rawsum~0.43 -> SG=2.0; G-weak exp14 profile -> SG=3.5).
    SG = float(context.options.get('sg', 3.0))

    _med = {c: float(intensity.loc[intensity[c] > 0, c].median()) for c in ('chn03', 'chn01', 'chn04', 'chn02')}
    _rawsum = intensity['chn03'] + intensity['chn01'] + intensity['chn02']
    _g_over_rawsum = float((intensity['chn04'] / _rawsum.replace(0, np.nan)).median())
    print(f'  detected spots: {len(intensity):,}', flush=True)
    print(f'  channel medians: R={_med["chn03"]:.0f} Ye={_med["chn01"]:.0f} '
          f'B={_med["chn02"]:.0f} G={_med["chn04"]:.0f}', flush=True)
    print(f'  G/rawsum median = {_g_over_rawsum:.3f}  ->  SG = {SG}', flush=True)

    # crosstalk elimination - B loses its G bleed-through (B -= CT*G); same CT for the
    # G-layer denominator (`sum`) and the colour triangle (`csum`).
    _B_raw = intensity['chn02'].copy()
    intensity['chn02'] = np.maximum(_B_raw - intensity['chn04'] * CT, 0)    # B for `sum` (G-layer)
    intensity['crosstalk_chn02'] = np.maximum(_B_raw - intensity['chn04'] * CT, 0)  # B for `csum` (color)

    # scale the intensity (colour balanced; only G gets the batch-specific SG).
    intensity['scaled_chn03'] = intensity['chn03'] * 1.0
    intensity['scaled_chn01'] = intensity['chn01'] * 1.0
    intensity['scaled_chn04'] = intensity['chn04'] * SG
    intensity['scaled_chn02'] = intensity['chn02'] * 1.0

    # `sum` is the G-layer denominator (these layer scales set the layer split).
    intensity['sum'] = intensity['scaled_chn03'] + intensity['scaled_chn01'] + intensity['scaled_chn02']

    # Colour triangle uses INDEPENDENT scales (csum), kept separate from `sum` so colour
    # balancing never shifts the G layers. Balanced (1/1/1).
    intensity['corrected_chn03'] = intensity['chn03'] * SR_C
    intensity['corrected_chn01'] = intensity['chn01'] * SYE_C
    intensity['corrected_chn02'] = intensity['crosstalk_chn02'] * SB_C
    intensity['csum'] = intensity['corrected_chn03'] + intensity['corrected_chn01'] + intensity['corrected_chn02']


    def valley_threshold(values, floor, label):
        """Noise/signal cut: the minimum of a 2-component GMM density on log10(values).

        Args:
            values: Positive intensity-like series.
            floor: Hard lower bound the data-driven cut may not go below.
            label: Name used in the progress line.

        Returns:
            ``(threshold, valley)`` - the applied cut and the raw valley position.
        """
        v = np.asarray(values, dtype=float)
        v = v[v > 0]
        lv = np.log10(v)
        rng = np.random.default_rng(0)
        fit = lv if len(lv) <= 200000 else rng.choice(lv, 200000, replace=False)
        gm = _GMM(2, n_init=4, random_state=0).fit(fit.reshape(-1, 1))
        mu = np.sort(gm.means_.ravel())
        xs = np.linspace(mu[0], mu[1], 1000)
        valley = float(10 ** xs[np.argmin(np.exp(gm.score_samples(xs.reshape(-1, 1))))])
        thr = max(floor, valley)
        print(f'  {label} (data-driven): valley={valley:.0f}, floor={floor:.0f} -> {thr:.0f}',
              flush=True)
        return thr, valley


    SUM_THRESHOLD, _sum_valley = valley_threshold(
        intensity['sum'], COLOR_RELIABILITY_FLOOR, 'sum threshold')
    G_THRESHOLD, _g_valley = valley_threshold(
        intensity['chn04'], COLOR_RELIABILITY_FLOOR / 2.0, f'Cy3 threshold (probe {PURE_G_PROBE})')

    # --- probe 31: the pure-Cy3 population --------------------------------------
    # Selected from the FULL detected set, before the colour threshold. `sum` is only
    # background for this barcode, so requiring sum >= SUM_THRESHOLD (as the sparse
    # pilot did) would keep exactly the spots sitting on the brightest background and
    # throw the rest away.
    _g_over_sum = intensity['chn04'] / intensity['sum'].replace(0, np.nan)
    _pure_g = (((_g_over_sum > PURE_G_RATIO) | ~np.isfinite(_g_over_sum))
               & (intensity['chn04'] >= G_THRESHOLD))
    intensity_G = intensity[_pure_g].copy()
    intensity = intensity[~_pure_g].copy()
    print(f'  pure-Cy3 (probe {PURE_G_PROBE} = {PANEL[PURE_G_PROBE]}, '
          f'G/(R+Ye+B) > {PURE_G_RATIO} & G >= {G_THRESHOLD:.0f}): '
          f'{len(intensity_G):,} spots', flush=True)

    # hist_intensity - plotted on the full colour-path data with the threshold marked.
    _n_all = len(intensity)
    _n_keep = int((intensity['sum'] >= SUM_THRESHOLD).sum())
    _keep_pct = 100.0 * _n_keep / _n_all
    fig = plt.figure(figsize=(16, 8))
    gs = gridspec.GridSpec(2, 4, height_ratios=[2, 1])
    ax0 = plt.subplot(gs[0, :])
    _pos = intensity['sum'] > 0
    sns.histplot(intensity.loc[_pos, 'sum'], bins=np.logspace(1, np.log10(20000), 250), ax=ax0)
    ax0.set_xscale('log')
    ax0.set_xlim((30, 20000))
    ax0.axvline(SUM_THRESHOLD, color='red', ls='--', lw=2,
                label=f'SUM_THRESHOLD={SUM_THRESHOLD:.0f}  (kept {_n_keep:,} = {_keep_pct:.1f}%)')
    ax0.axvline(_sum_valley, color='green', ls=':', lw=1.5,
                label=f'noise/signal valley={_sum_valley:.0f}')
    ax0.axvline(COLOR_RELIABILITY_FLOOR, color='orange', ls=':', lw=1.5,
                label=f'colour floor={COLOR_RELIABILITY_FLOOR}')
    ax0.legend(fontsize=9)
    ax0.set_title(f'Intensity Sum - {_n_all:,} colour-path points (sum = R+Ye+B, G excluded)')
    for i, channel in enumerate(['chn03', 'chn01', 'chn02', 'chn04']):
        ax = plt.subplot(gs[1, i])
        sns.histplot(intensity.loc[intensity[channel] > 0, channel], bins=300, ax=ax)
        median = intensity.loc[intensity[channel] > 0, channel].median()
        ax.set_xlim((0, 10000))
        ax.set_title(f'{channel}_{median:.0f} (all pts)')
    plt.tight_layout()
    plt.savefig(figure_dir / 'hist_intensity.png')
    plt.close()

    _initial_n = len(intensity)
    intensity = intensity[intensity['sum'] >= SUM_THRESHOLD].copy()
    print(
        f'  intensity sum filter (>= {SUM_THRESHOLD:.0f}): {_initial_n:,} -> {len(intensity):,} '
        f'({100*len(intensity)/_initial_n:.1f}% kept)',
        flush=True,
    )

    intensity['chn01/A'] = intensity['corrected_chn01'] / intensity['csum']
    intensity['chn02/A'] = intensity['corrected_chn02'] / intensity['csum']
    intensity['chn03/A'] = intensity['corrected_chn03'] / intensity['csum']
    intensity['chn04/A'] = intensity['scaled_chn04'] / intensity['sum']
    intensity = intensity[np.isfinite(intensity['chn04/A'])].copy()

    # FRET adjustments. G FRET uses the G-layer's own Ye/A (Scaled_Ye/sum), NOT the
    # rescaled colour Ye/A, so G/A stays fully independent of the colour scaling.
    intensity['chn04/A'] = intensity['chn04/A'] * np.exp(FG * intensity['scaled_chn01'] / intensity['sum'])
    intensity['chn02/A'] = intensity['chn02/A'] * np.exp(FB * intensity['chn04/A'])

    # arcsinh on G
    intensity['chn04/A'] = np.arcsinh(intensity['chn04/A'] / ARCSINH_COFACTOR)

    intensity['sum_scale'] = intensity['chn03/A'] + intensity['chn01/A'] + intensity['chn02/A']
    intensity['chn03/A'] = intensity['chn03/A'] / intensity['sum_scale']
    intensity['chn01/A'] = intensity['chn01/A'] / intensity['sum_scale']
    intensity['chn02/A'] = intensity['chn02/A'] / intensity['sum_scale']

    CD_1_proj = np.array([[-np.sqrt(2)/2], [np.sqrt(2)/2], [0]])
    CD_2_proj = np.array([[-1/2], [-1/2], [np.sqrt(2)/2]])
    RYB_xy_transform = np.concatenate([CD_1_proj, CD_2_proj], axis=1)
    intensity['CD_1'] = intensity[Q_CHNS] @ CD_1_proj
    intensity['CD_2'] = intensity[Q_CHNS] @ CD_2_proj

    fig, ax = plt.subplots(ncols=1, nrows=4, figsize=(7, 5))
    for a, col in zip(ax, ['chn01/A', 'chn02/A', 'chn03/A', 'chn04/A']):
        a.hist(bins=100, x=intensity[col])
        a.set_yscale('log')
    plt.savefig(figure_dir / 'hist_raw.png', dpi=300, bbox_inches='tight')
    plt.close()

    finite_mask = np.isfinite(intensity[['CD_1', 'CD_2', 'chn04/A']].values).all(axis=1)
    intensity = intensity[finite_mask]


    def plot_hist_with_extrema(a, ax=None, bins=100, extrema='max', kde_kws=None):
        if kde_kws is None:
            kde_kws = {'bw_adjust': 0.5}
        sns.histplot(a, bins=bins, stat='count', edgecolor='white', alpha=1, ax=ax,
                     kde=True, kde_kws=kde_kws)
        lines = ax.get_lines()
        if not lines:
            return []
        y = lines[0].get_ydata()
        if extrema == 'max':
            y = -y
        extrema = [float(_/len(y)*(max(a)-min(a))+min(a))
                   for _ in argrelextrema(np.array(y), np.less)[0]]
        for subextrema in extrema:
            ax.axvline(x=subextrema, color='r', alpha=0.5, linestyle='--')
        return extrema


    # EMPIRICAL colour grid: with all 31 codewords printed every grade is populated,
    # so per-channel KDE maxima locate the grades where they actually landed. The
    # theoretical grid (grade k at k/(COLOR_GRADE-1)) is the fallback for a channel
    # that yields the wrong number of maxima.
    THEORY_GRID = [i / (COLOR_GRADE - 1) for i in range(COLOR_GRADE)]
    _plot_sample = intensity.sample(min(len(intensity), 200000), random_state=0)
    fig, ax = plt.subplots(ncols=1, nrows=4, figsize=(7, 7))
    plt.setp(ax, xlim=(-0.2, 1.2))
    Y_maxima = plot_hist_with_extrema(_plot_sample['chn01/A'], ax=ax[0], extrema='max',
                                      kde_kws={'bw_adjust': 1.6})
    B_maxima = plot_hist_with_extrema(_plot_sample['chn02/A'], ax=ax[1], extrema='max',
                                      kde_kws={'bw_adjust': 1})
    R_maxima = plot_hist_with_extrema(_plot_sample['chn03/A'], ax=ax[2], extrema='max',
                                      kde_kws={'bw_adjust': 1})
    plot_hist_with_extrema(_plot_sample['chn04/A'], ax=ax[3], extrema='min',
                           kde_kws={'bw_adjust': 0.8})
    print(f'  empirical colour maxima: Ye={[round(v, 3) for v in Y_maxima]} '
          f'B={[round(v, 3) for v in B_maxima]} R={[round(v, 3) for v in R_maxima]}',
          flush=True)
    _fallback = []
    if len(Y_maxima) != COLOR_GRADE:
        Y_maxima = THEORY_GRID
        _fallback.append('chn01')
    if len(B_maxima) != COLOR_GRADE:
        B_maxima = THEORY_GRID
        _fallback.append('chn02')
    if len(R_maxima) != COLOR_GRADE:
        R_maxima = THEORY_GRID
        _fallback.append('chn03')
    if _fallback:
        print(f'  KDE did not give {COLOR_GRADE} maxima for {_fallback}; '
              f'using theoretical grid {THEORY_GRID} for those channels', flush=True)
    for a in ax:
        a.set_yscale('log')
    plt.savefig(figure_dir / 'hist_chn.png', dpi=300, bbox_inches='tight')
    plt.close()

    # G-layer cut. Fine-bandwidth KDE so a faint layer is not smoothed away (the default
    # bw_adjust=2 merges layers, see exp13/exp15). With GLAYER=2 exactly one cut is needed.
    _g_q05 = float(np.percentile(intensity['chn04/A'], 5))
    _g_q95 = float(np.percentile(intensity['chn04/A'], 95))
    _ga_arr = intensity['chn04/A'].values
    _ga_sub = _ga_arr[:: max(1, len(_ga_arr) // 120000)]
    _xs_g = np.linspace(_g_q05, _g_q95, 500)
    _dens_g = gaussian_kde(_ga_sub, bw_method=0.06)(_xs_g)
    G_minima = list(_xs_g[argrelextrema(_dens_g, np.less)[0]])
    G_minima = [m for m in G_minima if _g_q05 < m < _g_q95]

    minima, layer_diagnostics = choose_g_layer_cuts(_ga_arr, GLAYER)
    # Fallback when the KDE found no valley: a 2-component GMM on G/A gives the
    # equal-posterior boundary.
    if len(minima) < GLAYER - 1:
        _g2 = _GMM(GLAYER, n_init=4, random_state=0).fit(_ga_arr.reshape(-1, 1))
        _grid = np.linspace(_ga_arr.min(), _ga_arr.max(), 4000).reshape(-1, 1)
        _pred = _g2.predict(_grid)
        _bounds = [float(_grid[i, 0]) for i in range(1, len(_grid))
                   if _pred[i] != _pred[i - 1]]
        minima = _bounds[: GLAYER - 1]
        print(f'  G_layer cut from GMM fallback (no KDE valley): {minima}', flush=True)
    if len(minima) < GLAYER - 1:
        raise RuntimeError(
            f'Could not find {GLAYER - 1} G-layer cut point(s); G/A q5={_g_q05:.3f} '
            f'q95={_g_q95:.3f}. Inspect figures/hist_chn.png and set SG explicitly.'
        )
    print(f'  G_layer cut points: {minima} (G/A q5={_g_q05:.3f} q95={_g_q95:.3f})', flush=True)
    minima = list(minima)
    minima.insert(0, intensity['chn04/A'].min() - 0.01)
    minima.append(intensity['chn04/A'].max() + 0.01)
    intensity['G_layer'] = pd.cut(intensity['chn04/A'], bins=minima,
                                  labels=[_ for _ in range(len(minima)-1)],
                                  include_lowest=True, right=False)
    _layer_counts = intensity['G_layer'].value_counts().sort_index()
    print(f'  G_layer occupancy: {dict(_layer_counts)}', flush=True)


    def ybrg_to_rgb(ybr, g=0):
        y, b, r = ybr
        red = y + r
        green = 0.9 * y + 0.2 * g
        blue = b
        return ((red, green, blue) / np.max((red, green, blue))).clip(0, 1)


    # Colour grid in GMM label order (codeword_map.grades_by_slot), so
    # centroid_init_dict[layer][i] is the centroid of label layer*Q_NUM + i + 1.
    GRADES_BY_SLOT = grades_by_slot(COLOR_GRADE)

    centroid_init_dict = dict()
    colormap = dict()
    fig, ax = plt.subplots(nrows=3, ncols=GLAYER, figsize=(20, 10))
    for layer in range(GLAYER):
        data = intensity[intensity['G_layer'] == layer]
        data = data.sample(min(100000, len(data)), random_state=0)
        ax_tmp = ax if GLAYER < 2 else ax[:, layer]
        ax_tmp[0].set_title(f'G_layer{layer}')
        Y_max_l, B_max_l, R_max_l = Y_maxima, B_maxima, R_maxima
        if len(data):
            _y = plot_hist_with_extrema(data['chn01/A'], ax=ax_tmp[0], extrema='max',
                                        kde_kws={'bw_adjust': 0.8})
            _b = plot_hist_with_extrema(data['chn02/A'], ax=ax_tmp[1], extrema='max',
                                        kde_kws={'bw_adjust': 0.9})
            _r = plot_hist_with_extrema(data['chn03/A'], ax=ax_tmp[2], extrema='max',
                                        kde_kws={'bw_adjust': 0.7})
            # Per-layer maxima are preferred; fall back to the pooled ones.
            Y_max_l = _y if len(_y) == COLOR_GRADE else Y_maxima
            B_max_l = _b if len(_b) == COLOR_GRADE else B_maxima
            R_max_l = _r if len(_r) == COLOR_GRADE else R_maxima
        centroid_init_dict[layer] = np.array(
            [[Y_max_l[_ye], B_max_l[_b], R_max_l[_r]] for _ye, _b, _r in GRADES_BY_SLOT]
        )
        color_list = [ybrg_to_rgb(_, g=layer/GLAYER) for _ in centroid_init_dict[layer]]
        colormap[layer] = {layer*Q_NUM + i + 1: color_list[i] for i in range(len(color_list))}
        for a in ax_tmp:
            a.set_yscale('log')
    plt.savefig(figure_dir / 'hist_chn_layer.png', dpi=300, bbox_inches='tight')
    plt.close()

    G_A_max = float(intensity['chn04/A'].max()) * 1.02
    n_cols = 2 + GLAYER
    fig, ax = plt.subplots(nrows=2, ncols=n_cols, figsize=(5 * n_cols + 2, 10))
    _scatter_sample = intensity.sample(min(len(intensity), 400000), random_state=0)
    ax[1, 0].scatter(_scatter_sample['CD_1'], _scatter_sample['chn04/A'], s=s, alpha=alpha,
                     linewidths=None)
    ax[1, 0].set_ylim([-0.2, G_A_max])
    ax[0, 1].scatter(_scatter_sample['CD_2'], _scatter_sample['chn04/A'], s=s, alpha=alpha,
                     linewidths=None)
    ax[0, 1].set_ylim([-0.2, G_A_max])
    ax[0, 0].scatter(_scatter_sample['CD_1'], _scatter_sample['CD_2'], s=s, alpha=alpha,
                     linewidths=None)
    ax[0, 0].set_xlim(XRANGE)
    ax[0, 0].set_ylim(YRANGE)

    for subextrema in minima[1:-1]:
        ax[1, 0].axhline(y=subextrema, color='r', alpha=0.5, linestyle='--')
        ax[0, 1].axhline(y=subextrema, color='r', alpha=0.5, linestyle='--')

    # Every codeword is printed here, so annotate the expected position of all of them.
    for layer in range(GLAYER):
        ax_scatter = ax[0, 2+layer]
        ax_hist = ax[1, 2+layer]
        sub = intensity[intensity['G_layer'] == layer]
        ax_scatter.set_title(f'G={layer}  (n={len(sub):,})')
        _sub_s = sub.sample(min(len(sub), 300000), random_state=0)
        ax_scatter.scatter(_sub_s['CD_1'], _sub_s['CD_2'], s=s, alpha=alpha, linewidths=None)
        ax_scatter.set_xlim(XRANGE)
        ax_scatter.set_ylim(YRANGE)
        for i in range(Q_NUM):
            lbl = layer * Q_NUM + i + 1
            c = centroid_init_dict[layer][i]
            cx, cy = float(c @ CD_1_proj), float(c @ CD_2_proj)
            ax_scatter.plot(cx, cy, 'o', mfc='none', mec='cyan', ms=12, mew=1.2)
            ax_scatter.text(cx, cy + 0.05,
                            f'{code_tag(LABEL_TO_PROBE[lbl])}:{GENES[lbl]}',
                            color='cyan', fontsize=6, ha='center')

        x, y = sub['CD_1'], sub['CD_2']
        if len(sub):
            hist, xedges, yedges = np.histogram2d(x, y, bins=bins)
            percentile = np.percentile(hist, percentile_thre)
            ax_hist.hist2d(x, y, bins=bins, vmax=percentile,
                           range=[XRANGE, YRANGE], cmap='inferno')
        ax_hist.set_xlim(XRANGE)
        ax_hist.set_ylim(YRANGE)
    plt.savefig(figure_dir / 'ColorSpace_3view.png', dpi=300, bbox_inches='tight')
    plt.close()

    params = {
        "PRISM_PANEL": PRISM_PANEL,
        "GLAYER": GLAYER,
        "COLOR_GRADE": COLOR_GRADE,
        "Q_CHNS": Q_CHNS,
        "Q_NUM": Q_NUM,
        "XRANGE": XRANGE,
        "YRANGE": YRANGE,
        "s": s,
        "alpha": alpha,
        "percentile_thre": percentile_thre,
        "bins": bins,
        "CD_1_proj": CD_1_proj.tolist(),
        "CD_2_proj": CD_2_proj.tolist(),
        "centroid_init_dict": centroid_init_dict,
        "colormap": colormap,
        "PANEL": PANEL,
        "LABEL_TO_PROBE": LABEL_TO_PROBE,
        "GENES": GENES,
        "PURE_G_PROBE": PURE_G_PROBE,
        "PURE_G_RATIO": PURE_G_RATIO,
        "SG": SG,
        "SUM_THRESHOLD": float(SUM_THRESHOLD),
        "G_THRESHOLD": float(G_THRESHOLD),
        "CT": CT,
        "FG": FG,
        "FB": FB,
        "ARCSINH_COFACTOR": ARCSINH_COFACTOR,
        "colour_maxima": {"chn01": [float(v) for v in Y_maxima],
                          "chn02": [float(v) for v in B_maxima],
                          "chn03": [float(v) for v in R_maxima]},
        "G_layer_cuts": [float(m) for m in minima[1:-1]],
        "n_detected": int(_n_all + len(intensity_G)),
        "n_pure_g": int(len(intensity_G)),
    }
    with open(work_dir / 'params.yaml', 'w') as f:
        params['GENOTYPE'] = context.panel_id
        params['CLASSES'] = context.classes
        params['confidence_threshold'] = context.options.get('confidence_threshold', .8)
        yaml.safe_dump(plain(params), f, sort_keys=False)

    intensity.to_csv(work_dir / 'intensity_preprocessed.csv')
    intensity_G.to_csv(work_dir / 'intensity_G.csv')
    print(f'  wrote intensity_preprocessed.csv ({len(intensity):,} spots)', flush=True)

