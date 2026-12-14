"""Optional figure from the published sweep. Requires matplotlib."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent/'results'


def load(file, **filters):
    with (ROOT/file).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filters.items())]


def main():
    plt.rcParams.update({'font.family': ['Liberation Serif', 'DejaVu Serif'],
                         'font.size': 10, 'axes.edgecolor': '#425462', 'axes.linewidth': .7,
                         'svg.fonttype': 'path', 'svg.hashsalt': 'corekv-sim-01'})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.12))
    fig.subplots_adjust(left=.101, right=.985, top=.753, bottom=.20, wspace=.26)
    bw = load('summary.csv', budget_pct=50)
    repl = load('sensitivity.csv', mid_pct=5, extra_pct=0)
    for ax, data, key, xs, title, label in (
        (axes[0], bw, 'gbps', [25,50,100,200], '(a) 10% replaced at refresh', 'Shared egress (Gbps)'),
        (axes[1], repl, 'churn_pct', [10,50,100], '(b) 50 Gbps shared egress',
         'Copies replaced at refresh (%)')):
        for mode, name, color, marker, style in (
                ('clear','Clear and resend','#526573','s','--'),
                ('incremental','In-round updates','#2762ad','o','-'),
                ('retained','Cross-round retention','#ad4717','^','-')):
            d = {int(r[key]):float(r['coverage_pct']) for r in data if r['mode']==mode}
            ax.plot(xs, [d[k] for k in xs], label=name, color=color, marker=marker,
                    markersize=5.4 if mode=='retained' else 4.6, lw=1.55, ls=style,
                    markerfacecolor='white' if mode=='retained' else color, markeredgewidth=1.1)
        if key == "gbps":
            ax.set_xscale("log", base=2)
        ax.set_xticks(xs, xs)
        ax.margins(x=.055)
        ax.set_ylim(39,105)
        ax.set_yticks([40,60,80,100])
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis='y', color='#dce2e9', lw=.7)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=10.5, pad=7)
        ax.set_xlabel(label)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('KV copy coverage')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='upper center',
               frameon=False, bbox_to_anchor=(.52,.997), columnspacing=1.7)
    fig.savefig(ROOT/'coverage.svg', metadata={'Date':None})


if __name__ == '__main__':
    main()
