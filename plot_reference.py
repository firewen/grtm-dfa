"""Plot the packaged accepted table; never run a solver."""
import argparse
import csv
from pathlib import Path
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from grtm import ROOT, hv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('runs/reference.png'))
    args = p.parse_args()
    with (ROOT / 'reference/accepted.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), constrained_layout=True)
    for ax, model in zip(axes.flat, sorted({r['model'] for r in rows})):
        group = sorted((r for r in rows if r['model']==model), key=lambda r:float(r['f']))
        f = [float(r['f']) for r in group]
        for part, label, style, color in [('total','Total','-','#254b70'),
                                         ('surface','Surface','--','#39896a'),
                                         ('body','Body',':','#c27832')]:
            y = []
            for r in group:
                v = [float(r[part+'_'+k]) for k in ('Hpsv','Hsh','Vpsv')]
                y.append(hv(v) if v[2] and (v[0]+v[1])/v[2]>0 else math.nan)
            ax.loglog(f,y,style,color=color,lw=1.5,label=label)
        ax.set(title=model.replace('_',' '), xlabel='Frequency (Hz)', ylabel='H/V (two horizontal components)')
        ax.grid(which='major',alpha=.18)
    axes.flat[-1].axis('off')
    handles,labels=axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles,labels,loc='center',frameon=False,fontsize=13)
    fig.suptitle('GRTM-DFA: accepted reference curves')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=220)
    plt.close(fig)
    print(args.output)


if __name__=='__main__':
    main()
