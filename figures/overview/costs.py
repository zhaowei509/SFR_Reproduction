"""Figures 24 and E.1, using the same verified series as the table checks."""
import argparse, csv
from pathlib import Path
from statistics import geometric_mean,mean
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as mathtext  # Match the text scaling of this edition.
from matplotlib.ticker import NullLocator
import numpy as np
generated=Path(__file__).resolve().parents[2]/'generated'

def read(name):
    with (generated/name).open(newline='') as src:
        return list(csv.DictReader(src))

ink, blue, amber, grey = "#232937", "#0072B2", "#C34909", "#677486"
mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.titlesize": 9.2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": grey, "axes.linewidth": .5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.major.size": 2.3, "ytick.major.size": 2.3, "xtick.major.width": .5,
    "ytick.major.width": .5, "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42})



def cost():
    rows = []
    for v in read('sec6/trajectory_metrics.csv'):
        if v["batch"]=="followup19/cost19test":
            eq,arm,seed,index=v['id'].split('_')
            method={'fixed':'Fixed','fft':'FFT-R','omp':'SFR'}[arm]
            rows.append(dict(problem=eq,method=method,est=v['recalculated_est'],
                             seconds=v['recorded_seconds']))
    fig, axes = plt.subplots(1, 2, figsize=(4.78, 2.25))
    fig.subplots_adjust(left=.105, right=.98, top=.86, bottom=.216, wspace=.31)
    for k, ax in enumerate(axes):
        eq = ["Burgers", "Transport"][k]
        limits = [(25.4, 34.05), (19.65, 28.1)][k]
        ax.set_yscale("log")
        ax.set(xlim=limits, ylim=[(1.3e-9, 1.75e-6), (1.05e-7, 4.1e-3)][k],
               xticks=[[26,28,30,32,34], [20,22,24,26,28]][k])
        ax.set_title(eq, pad=5)
        ax.set_xlabel("Elapsed time (s)", labelpad=1.6)
        if k == 0:
            ax.set_ylabel(r"$E_{\mathrm{st}}$", labelpad=1)
        ax.yaxis.set_minor_locator(NullLocator())
        for bound in [(1.e-6, 1.e-8), (2.e-3, 1.e-6)][k]:
            ax.axhline(bound, lw=.68, color=grey, ls=(0,(3,2.6)))
        for i, (name, color, mark) in enumerate([("Fixed", ink, "o"), ("FFT-R", amber, "s"), ("SFR", blue, "D")]):
            sub = [v for v in rows if v["problem"] == eq.lower() and v["method"] == name]
            assert len(sub)==5
            x, y = [[float(v[f]) for v in sub] for f in ("seconds", "est")]
            ax.scatter(x, y, color=color, s=10, marker=mark, alpha=.43, linewidth=0)
            ax.scatter([mean(x)], [geometric_mean(y)], color=color, s=27, marker=mark,
                       edgecolor="white", linewidth=.55)
            pos = [[(27,4.9e-7), (32.1,4.35e-8), (28.1,3.4e-9)],
                   [(20.9,6.8e-5), (23.55,1.75e-5), (25.05,3.05e-7)]][k][i]
            ax.text(*pos, name, color=color, ha="center", va="center", fontsize=8.4)
    return fig

BLUE, TEAL, RUST, PLUM = '#284e8a', '#0c8177', '#c65217', '#7d5290'
STYLE = ({
    'font.family':'STIXGeneral', 'mathtext.fontset':'stix', 'font.size':11,
    'axes.titlesize':11.5, 'xtick.labelsize':10.5, 'ytick.labelsize':10.5,
    'pdf.fonttype':42, 'axes.linewidth':.6, 'xtick.major.size':2.6, 'ytick.major.size':2.6,
    'xtick.major.width':.55, 'ytick.major.width':.55, 'axes.spines.top':False,
    'axes.spines.right':False, 'axes.labelcolor':'#1c273c', 'text.color':'#1c273c',
    'axes.edgecolor':'#788696', 'xtick.color':'#283245', 'ytick.color':'#283245',
    'legend.frameon':False, 'axes.axisbelow':True})



def periodic():
    series=read('periodic_comparison.csv')
    fig, axs = plt.subplots(1,2,figsize=(8.6,2.95),sharey=True)
    fig.subplots_adjust(bottom=.195,top=.89,left=.076,right=.99,wspace=.10)
    for dim, ax in enumerate(axs, 2):
        ax.set_title(['(a)  Periodic square','(b)  Periodic cube'][dim-2],pad=5)
        ax.set(xscale='log',yscale='log',xlim=(1,4000),ylim=(.025,23))
        for name, col, symbol in [('Fixed',BLUE,'s'),('SFR',TEAL,'D')]:
            a, = [a for a in series if a['method']==name and int(a['dim'])==dim]
            x,e = float(a['seconds']),float(a['est'])
            ax.plot(x,e*100,symbol,c=col,ms=6)
            ax.annotate(name,(x,e*100),xytext=(7,0),textcoords='offset points',
                        va='center',color=col)
        for width,col,mark,ls in ([(1024,RUST,'o','-')] if dim==2 else
                                   [(512,RUST,'o','-'),(1280,PLUM,'^','--')]):
            dat = [a for a in series if a['method']=='PINN' and int(a['width'])==width and int(a['dim'])==dim]
            assert [int(a['adam_steps']) for a in dat] == [50000,100000,200000,250000,300000]
            x = np.array([float(a['seconds']) for a in dat])
            e = np.array([float(a['est'])*100 for a in dat])
            ax.plot(x,e,ls=ls,marker=mark,c=col,ms=4.8,lw=1.4,markeredgewidth=.6,
                    markeredgecolor='white')
            idx = 1
            ax.annotate(r'PINN $3\times '+str(width)+'$', (x[idx],e[idx]),
                        xytext=(5 if width == 1280 else -8,0),textcoords='offset points',
                        ha='left' if width == 1280 else 'right',va='center',color=col)
        ax.set_yticks([.1,1,10],['0.1','1','10'])
        ax.set_xticks([1,10,100,1000],['1','10','100','1000'])
        ax.set_xlabel('Time (s)',labelpad=1.5)
        ax.grid(axis='y', color='#dce3ea', lw=.65)
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_minor_locator(NullLocator())
    axs[0].set_ylabel(r'$E_{\mathrm{st}}$ (%)', labelpad=2)
    return fig

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    mathtext.SHRINK_FACTOR = .79
    cost().savefig(out/'Figure_24.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close('all')
    mpl.rcdefaults()
    mpl.rcParams.update(STYLE)
    mathtext.SHRINK_FACTOR = .81
    periodic().savefig(out/'Figure_E_1.pdf',bbox_inches='tight',pad_inches=.035,
                       metadata={'CreationDate':None,'ModDate':None})
    plt.close('all')
