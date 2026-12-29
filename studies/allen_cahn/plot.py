"""Generate the panels of Figure 16 from archived measurements, entirely offline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import _mathtext

if hasattr(_mathtext, "SHRINK_FACTOR"):
    _mathtext.SHRINK_FACTOR = .85
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parent
IN = ROOT / 'data'

BLUE, TEAL, RUST, PLUM = '#284e8a', '#0c8177', '#c65217', '#7d5290'
mpl.rcParams.update({
    'font.family':'STIXGeneral', 'mathtext.fontset':'stix', 'font.size':11,
    'axes.titlesize':11.5, 'xtick.labelsize':10.5, 'ytick.labelsize':10.5,
    'pdf.fonttype':42, 'axes.linewidth':.6, 'xtick.major.size':2.6, 'ytick.major.size':2.6,
    'xtick.major.width':.55, 'ytick.major.width':.55, 'axes.spines.top':False,
    'axes.spines.right':False, 'axes.labelcolor':'#1c273c', 'text.color':'#1c273c',
    'axes.edgecolor':'#788696', 'xtick.color':'#283245', 'ytick.color':'#283245',
    'legend.frameon':False, 'axes.axisbelow':True})


def geom(a):
    return np.exp(np.log(a).mean(axis=0))


def curve(record):
    values = np.sqrt(np.array(record['err2']) / record['den2'])
    assert values.shape == (51,) and np.isfinite(values).all() and values.min() > 0
    return values


def allen(OUT):
    key = 'bendJfinal1200'
    q = json.loads((IN / f'section_{key}.json').read_text())
    arr = IN / f'section_{key}.npz'
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(arr) == q['array'] and q['frame'] == [0,25,50]
    pub = json.loads((IN / 'published3.json').read_text())['models']['c0']
    assert q['network'] == pub['prediction']
    with np.load(arr, allow_pickle=False) as ar:
        fields = {k: ar[k].astype(float) for k in ('reference', 'Fixed', 'SFR')}
    assert fields['reference'].shape == (3,129,129)
    hist = {}
    for method in ['Fixed', 'SFR']:
        paths = sorted((IN / 'allen' / key).glob(method + '_*.json'))
        assert len(paths) == 10
        checks = json.loads((paths[0].parent / 'complete.json').read_text())['records']
        assert all(digest(p) == checks[p.stem] for p in paths)
        records = [json.loads(p.read_text()) for p in paths]
        assert all(r['status']=='completed' and r['raw_sha']==q['hashes'][r['task']['id']]
                   for r in records)
        hist[method] = geom([curve(r) for r in records])
        print(method, hist[method][[0,25,50]])
    hist['CA-Resample'] = curve(pub)
    fig = plt.figure(figsize=(8.5, 5.36))
    w, h = .232, .232*8.5/5.36
    x = [.055, .319]
    y = [.58, .086]
    for i in range(5):
        r, c = divmod(i, 3)
        xx = [x[0]+.038, x[1]+.038, .621][c] if not r else x[c]
        ax = fig.add_axes([xx,y[r],w,h])
        ax.set_xticks([-1,0,1])
        ax.set_yticks([-1,0,1])
        if c:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel('$y$', rotation=0, labelpad=4)
        if r:
            ax.set_xlabel('$x$', labelpad=.8)
        if not r:
            f, title = fields['reference'][i], ['$t=0$', '$t=0.5$', '$t=1$'][i]
            opts = dict(cmap='RdBu_r', vmin=-1, vmax=1)
        else:
            k = ['Fixed','SFR'][c]
            f, title = fields[k], k + ' at $t=1$'
            assert (f > 0).all()
            opts = dict(cmap='magma', norm=LogNorm(1e-5,1.))
        ax.set_title(f'({chr(97+i)})  {title}', pad=3.3)
        im = ax.imshow(f.T, origin='lower', extent=(-129/128,129/128)*2,
                       interpolation='nearest', **opts)
        ax.set(xlim=(-1,1), ylim=(-1,1))
        for spine in ax.spines.values():
            spine.set_visible(True)
        if i in (2,4):
            bar = fig.colorbar(im,cax=fig.add_axes([xx+w+.016,y[r],.011,h]),
                               ticks=[-1,-.5,0,.5,1] if not r else 10.**np.arange(-5,1))
            bar.ax.yaxis.set_minor_locator(NullLocator())
            bar.outline.set_visible(False)
    ax = fig.add_axes([.688,y[1],.267,h])
    ax.set_title(r'(f)  $E_i$ on the full cube', pad=3.3)
    for name, col, ls in [('Fixed',BLUE,'--'),('SFR',TEAL,'-'),('CA-Resample',RUST,'-.')]:
        ax.semilogy(np.linspace(0,1,51), hist[name], color=col, ls=ls, label=name, lw=1.65)
    ax.set(xlim=(0,1), ylim=(4.e-5,.11))
    ax.set_xticks([0,.5,1],['0','0.5','1'])
    ax.set_xlabel('$t$', labelpad=.8)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis='y', color='#dce3ea', lw=.6)
    ax.legend(loc='upper left',fontsize=9.5,handlelength=2.15,handletextpad=.5,
              labelspacing=.24,borderaxespad=.08,frameon=True,framealpha=.94,edgecolor='none')
    for label in ax.get_legend().get_texts():
        label.set_fontsize(10.2)
    fig.savefig(OUT / 'Figure_16.pdf', bbox_inches='tight', pad_inches=.025, dpi=600,
                metadata={'Creator':'Matplotlib', 'CreationDate':None, 'ModDate':None})
    plt.close(fig)



if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, default=IN, help='Directory containing the section file and allen/ runs.')
    args = p.parse_args()
    IN = args.data.resolve()
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        p.error('Choose an output folder outside this study.')
    out.mkdir(parents=True, exist_ok=True)
    allen(out)
