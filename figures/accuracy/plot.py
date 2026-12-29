"""Redraw the layer, update history and gradient plots from the stored trajectories."""
import argparse
import json
import os
from pathlib import Path
import zlib

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'

import h5py
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, LogLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'experiments' / 'cross'
ARC = ROOT / 'experiments' / 'results' / 'sdtm'
WIDE = {'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9,
    'axes.titlesize':9.5,'axes.labelsize':9,'xtick.labelsize':8.6,'ytick.labelsize':8.6,
    'pdf.fonttype':42,'axes.linewidth':.55,'xtick.major.size':2.4,'ytick.major.size':2.4,
    'xtick.major.width':.5,'ytick.major.width':.5,'axes.spines.top':False,'axes.spines.right':False,
    'text.color':'#1c273c','axes.labelcolor':'#1c273c','axes.edgecolor':'#788696',
    'xtick.color':'#283245','ytick.color':'#283245','legend.frameon':False}
NARROW = {
    'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
    'font.size':9,'axes.labelsize':9,'axes.titlesize':9.4,'axes.titleweight':'normal',
    'legend.fontsize':8.3,'xtick.labelsize':8,'ytick.labelsize':8,
    'axes.linewidth':.55,'xtick.major.width':.5,'ytick.major.width':.5,
    'xtick.major.size':2.2,'ytick.major.size':2.2,'xtick.minor.size':1.2,'ytick.minor.size':1.2,
    'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
    'xtick.direction':'out','ytick.direction':'out','axes.edgecolor':'#303030',
    'axes.labelcolor':'#191919','text.color':'#191919','legend.frameon':False,
    'legend.handlelength':2.3,'legend.handletextpad':.45,
    'grid.color':'#d6d7da','grid.linewidth':.4,'lines.solid_capstyle':'round',
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','path.simplify':True,'path.simplify_threshold':.01}
width=4.78
ink, blue, red = '#232937', '#0072B2', '#C34909'


def read_study(key):
    data = json.loads(zlib.decompress((ARC / (key + '.z')).read_bytes()))
    plan = json.loads((SRC / (key + '.json')).read_bytes())
    seeds = plan['seeds']
    rows = data['rows']
    assert len(set(seeds)) == len(seeds) == 10
    assert len({r['id'] for r in rows}) == len(rows) == (90 if key == 'main500' else 60)
    assert all(r['status'] == 'completed' and r['config']['width'] == 500 for r in rows)
    return data, seeds


def save(fig, out, i):
    path = out / f'Figure_{i}.pdf'
    fig.savefig(path, metadata={'Creator': 'Matplotlib', 'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    print(path.name)


def grid(ax):
    ax.grid(which='major', axis='y')
    ax.tick_params(pad=2.5)


def geomean(a):
    assert np.isfinite(a).all() and (a > 0).all()
    return np.exp(np.log(a).mean(axis=0))


def flow(x, t):
    xi = np.pi * (x - 0.5 * t)
    s, c = np.sin(xi), np.cos(xi)
    h = np.exp(-8 * t)
    d = s*s + h*c*c
    return s / np.sqrt(d), np.pi * h * c / d**1.5


def profiles(out, records, seeds, maps):
    """Figure 3. Check the spatial RMS norms against the ten underlying runs."""
    groups = {}
    plan = json.loads((SRC / 'maps_layers.json').read_bytes())
    rows = {r['id']: r for r in records['rows']}
    x=-1+(np.arange(4096)+.5)/2048
    styles=[('fixed','Fixed','#232937',(0,(2.3,1.4))),('fft','FFT-R','#c34909',(0,(5,1.8))),('omp','SFR','#0072b2','-')]
    lines=[(r'$0$','#37485c',(0,(1.3,1.35))),(r'$t_*/2$','#a76912',(0,(4,1.7))),(r'$t_*$','#05766b','-')]
    f,axes=plt.subplots(2,3,figsize=(6.32,3.34))
    f.subplots_adjust(left=.084,right=.976,bottom=.13,top=.834,hspace=.605,wspace=.188)
    for i,(case,problem,label) in enumerate([('Bt500','burgers','Burgers'),('At500','ac','Allen–Cahn'),('Tt500','transport','Transport')]):
        methods={}
        ax,bx=axes[:,i]
        pc=x if i<2 else x-np.sign(x)
        idx=np.argsort(pc)
        np.testing.assert_array_equal(pc[idx],x)
        end=50 if i==0 else 100
        times=[0,end/200,end/100]
        if i<2:
            path = ROOT / 'experiments' / 'solver' / ('reference.h5', 'ac_reference.h5')[i]
            with h5py.File(path, 'r') as ref:
                np.testing.assert_array_equal(ref['x'][:], x)
                v = ref['truth'][:, [0, end//2, end]].T
        else:
            h=np.exp(-1.5*np.pi*np.asarray(times)[:,None])
            v=h*np.sin(np.pi*x)/(np.cos(.5*np.pi*x)**2+(h*np.sin(.5*np.pi*x))**2)
        np.testing.assert_allclose(np.linalg.norm(v,axis=1),np.asarray(records['norm'][problem])[[0,end//2,end]],rtol=1.e-12)
        ax.set_title('('+chr(97+i)+')  '+label+'  '+r'$(t_*=%g)$'%(times[-1]),pad=4)
        ax.axvspan(-.05,.05,color='#dfe6ee',lw=0,zorder=-1)
        for s,(lab,c,ls) in enumerate(lines):
            ax.plot(x,v[s,idx],lw=1.12 if s==2 else .95,color=c,ls=ls,label=r'$t=$'+lab)
        ax.set(xlim=(-1,1),ylim=(-1.12,1.12),xticks=[-1,0,1],yticks=[-1,0,1])
        ok=abs(x)<.05
        for suffix,name,c,ls in styles:
            key=case+'_'+suffix
            rr=plan[key]
            assert rr['cases']==[case+'_'+str(s)+'_'+suffix for s in seeds]
            np.testing.assert_array_equal(maps[key+'_seeds'],seeds)
            runs=[rows[n] for n in rr['cases']]
            assert all(v['status']=='completed' and v['config']['width']==500 for v in runs)
            rms=maps[key][rr['output'].index(end)]
            np.testing.assert_allclose(rms@rms,np.mean([r['err'][end]**2 for r in runs]),rtol=2.e-11)
            methods[suffix] = runs
            assert abs(pc[rms.argmax()]) <= .05
            bx.plot(x[ok],rms[idx][ok],ls=ls,color=c,lw=1.15 if suffix=='omp' else 1.,label=name)
        limits = []
        for fft, sfr in zip(methods['fft'], methods['omp']):
            assert fft['initial'] == sfr['initial'] and fft['config']['seed'] == sfr['config']['seed']
            last, scale = fft['fft_changes'][-1]
            assert scale == fft['config']['cap'] and all(v < scale for _, v in fft['fft_changes'][:-1])
            limits.append(last / fft['config']['steps'])
        groups[case] = (methods, limits)
        bx.set_yscale('log')
        bx.set(xlim=(-.05,.05),ylim=(1.7e-10,.21),yticks=10.**np.arange(-9,0,2),xticks=[-.05,0,.05])
        bx.yaxis.set_minor_locator(NullLocator())
        bx.xaxis.set_major_formatter(lambda v,_:('%g'%v).replace('-','−'))
        for a in [ax,bx]:
            a.tick_params(pad=2.1,labelleft=i==0)
            a.grid(axis='y',lw=.38,color='#d3dbe2')
        bx.set_xlabel([r'$x$',r'$x$',r'$\xi$'][i],labelpad=1.)
    axes[0,0].set_ylabel(r'$u(x,t)$',labelpad=2)
    axes[1,0].set_ylabel('RMS error',labelpad=1.6)
    for j in range(2):
        f.legend(*axes[j,0].get_legend_handles_labels(),ncols=3,loc='upper center',bbox_to_anchor=(.527,[1.008,.484][j]),
                 handletextpad=.4,handlelength=1.95,columnspacing=2.1,fontsize=9,borderpad=.2)
    save(f, out, 3)
    return groups


def history(out, groups, records):
    """Figure 4. All curves and bands use the same ten seeds as Figure 3."""
    t = np.arange(101)/100
    names = ['Fixed', 'FFT-R', 'SFR']
    methods=['fixed','fft','omp']
    styles=[(ink,(0,(1.6,1.5))),(red,(0,(4,1.55))),(blue,'-')]
    legend=[Line2D([0],[0],color=col,ls=ls,lw=1.12)for col,ls in styles]
    band='#dce0e4'
    fig,axs=plt.subplots(2,3,figsize=(width,3.07),sharex='col',sharey='row',
                         gridspec_kw={'height_ratios':[1.74,1]})
    fig.subplots_adjust(left=.126,right=.981,bottom=.137,top=.795,wspace=.17,hspace=.12)
    for i,((b,(runs,limits)),title) in enumerate(zip(groups.items(),['Burgers','Allen–Cahn','Transport'])):
        top,bot=axs[:,i]
        for ax in (top,bot):
            ax.axvspan(min(limits),max(limits),color=band,lw=0,zorder=-1)
            grid(ax); ax.set_xlim(0,1)
        top.set_title('('+chr(97+i)+')  '+title,fontsize=9.6,pad=5)
        top.set_yscale('log')
        top.set_ylim(1.1e-14,.09)
        top.set_yticks([1.e-12,1.e-9,1.e-6,1.e-3])
        top.yaxis.set_minor_locator(NullLocator())
        bot.set_xticks([0,.5,1],['0','0.5','1'])
        bot.set_yticks([0,30,60]); bot.set_ylim(-2.7,74)
        bot.set_xlabel(r'$t$',labelpad=1)
        for m,(col,ls) in zip(methods,styles):
            run=runs[m]
            norm=records['norm'][run[0]['config']['problem']]
            e=np.array([r['err']for r in run])/norm
            ql,qh=np.quantile(e,[.25,.75],axis=0)
            kwargs=dict(color=col,ls=ls,lw=1.14 if m=='omp' else .98)
            top.fill_between(t,ql,qh,color=col,alpha=.135,lw=0)
            top.plot(t,geomean(e),**kwargs)
            if m!='fixed':
                N=run[0]['config']['steps']
                steps=np.arange(N+1)
                cum=np.mean([np.searchsorted(r['steps_updated'],steps,side='right')for r in run],axis=0)
                assert cum[-1]==np.mean([r['updates'] for r in run])
                bot.step(steps/N,cum,where='post',**kwargs)
    axs[0,0].set_ylabel(r'$E_i$',labelpad=.3)
    axs[1,0].set_ylabel('Updates',labelpad=6.2)
    fig.legend(legend+[Patch(color=band,lw=0)],names+['Last FFT-R reset (range)'],
        loc='upper center',bbox_to_anchor=(.51,1.005),ncol=4,fontsize=8.7,
        handlelength=1.75,handletextpad=.4,columnspacing=1.17)
    save(fig, out, 4)


def fronts(out):
    """Figure 5. Moving reaction layers from the closed form in Example 4."""
    rate = 4.0
    t = np.array([0., .5, 1.])
    positions = 0.5*t
    x = np.linspace(-1., 1., 4097)
    u, ux = flow(x[None, :], t[:, None])
    i = np.searchsorted(x, positions)
    assert np.array_equal(x[i], positions)
    np.testing.assert_allclose(u[:, 0], u[:, -1], atol=2.e-14)
    np.testing.assert_allclose(u[np.arange(3), i], 0., atol=1.e-14)
    np.testing.assert_allclose(ux[np.arange(3), i], np.pi*np.exp(rate*t), rtol=1.e-14)
    np.testing.assert_allclose(abs(ux).max(axis=1), np.pi*np.exp(rate*t), rtol=1.e-14)
    np.testing.assert_allclose(u[0], np.sin(np.pi*x), atol=1.e-14)
    fig, axes = plt.subplots(1,3,sharey=True,figsize=(width,1.78))
    fig.subplots_adjust(left=.096,right=.98,top=.798,bottom=.233,wspace=.19)
    for ax,time,xc,y in zip(axes,t,positions,u):
        ax.axhline(0., color='#9fa9b5', ls=(0,(2.5,2.2)), lw=.55)
        ax.plot(x,y, color=blue, lw=1.24)
        ax.plot(xc,0., 'o',ms=4.35,markeredgewidth=.7,markeredgecolor='white',
                markerfacecolor=red, zorder=3)
        ax.set(xlim=(-1,1), ylim=(-1.12,1.12), xticks=[-1,0,1], yticks=[-1,0,1])
        ax.set_title(r'$t=%g$'%time, pad=4.2, fontsize=10)
        ax.tick_params(pad=2.4)
        ax.set_xlabel(r'$x$',labelpad=.5)
    axes[0].set_ylabel(r'$u(x,t)$',labelpad=1.7)
    save(fig, out, 5)


def gradients(out):
    """Figure 6. Use the original per-time norms for values and spatial derivatives."""
    d, seeds = read_study('grad500')
    integrate = getattr(np, 'trapezoid', None) or np.trapz
    styles=[('fixed','Fixed','#232937',(0,(2.5,1.4))),('fft','FFT-R','#c34909',(0,(5,1.8))),('omp','SFR','#0072b2','-')]
    f,axes=plt.subplots(2,2,figsize=(5.55,3.52),sharex=True)
    f.subplots_adjust(left=.10,right=.978,bottom=.126,top=.834,hspace=.35,wspace=.298)
    t=np.arange(101)/100
    for i,(case,which) in enumerate([('Ft500','Moving layers'),('Ht500','Hamilton–Jacobi')]):
        for j,prop in enumerate(['','dx_']):
            ax=axes[i,j]
            ax.set_title('('+chr(97+2*i+j)+')  '+(which if not j else 'Spatial derivative'),pad=3.5,loc='left')
            for q,(arm,name,c,ls) in enumerate(styles):
                rows=sorted([v for v in d['rows'] if v['id'].startswith(case+'_') and v['id'].endswith('_'+arm)],key=lambda v:v['config']['seed'])
                assert len(rows)==10 and all(v['status']=='completed' for v in rows)
                assert {r['config']['seed'] for r in rows} == set(seeds)
                norm=np.array(d[prop+'norm'][rows[0]['config']['problem']])
                err=np.array([v[prop+'err'] for v in rows])
                est=np.sqrt(integrate(err**2,axis=1)/integrate(norm**2))
                np.testing.assert_allclose(est,[v[prop+'est'] for v in rows],rtol=1.e-11)
                e=err/norm
                m=np.exp(np.log(e).mean(0))
                l,h=np.quantile(e,[.25,.75],axis=0)
                ax.fill_between(t,l,h,color=c,lw=0,alpha=.136)
                ax.plot(t,m,color=c,lw=1.18 if q==2 else .98,ls=ls,label=name)
                if i==0 and q==2:
                    k=int(est.argmax())
                    assert rows[k]['config']['seed']==485701
                    ax.plot(t,e[k],color='#0072b2',alpha=.78,lw=.77,ls=(0,(1.3,1.5)),label='SFR, seed 485701')
            ax.set_xlim(0,1)
            ax.set_xticks([0,.25,.5,.75,1])
            ax.tick_params(pad=2)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:'%g'%x))
            ax.set_ylabel([r'$E_i$',r'$E^x_i$'][j],labelpad=1.4)
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(LogLocator(numticks=5))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis='y',color='#d6d7da',lw=.4)
            if i:ax.set_xlabel(r'$t$',labelpad=1)
    f.legend(*axes[0,0].get_legend_handles_labels(),bbox_to_anchor=(.54,1.009),
             loc='upper center',ncols=4,columnspacing=1.45,handletextpad=.48,fontsize=9)
    save(f, out, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O to keep consistency checks enabled.')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records, seeds = read_study('main500')
    # Use the original subscript/superscript size on Matplotlib versions that expose this option.
    mathtext = getattr(mpl, '_mathtext', None)
    if hasattr(mathtext, 'SHRINK_FACTOR'):
        mathtext.SHRINK_FACTOR = 0.82
    with mpl.rc_context(WIDE):
        with np.load(ARC / 'analyses' / 'maps_layers.npz', allow_pickle=False) as maps:
            groups = profiles(out, records, seeds, maps)
        gradients(out)
    with mpl.rc_context(NARROW):
        history(out, groups, records)
        fronts(out)


if __name__ == '__main__':
    main()
