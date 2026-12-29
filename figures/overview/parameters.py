"""Figures 14 and 15 from the per-seed kappa and sigma studies."""
import argparse,json,zlib
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import rcParams
import matplotlib.pyplot as plt
import matplotlib._mathtext as mathtext  # Match the text scaling of this edition.
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
root=Path(__file__).resolve().parents[2]
generated=root/'generated'
rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9,
    'axes.titlesize':9.5,'axes.labelsize':9,'xtick.labelsize':8.6,'ytick.labelsize':8.6,
    'pdf.fonttype':42,'axes.linewidth':.55,'xtick.major.size':2.4,'ytick.major.size':2.4,
    'xtick.major.width':.5,'ytick.major.width':.5,'axes.spines.top':False,'axes.spines.right':False,
    'text.color':'#1c273c','axes.labelcolor':'#1c273c','axes.edgecolor':'#788696',
    'xtick.color':'#283245','ytick.color':'#283245','legend.frameon':False})
col=['#284e8a','#c65217','#0c8177']
syms=['o','s','^']

def kappa():
    folder=root/'experiments/results/sdtm'
    D=json.loads(zlib.decompress((folder/'residual_sweep.z').read_bytes()))
    records=[]
    for r in D['rows']:
        cfg=r['config']
        assert cfg['steps']==r['step'] and r['status']=='completed'
        k=np.sqrt(1+float(cfg['backend'].split('relative')[-1]))
        assert k in (10,30,100,300,1000) and r['updates']>0
        records.append((cfg['problem'],cfg['width'],cfg['seed'],k,r['avg_kept']/cfg['width'],r['updates'],r['est']))
    T=pd.DataFrame(records,columns=['problem','width','seed','k','fraction','updates','est'])
    assert T.shape==(75,7) and not T.duplicated(['problem','seed','k']).any()
    T.to_csv(generated/'sec6/kappa.csv',index=False)
    f,axs=plt.subplots(3,3,figsize=(6.40,3.58),sharex=True)
    f.subplots_adjust(left=.106,right=.987,bottom=.126,top=.913,hspace=.16,wspace=.39)
    for j,case in enumerate(['burgers','ac','transport']):
        ts=T[T.problem==case]
        m=int(ts.width.iloc[0])
        assert m==[500,250,250][j]
        axs[0,j].set_title(['Burgers','Allen–Cahn','Transport'][j]+r', $M='+str(m)+'$',pad=5)
        for i,k in enumerate(['fraction','updates','est']):
            ax=axs[i,j];ax.spines[['top','right']].set_visible(False)
            x=np.arange(5);ax.set_xlim(-.35,4.35)
            ax.axvspan(1.74,2.26,color='#e9eef3',lw=0)
            ax.set_xticks(x,['10','30','100','300','1000'])
            ax.grid(axis='y',color='#e2e8ec',lw=.49)
            Y=ts.pivot(index='seed',columns='k',values=k).to_numpy()
            assert Y.shape==(5,5)
            if i==2:
                ax.set_yscale('log')
                ax.set_ylim([(2.1e-9,2.e-8),(1.e-8,.19),(1.e-7,3.e-4)][j])
                ticks=[[3e-9,6.e-9,1.2e-8],[1e-7,1e-5,1e-3,1e-1],[1e-6,1e-5,1e-4]][j]
                if j==0:
                    ax.set_yticks(ticks,[r'$3\!\times\!10^{-9}$',r'$6\!\times\!10^{-9}$',r'$1.2\!\times\!10^{-8}$'])
                else:ax.set_yticks(ticks)
                ax.yaxis.set_minor_locator(NullLocator())
                for a,row in enumerate(Y):
                    ax.scatter(x+.047*(a-2),row,s=9,fc='white',ec='#6b7e91',lw=.54,zorder=2)
                mean=np.exp(np.log(Y).mean(axis=0))
                ax.set_xlabel(r'$\kappa$',labelpad=.5)
                assert np.min(Y)>ax.get_ylim()[0] and np.max(Y)<ax.get_ylim()[1]
            else:
                mean=Y.mean(axis=0)
                if i==0:
                    ax.set_ylim(.22,.88);ax.set_yticks([.3,.5,.7])
                    if np.max(mean)>.88 or np.min(mean)<.22: ax.set_ylim(.08,1.0)
                else:
                    ax.set_ylim(0,max(mean)*1.18)
                    ax.yaxis.set_major_locator(plt.MaxNLocator(3,integer=True,prune='upper'))
            ax.plot(x,mean,'-o',color=col[[0,2,1][i]],markersize=4,lw=1,mew=.45,mec='white',zorder=3)
            if j==0:ax.set_ylabel([r'$p/M$','Updates',r'$E_{\rm st}$'][i],labelpad=2.5)
            ax.tick_params(axis='both',pad=1.5,labelsize=8.)
    f.align_ylabels(axs[:,0]);return f

def sigma():
    dataf=pd.read_csv(generated/'sec6/sigma_runs.csv')
    f,axes=plt.subplots(1,3,figsize=(6.25,1.97))
    f.subplots_adjust(left=.086,right=.985,bottom=.216,top=.763,wspace=.48)
    for j,(ax,(eq,k,title)) in enumerate(zip(axes,[('burgers','est',r'(a)  Burgers, $E_{\rm st}$'),('front','est',r'(b)  Moving layers, $E_{\rm st}$'),('front','dx_est',r'(c)  Moving layers, $E_{\rm st}^x$')])):
        v=dataf[dataf.problem==eq].pivot(index='seed',columns='factor',values=k)
        Y=v[[.5,1.,2.]].to_numpy()
        assert Y.shape==(5,3)
        ax.set_yscale('log')
        ax.set_xticks(range(3),['0.5','1','2'])
        ax.set_xlabel(r'$\sigma/\sigma_0$',labelpad=0)
        ax.set_title(title,pad=5)
        ax.set_xlim(-.15,2.15)
        ax.set_ylim([(1.4e-9,1.45e-5),(2e-6,2.7e-4),(1.8e-4,2.6e-2)][j])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(pad=1.5)
        ax.grid(axis='y',lw=.45,color='#dbe1ec')
        for i,yr in enumerate(Y):
            ax.plot(range(3),yr,lw=.74,color='#7892a6',marker='o',ms=3.15,mew=.65,mfc='white',mec='#4d718a')
        ax.plot(range(3),np.exp(np.mean(np.log(Y),axis=0)),lw=1.15,color=col[1],marker='D',ms=3.4,mew=.42,mec='white',zorder=4)
    f.legend(handles=[Line2D([],[],marker='o',ms=3.2,mfc='white',mew=.62,color='#4d718a',lw=.75,label='Individual seed'),Line2D([],[],marker='D',ms=3.1,color=col[1],lw=1.1,label='Geometric mean')],loc='upper center',bbox_to_anchor=(.5,1.046),ncol=2,fontsize=8.5,handlelength=1.8,handletextpad=.46)
    return f

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    for number,draw in ((14,kappa),(15,sigma)):
        mathtext.SHRINK_FACTOR = .81 if number==14 else .84
        fig=draw()
        fig.savefig(out/f'Figure_{number}.pdf',metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)
