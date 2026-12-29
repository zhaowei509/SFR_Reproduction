"""Fig. 1 evaluates the analytic pulse. Fig. 2 is a schematic with illustrative coordinates."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
mpl.rcParams.update({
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
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','path.simplify':True,'path.simplify_threshold':.01})
width=4.78
ink='#232937';blue='#0072B2';red='#C34909';teal='#007A60';plum='#905188'

def grid(ax):
    ax.grid(which='major',axis='y')
    ax.tick_params(pad=2.5)

def pulse():
    """Exact solution of u_t - x u_x = 0 with Gaussian initial data."""
    x = np.linspace(-2.,2.,8001)
    factors = np.array([1.,10.,100.])
    u = np.exp(-(factors[:,None]*x[None,:])**2)
    assert np.all(u[:,len(x)//2] == 1.)
    for k, a in enumerate(factors):
        np.testing.assert_allclose(u[k,np.isclose(abs(x),1/a)],np.exp(-1.),atol=3e-14,rtol=0.)
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(width,2.03))
    fig.subplots_adjust(left=.094,right=.966,top=.728,bottom=.19,wspace=.16)
    palette = [(ink,(0,(1.6,1.45))), (red,(0,(4.4,1.5))), (blue,'-')]
    labels = [r'$t=0$',r'$t=\log 10$',r'$t=\log 100$']
    for ax,extent,title in zip(axes,[2.,.05],['(a)  Solution profiles','(b)  Near the origin']):
        for y, (color, ls), label in zip(u,palette,labels):
            ax.plot(x,y,color=color,ls=ls,lw=1.16,label=label)
        ax.set(xlim=(-extent,extent),ylim=(-.03,1.07),xticks=[-extent,0,extent],yticks=[0,.5,1])
        ax.xaxis.set_major_formatter(lambda v,_: ('%g'%v).replace('-','−'))
        ax.yaxis.set_major_formatter(lambda v,_: '%g'%v)
        grid(ax)
        ax.set_xlabel(r'$x$',labelpad=.8)
        ax.set_title(title,pad=3.8)
    axes[0].set_ylabel(r'$u(x,t)$',labelpad=1.3)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center', bbox_to_anchor=(.524,1.02),
               ncol=3,fontsize=8.6,columnspacing=1.7,handlelength=2.35)
    return fig

def draw():
    W,H=width*72,106
    fig=plt.figure(figsize=(W/72,H/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(0,H))
    ax.axis('off')
    blue='#005b91'
    orange='#cb5317'
    slate='#667887'
    # Keep the locations fixed across all three views of the same parameter plane.
    kept=np.array([[15,44],[37,15],[55,54],[75,28]])
    other=np.array([[9,14],[24,28],[31,58],[42,39],[54,25],[61,8],[76,57],[84,12]])
    shifts=(((5,14),(-9,-8),(13,-3)), ((-13,-3),(7,11)), ((11,6),), ((-10,9),(8,-11)))
    def dot(points,marker,fc,ec,s,z=3):
        ax.scatter(*np.asarray(points).T,marker=marker,s=s,color=fc,edgecolors=ec,linewidths=.86,zorder=z)
    def label(x,y,s,size=9.4,color=ink):
        ax.text(x,y,s,ha='center',va='center',fontsize=size,color=color)
    for i,(x,title) in enumerate(zip([6,127,248],
              [r'Fit on $\mathcal{D}^{-}$',r'OMP selection',r'Refit on $\mathcal{D}^{+}$'])):
        origin=np.array([x,15])
        label(x+45,99,title,9.6)
        ax.plot([x,x,x+90],[83,15,15],lw=.55,color='#9aa5ac',solid_capstyle='butt')
        if i==0:
            label(x-2,87,r'$a$',8.9)
            label(x+91,10,r'$w$',8.9)
            dot(np.vstack((kept,other))+origin,'o','white',slate,20)
        if i==1:
            dot(other+origin,'o','white','#c0c8cf',18)
            dot(kept+origin,'o',blue,blue,24)
        if i==2:
            for parent,steps in zip(kept+origin,shifts):
                children=parent+np.array(steps)
                for c in children:
                    ax.plot(*np.vstack((parent,c)).T,lw=.68,color='#97a3ae',zorder=1)
                dot(children,'D',orange,'white',24)
            dot(kept+origin,'o',blue,blue,24)
    for x in (111.5,232.5):
        ax.add_patch(FancyArrowPatch((x-10,49),(x+10,49),arrowstyle='-|>',
                      mutation_scale=7,linewidth=.8,color=ink,shrinkA=0,shrinkB=0))
    label(51,5.5,r'$M$ features',8.7)
    label(172,5.5,r'$p$ retained',8.7,blue)
    label(265.5,5.5,r'$p$ retained',8.5,blue)
    label(288,5.5,r'$+$',8.5)
    label(317,5.5,r'$(M-p)$ new',8.5,orange)
    return fig

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    out=parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    for i,fn in enumerate((pulse, draw),1):
        fig=fn()
        fig.savefig(out/f'Figure_{i}.pdf', metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)
