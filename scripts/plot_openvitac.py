"""Make reproducible offline validation figures from the verified prediction arrays."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

# Adapted from the line_training_curve style. Colours are shared across panels.
PURPLE = '#5B0DAD'
TEAL = '#137D81'
BLUE = '#3D78C2'
INK = '#1B2842'
WARM = '#BD531D'
GREY = '#657187'
TASKS = [('pd','Pull Drawer'), ('hc','Hardness Classify'), ('wc','Weight Classify')]
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial'],
                     'text.usetex':False,'axes.edgecolor':'#465975','axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':INK,'axes.titlecolor':INK,
                     'text.color':INK,'axes.unicode_minus':True})


def panel(ax, ticks, xlab, ylab):
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0],ticks[-1])
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel(xlab,fontsize=10)
    ax.set_ylabel(ylab,fontsize=10)
    ax.tick_params(direction='out',length=4,width=.8,labelsize=9)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.9)


def make(title, subtitle):
    fig, axes = plt.subplots(2,3,figsize=(13.1,7.9))
    fig.subplots_adjust(left=.075,right=.977,top=.812,bottom=.132,wspace=.31,hspace=.60)
    fig.text(.021,.947,title,fontsize=19,weight='bold')
    fig.text(.021,.902,subtitle,fontsize=11,color=GREY)
    return fig, axes


def legend(ax, curves):
    handles = [Line2D([0],[0],color=c,ls=l,lw=1.8,label=n) for n,c,l in curves]
    ax.legend(handles=handles,loc='best',fontsize=8,frameon=True,facecolor='white',
              edgecolor='#B5BED0',framealpha=.94,borderpad=.45,handlelength=2.2)


def save(fig, path, caption):
    if path.exists():
        raise FileExistsError(path)
    fig.text(.022,.030,caption,color=GREY,fontsize=9.4)
    fig.savefig(path,dpi=300,facecolor='white')
    plt.close(fig)
    print(path)


def replay(root, out):
    fig, axes = make('Can the model continue a motion without new observations?',
                     'OpenViTac  /  State-only FM-DiT  /  48 frames at 60 Hz  /  A new 16-frame block is sampled every 8 frames.')
    x = np.arange(49)
    for col,(code,title) in enumerate(TASKS):
        with np.load(root/'rollout48'/f'{code}.npz') as d:
            ids = d['ids']
            rows = np.flatnonzero(ids[:,0]==ids[0,0])
            i = rows[len(rows)//2]
            y = d['target'][i,:,:7]
            j = int(np.ptp(y,axis=0).argmax())
            now = d['history'][i,-1,j]
            gt = np.r_[0,y[:,j]-now]*1000
            draws = (d['pred'][:,i,:,j]-now)*1000
            draws = np.pad(draws,((0,0),(1,0)))
        a,b = axes[:,col]
        a.set_title(f'{title}   /   joint {j+1}',loc='left',fontweight='bold',fontsize=12,pad=8)
        for split in range(8,48,8):
            a.axvline(split,ls=':',c='#B9C1D2',lw=1,zorder=1)
        a.axhline(0,color=BLUE,lw=1.4,ls='--')
        a.plot(x,gt,color=INK,lw=2.5,zorder=4)
        for other in draws[1:]:
            a.plot(x,other,color=PURPLE,lw=1,alpha=.25)
        a.plot(x,draws[0],color=PURPLE,lw=2,ls='--',zorder=5)
        panel(a,range(0,49,8),'Frames from start','Displacement (mrad)')
        if col==0:
            legend(a,[('Demonstration',INK,'-'),('FM-DiT, draw 1',PURPLE,'--'),('Hold',BLUE,'--')])
        r = json.loads((root/'rollout48'/f'{code}.json').read_text())['all']
        b.set_title(f"All validation starts   /   n = {r['windows']}",loc='left',fontsize=11.5,
                    fontweight='bold',pad=8)
        for key,colour,style in [('hold',BLUE,'--'),('linear4',TEAL,'-.'),('fm',PURPLE,'-')]:
            b.plot(x,np.r_[0,r[key]['joint']['curve']]*1000,c=colour,ls=style,lw=2)
        b.set_ylim(bottom=0)
        panel(b,range(0,49,8),'Prediction horizon (frames)','Joint RMSE (mrad)')
        if col==0:
            legend(b,[('FM-DiT',PURPLE,'-'),('Hold',BLUE,'--'),('Constant velocity',TEAL,'-.')])
    save(fig,out/'openvitac_rollout.png',
         'Top rows use the middle start in the first validation episode and its largest-excursion joint. Faint lines show three other draws. No physics or new sensor inputs.')


def drawer(root, out):
    fig, axes = make('Pull Drawer   /   Where does the error come from?',
                     '10 validation episodes  /  2,306 windows  /  Four paired draws per window  /  Each forecast uses 16 future states.')
    styles = [('vision','Visual query',INK,'-.'),('query','Tactile query',PURPLE,'-'),
              ('loop','Looped, fixed',TEAL,'--')]
    results = json.loads((root/'paired_validation.json').read_text())['pull_drawer']
    raw = {}
    for k, _, _, _ in styles:
        with np.load(root/f'pd_full_{k}'/'val.npz') as d:
            raw[k] = ((d['pred'].astype('d')-d['target'][None])**2)[...,:7].mean((0,3))
            ids, c = d['ids'],d['cond']
    stable = (c[:,7]<.25) & (np.abs(c[:,23])<.02)
    phases = [('all','All windows',np.ones(len(c),bool)),
              ('grasp_proxy','Small, stable grip',stable),('other_windows','Remaining windows',~stable)]
    for j, (group,label,mask) in enumerate(phases):
        a,b = axes[:,j]
        a.set_title(f"{label}   /   n = {mask.sum():,}",loc='left',fontweight='bold',fontsize=12,pad=8)
        b.set_title('16-step error by episode',loc='left',fontweight='bold',fontsize=11,pad=8)
        rows = []
        for i,(k,_,color,ls) in enumerate(styles):
            curve = np.sqrt(raw[k][mask].mean(0))*1000
            a.plot(np.arange(1,17),curve,color=color,lw=2,ls=ls)
            episode = np.array([np.sqrt(raw[k][mask & (ids[:,0]==eid)].mean())*1000
                                for eid in np.unique(ids[:,0])])
            rows.append(episode)
            b.scatter(np.full(len(episode),i),episode,fc='white',ec=color,s=20,zorder=3)
            pooled = results[group]['joints']['chunk']['rmse'][k]*1000
            np.testing.assert_allclose(pooled,np.sqrt(np.mean(curve**2)),rtol=1e-6)
            b.scatter(i,pooled,marker='D',s=40,c=color,zorder=4)
            b.text(i,.97,f'{pooled:.3f}',transform=b.get_xaxis_transform(),color=color,
                   fontsize=10.5,fontweight='bold',ha='center',va='top')
        for row in np.array(rows).T:
            b.plot(range(3),row,color='#A4B1C5',lw=1,alpha=.72,zorder=1)
        a.set_ylim(bottom=0)
        panel(a,[1,4,8,12,16],'Prediction horizon (frames)','Joint RMSE (mrad)')
        panel(b,[0,1,2],'','Joint RMSE (mrad)')
        b.set_xticklabels(['Visual','Tactile','Looped'])
        b.set_xlim(-.32,2.32)
        lo, hi = np.min(rows),np.max(rows)
        b.set_ylim(max(0.,lo-.12*(hi-lo)),hi+.24*(hi-lo))
        if j==0:
            legend(a,[(label_,color,ls) for _,label_,color,ls in styles])
    save(fig,out/'openvitac_drawer.png',
         'Diamonds show pooled RMSE. Grey lines connect the same episode. A small, stable opening is a proxy for grasping. Each panel uses its own scale.')


def comparison(root, out):
    fig, axes = make('What changes when the policy sees video and touch?',
                     'OpenViTac  /  80 training and 10 validation episodes per task  /  16 future states  /  Lower error is better.')
    labels = [('State only',INK,'-.'),('State + video',BLUE,'--'),('State + video + touch',PURPLE,'-')]
    x = np.arange(1,17)
    for col,(code,title) in enumerate(TASKS):
        a,b = axes[:,col]
        a.set_title(title,loc='left',fontweight='bold',fontsize=12,pad=8)
        ref = None
        for mode,(_,c,ls) in zip(('abs','v','vt'),labels):
            with np.load(root/f'{code}_full_{mode}'/'val.npz') as d:
                if ref is None:
                    ref = d['ids'].copy()
                np.testing.assert_array_equal(d['ids'],ref)
                err = (d['pred'].astype('d')-d['target'][None])**2
            a.plot(x,np.sqrt(err[...,:7].mean((0,1,3)))*1000,color=c,ls=ls,lw=2.)
            b.plot(x,np.sqrt(err[...,7].mean((0,1)))*100,color=c,ls=ls,lw=2.)
        panel(a,[1,4,8,12,16],'Prediction horizon (frames)','Joint RMSE (mrad)')
        panel(b,[1,4,8,12,16],'Prediction horizon (frames)','Grip RMSE (% of full opening)')
        b.set_title(f'{len(ref):,} validation windows',loc='left',fontweight='bold',fontsize=11,pad=8)
        a.set_ylim(bottom=0)
        b.set_ylim(bottom=0)
        if col==0:
            legend(a,labels)
    save(fig,out/'openvitac_inputs.png',
         'Each point pools squared errors over four draws and matched windows before taking the square root. The curves describe trajectory prediction only.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--figure',choices=['replay','comparison','drawer','both','all'],default='all')
    a = p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.figure in ('replay','both','all'):
        replay(a.root,a.out)
    if a.figure in ('comparison','both','all'):
        comparison(a.root,a.out)
    if a.figure in ('drawer','all'):
        drawer(a.root,a.out)
