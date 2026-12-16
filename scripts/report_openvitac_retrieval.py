"""Aggregate the paired retrieval interventions. All effects are within-replay differences."""
import argparse
import json
from pathlib import Path

import numpy as np

from action_diagnostics import save_json
from openvitac_fm import TASKS, sha
from openvitac_retrieval import CODES, MODES, SEEDS, metrics, run_directory, screen_effect


def contrasts(errors):
    result = {'query_swap':errors['q_other']-errors['native'],
              'residual_swap':errors['r_other']-errors['native']}
    if 'q_same' in errors:
        result.update(query_class=errors['q_other']-errors['q_same'],
                      residual_class=errors['r_other']-errors['r_same'],
                      target_mask=errors['target']-errors['foil'],
                      swapped_mask=errors['q_other_target']-errors['q_other_foil'])
        result['interaction'] = result['target_mask']-result['swapped_mask']
    return result


def groups(ids,labels):
    subsets = {'all':np.ones(len(ids),dtype=bool)}
    if (labels>=0).all():
        subsets.update(early=ids[:,1]<32, turn=(ids[:,1]>=76)&(ids[:,1]<92),
                       yellow=labels==0,blue=labels==1)
    return subsets


def summarize(root,task,source,seeds=SEEDS):
    path = source/CODES[task]
    design = json.loads((path/'design.json').read_text())
    if design['assignment_sha256']!=sha(path/'windows.npz'):
        raise ValueError('changed donor assignment')
    with np.load(path/'windows.npz') as z:
        ids,labels,y = z['ids'],z['labels'],z['target']
        dist = {k:z[k] for k in z.files if k.startswith('distance_')}
        for key in z.files:
            if key.startswith('donor_'):
                assert not set(z[key][:,0]) & set(ids[:,0])
                np.testing.assert_array_equal(z[key][:,1],ids[:,1])
    subsets = groups(ids,labels)
    out = dict(design=design, seeds=list(seeds), subsets={})
    for k,index in subsets.items():
        out['subsets'][k] = dict(windows=int(index.sum()),episodes=len(np.unique(ids[index,0])),
                donor_z_rms={n:float(v[index].mean()) for n,v in dist.items()})
    effects = {}
    for mode in MODES:
        rows,attention,checks = [],[],[]
        for seed in seeds:
            prefix = path/f'{mode}_s{seed}'
            m = json.loads(prefix.with_suffix('.json').read_text())
            if (m['mode']!=mode or m['seed']!=seed or m['task']!=task
                    or m['arrays']!=sha(prefix.with_suffix('.npz'))
                    or m['weights']!=sha(run_directory(root,task,mode,seed)/'policy.pt')):
                raise ValueError(f'intervention metadata mismatch at {prefix}')
            checks.append(m)
            with np.load(prefix.with_suffix('.npz')) as arrays:
                errors = {key:metrics(arrays[key],y)['joint16'] for key in design['cases']}
                att = {key:arrays[key].astype('d').mean(0) for key in arrays.files if key not in errors}
            if mode=='parallel':
                np.testing.assert_array_equal(errors['native'],errors['q_other'])
                np.testing.assert_array_equal(att['other_video_tv'],0)
            rows.append(errors)
            attention.append(att)
        stacked = {k:np.stack([s[k] for s in rows]) for k in rows[0]}
        effects[mode] = contrasts(stacked)
        att = {k:np.stack([s[k] for s in attention]) for k in attention[0]}
        out[mode+'_replay'] = checks
        for k,index in subsets.items():
            out['subsets'][k][mode] = dict(
                rmse_mrad={n:float(np.sqrt(v[:,index].mean())) for n,v in stacked.items()},
                effects_mrad2={n:screen_effect(v[:,index],ids[index,0])
                               for n,v in effects[mode].items()},
                attention={n:screen_effect(v[:,index],ids[index,0]) for n,v in att.items()})
    if 'interaction' in effects['hybrid']:
        joint = effects['hybrid']['interaction']-effects['parallel']['interaction']
        for k,index in subsets.items():
            out['subsets'][k]['interaction_minus_parallel'] = screen_effect(joint[:,index],ids[index,0])
    print(task,{k:round(v['mean'],4) for k,v in
                out['subsets']['all']['hybrid']['effects_mrad2'].items()},flush=True)
    return out


def figure(architecture, probes, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    style={'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
           'font.size':11,'axes.titlesize':13,'axes.labelsize':11,'axes.titlepad':12,
           'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#333333',
           'axes.axisbelow':True,'axes.linewidth':.8,'pdf.fonttype':42,'hatch.linewidth':1.2}
    tasks=['weight_classify','hardness_classify','pull_drawer']
    names=['Weight','Hardness','Drawer']
    colors=['#728994','#BD4935','#21776F']
    with plt.rc_context(style):
        fig,axes=plt.subplots(1,3,figsize=(12.5,4.4),gridspec_kw={'width_ratios':[1.35,1,1]})
        fig.subplots_adjust(left=.068,right=.984,bottom=.245,top=.83,wspace=.38)
        labels=['(a)  Adding tactile query modulation','(b)  Swapping direct touch','(c)  Swapping query touch']
        for ax,title in zip(axes, labels):
            ax.set_title(title,loc='left')
            ax.grid(axis='y',ls='--',c='#e4e4e4',lw=.8)
            ax.axhline(0,lw=.9,color='#333333',zorder=2)
            ax.yaxis.set_major_locator(MaxNLocator(6))
        a=axes[0]
        for i,t in enumerate(tasks):
            row=architecture[t]['summary']['joint16']
            by_seed=row['per_seed_rmse']
            gains=100*(1-np.array(by_seed['hybrid'])/np.array(by_seed['parallel']))
            a.bar(i,row['error_reduction_pct'],width=.62,color=colors[0],edgecolor='white',hatch='//',zorder=2)
            a.scatter(i+np.array([-.15,0,.15]),gains,s=27,color='#233945',edgecolors='white',lw=.5,zorder=3)
        a.set_ylabel('16-step joint RMSE reduction (%)')
        a.set_xticks(range(3),names)
        bound=max(5.,max(abs(x) for x in a.get_ylim()))
        a.set_ylim(-bound,bound)
        for ax,key,color in zip(axes[1:],('residual_swap','query_swap'), colors[1:]):
            rows=[probes[t]['subsets']['all']['hybrid']['effects_mrad2'][key] for t in tasks[:2]]
            values=np.array([r['mean'] for r in rows])
            ci=np.array([r['crossed_ci95'] for r in rows]).T
            ax.bar([0,1],values,width=.56,color=color,edgecolor='white',hatch='//',zorder=2)
            ax.errorbar([0,1],values,yerr=np.abs(ci-values[None]),fmt='o',ms=4,
                        elinewidth=1.2,capsize=4,color='#1f303b',zorder=4)
            ax.set_xticks([0,1],names[:2])
            ax.set_xlim(-.55,1.55)
            ax.set_ylabel('Change in joint MSE (mrad²)')
            if key=='query_swap':
                limit=1.28*np.max(np.abs(ci))
                ax.set_ylim(-limit,limit)
            else:
                ax.set_ylim(0,ci.max()*1.25)
            for i,v in enumerate(values):
                ax.annotate(format(v,'.3f' if key=='query_swap' else '.2f'),(i,ci[1,i]),
                            xytext=(0,6),textcoords='offset points',ha='center',color=color,fontweight='bold')
        fig.text(.067,.09,'(a)  Bars pool squared errors before taking the root. Dots show paired training seeds 0, 1 and 2 from left to right.',size=10)
        fig.text(.067,.043,'(b–c)  Hybrid model, opposite-class tactile donor. Whiskers resample training seeds and validation episodes. The two panels use different scales.',size=10)
        for ext in ('pdf','png'):
            with (directory/f'casr_retrieval.{ext}').open('xb') as f:
                fig.savefig(f,format=ext,dpi=300,facecolor='white')
        plt.close(fig)


def main():
    from openvitac_retrieval import summarize_task
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--figures',type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    arch={t:summarize_task(args.root,t) for t in TASKS}
    save_json(args.out/'sim07.json',dict(tasks=arch,units='mrad and opening fraction',
              gains='parallel MSE minus hybrid MSE, pooled over seeds and windows',
              intervals='2000 paired episode draws, crossed also resamples paired training seeds'))
    rows={t:summarize(args.root,t,args.root/'sim08') for t in TASKS}
    save_json(args.out/'sim08.json',dict(tasks=rows, units='mrad^2 contrasts, mrad RMSE, TV in [0,1]',
              branch='swap - native, class = other - same',
              mask='target - foil, interaction = mask(true) - mask(other query)',
              pairing='same noise, state and original video on one replay device within seed'))
    figure(arch,rows,args.figures or args.out)


if __name__=='__main__':
    main()
