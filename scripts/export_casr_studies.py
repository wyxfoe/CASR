"""Export aggregate evidence and generate paper figures without consulting test data.

Use --data to render the published tables on a machine without models or raw data.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

INK, MUTED, GRID = '#222933','#4c5864','#dce0e3'
BLUE, ORANGE, RED = '#344d59','#ff946f','#d00000'
SIM = ('pull_drawer','hardness_classify','weight_classify')
REAL = ('cap','draw','dispense','gauze')
NAMES = ('Cap','Draw liquid','Dispense','Gauze')
FONT = ['DejaVu Sans','Droid Sans Fallback']
STYLE = {'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
         'mathtext.fontset':'stix','axes.spines.top':False,'axes.spines.right':False,
         'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':INK,'font.size':11.6,
         'axes.linewidth':.75,'hatch.color':'white','hatch.linewidth':1.15,
         'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'pdf.compression':9}


def collect(sim,fr,out):
    study = sim/'vq_multitask_v1'
    grid = sim/'crossed/weight_v1/models/components_1217/report_03'
    paths = {'training.csv':grid/'components.csv','training.json':grid/'contrasts.json',
             'training_full.json':grid/'summary.json','boundaries.csv':fr/'segments.csv',
             'fr3.csv':fr/'dit_report/results.csv','fr3.json':fr/'dit_report/summary.json',
             'fr3_loop.csv':fr/'loop_report/results.csv','fr3_loop.json':fr/'loop_report/summary.json',
             'policies.csv':study/'policy_report/results.csv','policies.json':study/'policy_report/summary.json',
             'policy_seeds.csv':study/'policy_report/per_seed.csv','encoders.csv':study/'policy_report/encoders.csv',
             'transfer.csv':study/'crossed_report/results.csv','transfer.json':study/'crossed_report/summary.json',
             'paths.json':study/'path_report/summary.json'}
    out.mkdir(exist_ok=False,parents=True)
    for f,path in paths.items():
        if path.suffix not in ('.csv','.json'):
            raise ValueError(path)
        shutil.copyfile(path,out/f)
    hashes = {f:hashlib.sha256((out/f).read_bytes()).hexdigest() for f in paths}
    with (out/'sha256.json').open('x') as dest:
        print(json.dumps(hashes,indent=2),file=dest)


def evidence(root):
    raw = {}
    for name,checksum in json.loads((root/'sha256.json').read_text()).items():
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=checksum:
            raise ValueError(name)
        with path.open() as f:
            raw[name] = json.load(f) if name.endswith('.json') else list(csv.DictReader(f))
    checks = [len(raw['training.csv']),len(raw['policies.json']['weights']),
              len(raw['transfer.json']['checkpoints']),len(raw['transfer.csv']),
              len(raw['fr3.csv']),len(raw['fr3_loop.csv']),len(raw['paths.json']['shared'])]
    if checks!=[62,93,78,26,36,24,2]:
        raise ValueError(f'incomplete study {checks}')
    return raw


def style(ax,title,unit):
    ax.set_axisbelow(True)
    ax.grid(axis='y',ls='--',color=GRID,lw=.8)
    ax.set_ylabel(unit,labelpad=5)
    ax.tick_params(length=3,pad=5)
    ax.text(.5,1.21,title,fontsize=14,fontweight='bold',transform=ax.transAxes,ha='center')


def legend(ax,n):
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.014),ncol=n,frameon=False,
              handlelength=1.4,handletextpad=.42,columnspacing=1.1,fontsize=10.8,borderpad=0)


def grouped(ax,labels,items,top,decimals=0):
    x = np.arange(len(labels))
    width = .79/len(items)
    colors = ['#a9b4ba',RED] if len(items)==2 else ['#a9b4ba',ORANGE,RED]
    for j,(name,values) in enumerate(items):
        middle = x+(j-(len(items)-1)/2)*width
        ax.bar(middle,values,width=width,label=name,color=colors[j],edgecolor='white',linewidth=.6,
               hatch='//' if j==len(items)-1 else None)
        for xp,v in zip(middle,values):
            ax.annotate(f'{v:.{decimals}f}',(xp,v),xytext=(0,3),textcoords='offset points',
                        fontsize=10 if len(items)==2 else 9.3,ha='center')
    ax.set_ylim(0,top)
    ax.set_xticks(x,labels)
    if top==84:
        ax.set_yticks([0,18,36,54,72])
    legend(ax,len(items))


def points(ax,x,stats,label,color=RED,marker='o',fmt='mean',bounds='ci95'):
    v = np.asarray([s[fmt] for s in stats])
    low,high = np.asarray([s[bounds] for s in stats]).T
    ax.errorbar(x,v,yerr=np.stack([v-low,high-v]),label=label,ls='',marker=marker,
                color=color,markersize=6,elinewidth=1.6,capsize=4,capthick=1.4)


def multitask(axes,r):
    a,b = axes
    d = r['policies.json']
    m = d['estimates']['macro']
    style(a,'(a)  Tasks sharing one policy','Mean joint RMSE (mrad)')
    grouped(a,['1 task','2 tasks','3 tasks'],
            [(n,[m[f'{i}_query_{k}']['rmse']['joint_mrad']['mean'] for i in range(1,4)])
             for n,k in [('Continuous AE','ae'),('VQ-VAE','vq')]],7.45,2)
    style(b,'(b)  Quantization gap with three tasks','VQ minus AE RMSE (mrad)')
    stats = [d['contrasts'][t]['3_query_vq_minus_3_query_ae']['joint_mrad'] for t in (*SIM,'macro')]
    b.axhline(0,color=BLUE,lw=1)
    points(b,np.arange(4),stats,'Paired difference with 95% interval')
    b.set_xticks(np.arange(4),['Drawer','Hardness','Weight','Mean'])
    b.set(xlim=(-.48,3.48),ylim=(-.48,2.08),yticks=[0,.5,1,1.5,2])
    for i,q in enumerate(stats):
        b.annotate(f"{q['mean']:+.3f}",(i,q['ci95'][1]),ha='center',xytext=(0,6),
                   textcoords='offset points',fontsize=10.5)
    legend(b,1)


def transfer(axes,r):
    a,b = axes
    d = {(q['site'],q['mode'],q['view']):q for q in r['transfer.csv']}
    style(a,'(a)  Frozen tactile representation','Correct layout pairs out of 72')
    grouped(a,['AE','AE + codes','VQ pre','VQ-VAE'],
            [(name,[int(d[s,m,v]['pairs']) for v in ('ae','post','pre','vq')])
             for name,s,m in [('Parallel','block1','parallel'),('Query','block1','query'),
                              ('Loop refresh','loop_refresh','query')]],84)
    style(b,'(b)  Continuous AE under substitutions','Correct layout pairs out of 72')
    grouped(b,['Native','Touch','Video','Keys','Values'],
            [(n,[int(d[s,'query','ae'][k]) for k in ('pairs','touch_pairs','video_pairs','key_pairs','value_pairs')])
             for n,s in [('Query','block1'),('Loop refresh','loop_refresh')]],84)


def training(axes,r):
    a,b = axes
    m = {(q['mode'],q['protocol']):int(q['both_of_72']) for q in r['training.csv'] if q['site']=='block1'}
    style(a,'(a)  Training components after block 1','Correct layout pairs out of 72')
    grouped(a,['FM','No τ = 0','Indep. ε','No penalty','Full'],
            [(name,[m[name.lower(),o] for o in ('fm','group011','group101','group110','factorial')])
             for name in ('Parallel','Hybrid','Query')],84)
    p = r['training.json']['probes']
    style(b,'(b)  Replaying the looped policy','Correct layout pairs out of 72')
    grouped(b,['Native','Keys','Values','Uniform','Flip read'],
            [(n,[round(p[k][t]['both_layouts']*72) for t in ('native','key','value','uniform','flip_read')])
             for n,k in [('Fixed','loop_fixed_query'),('Refresh','loop_refresh_query')]],84)


def real(axes,r):
    a,b = axes
    m = {(q['task'],q['mode']):float(q['joint_mrad']) for q in r['fr3.csv']}
    style(a,'(a)  FR3 command prediction','Joint RMSE (mrad)')
    grouped(a,NAMES,[(n,[m[t,n.lower()] for t in REAL]) for n in ('Ridge','Vision','Query')],31,1)
    style(b,'(b)  Matched reduction in RMSE','RMSE reduction (%)')
    b.axhline(0,color='#515962',lw=.9)
    for j,(doc,k,name) in enumerate([('fr3','vision_minus_query','Query vs. Vision'),
                                   ('fr3_loop','loop_fixed_minus_loop_refresh','Refresh vs. Fixed')]):
        stats = [r[doc+'.json']['tasks'][t]['contrasts'][k]['joint'] for t in REAL]
        points(b,np.arange(4)+(-.11 if j==0 else .11),stats,name,(BLUE,RED)[j],('s','o')[j],
               'gain_pct','gain_pct_ci95')
    b.set_xticks(np.arange(4),NAMES)
    b.set(xlim=(-.48,3.48),ylim=(-7,5),yticks=[-6,-4,-2,0,2,4])
    legend(b,2)


def paths(axes,r):
    a,b = axes
    p = r['paths.json']
    style(a,'(a)  Touch substitutions in Hybrid','Change in mean RMSE (mrad)')
    a.axhline(0,lw=.8,color=BLUE)
    for j,(name,view) in enumerate([('Continuous AE','ae'),('VQ-VAE','vq')]):
        stats = p['shared'][view]['scores']['macro']
        effects = [stats[k+'_minus_hybrid']['joint_mrad'] for k in ('query','direct','both')]
        points(a,np.arange(3)+(-.12 if j==0 else .12),effects,name,(BLUE,RED)[j],('s','o')[j])
    a.set_xticks(np.arange(3),['Query path','Direct path','Both paths'])
    a.set(xlim=(-.42,2.42),ylim=(-.17,1.72),yticks=[0,.5,1.,1.5])
    legend(a,2)
    style(b,'(b)  Matched substitutions at handoff','Correct layout pairs out of 72')
    q = r['transfer.json']['native_and_swaps']['block1_query']['ae']
    h = p['crossed']['ae_hybrid']['scores']
    grouped(b,['Native','Query','Direct','Video','State'],
            [(label,[round(metrics[k]['both_layouts']*72) for k in
                     ('native','query','residual','video','proprio')])
             for label,metrics in [('Query only',q),('Hybrid',h)]],84)


PAGES = [('multitask',multitask),('transfer',transfer),('training',training),('fr3',real)]


def panels(fig,func,r,base=.15,height=.621):
    axes = [fig.add_axes([x,base,.395,height]) for x in (.073,.582)]
    func(axes,r)


def figures(out,r):
    for name,func in [*PAGES,('paths',paths)]:
        fig = plt.figure(figsize=(11.4,4.25),facecolor='white')
        panels(fig,func,r)
        for ext in ['png','pdf']:
            with (out/(name+'.'+ext)).open('xb') as f:
                fig.savefig(f,format=ext,dpi=300,facecolor='white')
        plt.close(fig)

def rule(fig,y,color=GRID):
    fig.add_artist(Line2D([.068,.96],[y,y],transform=fig.transFigure,lw=.85,color=color))


def text(fig,x,y,msg,sz=14,ink=INK,bold=False,align='left'):
    fig.text(x,y,msg,fontfamily=FONT,fontsize=sz,ha=align,va='center',color=ink,
             fontweight='bold' if bold else 'regular')


def table(fig,head,rows):
    x = (.082,.49,.636,.784,.943)
    y = .447
    for i,row in enumerate([head,*rows]):
        if not i:
            fig.add_artist(Rectangle((.068,y-.015),.892,.03,facecolor=BLUE,linewidth=0))
        for j,v in enumerate(row):
            text(fig,x[j],y,v,12.7,'white' if i==0 else INK,i==0,'right' if j else 'left')
        y -= .031
        if i:
            rule(fig,y+.015)


def page(pdf,num,r,title,subtitle,note,table_name,head,rows,notes):
    fig = plt.figure(figsize=(11.4,16.12),facecolor='white')
    text(fig,.068,.954,'CASR    /    触觉条件视频检索',14.2,RED,True)
    text(fig,.96,.954,f'研究简报     {num:02d}   /   04',12,MUTED,False,'right')
    rule(fig,.929)
    text(fig,.068,.891,title,25,INK,True)
    for i,m in enumerate(subtitle):
        text(fig,.068,.848-.024*i,m,14,MUTED)
    panels(fig,PAGES[num-1][1],r,.57,.168)
    text(fig,.068,.515,note,12.2,MUTED)
    text(fig,.068,.48,table_name,16,BLUE,True)
    table(fig,head,rows)
    for i,(k,v) in enumerate(notes):
        y = .238-i*.061
        text(fig,.068,y,k,14.1,RED,True)
        for j,line in enumerate(v):
            text(fig,.19,y-.021*j,line,13.1,INK)
    rule(fig,.075)
    text(fig,.068,.052,'仅使用训练与验证分区    /    3 个训练种子    /    每窗口 4 次配对采样',11,MUTED)
    text(fig,.96,.052,'离线结果不能估计闭环操作成功率',11,MUTED,False,'right')
    pdf.savefig(fig,facecolor='white')
    plt.close(fig)


def brief(out,r):
    with PdfPages(out/'brief_zh.pdf',metadata={'Title':'CASR | 多任务触觉表示与视频检索'}) as pdf:
        d = r['policies.json']
        estimates = d['estimates']
        def rmse(a,t):
            return f"{estimates[t][a]['rmse']['joint_mrad']['mean']:.3f}"
        rows = [[name,*[rmse(a,t) for t in (*SIM,'macro')]] for name,a in [
            ('纯视觉 + 本体','3_vision_none'),('原真机 AE','3_query_reference'),
            ('仿真连续 AE','3_query_ae'),('VQ 量化前','3_query_pre'),('VQ 硬量化','3_query_vq')]]
        page(pdf,1,r,'多任务策略优先保留连续触觉表示',
            ['三个任务共用一套动作策略时，VQ 的平均关节误差比连续 AE 高 8.5%。主要差距来自重量分拣。',
             '在 1、2、3 任务三种设置下，动作侧查询都使用同一批冻结的三任务触觉编码器。'],
            '左图按任务等权平均，二任务覆盖所有组合。右图为三任务策略的配对差值，误差线为 95% 重采样区间。',
            '三任务共享策略  /  预测未来 16 个实测状态，关节 RMSE 越低越好',
            ['触觉表示','拉抽屉','硬度分拣','重量分拣','均值 (mrad)'],rows,[
             ('设计',['两支使用同一预热权重和相同训练窗口。保留每指 8 个向量，离散支固定 64 码。',
                     '三项任务各 80 条训练、10 条验证轨迹。每任务每次更新贡献 48 个窗口。']),
             ('归因',['保留 VQ 编码器，去掉硬量化再训练相同策略，平均误差从 6.086 降至 5.551 mrad。',
                     '量化前表示相对连续 AE 的差值区间跨零。给连续 AE 事后量化也会增加误差。']),
             ('边界',['从单任务到三任务，VQ 与 AE 的差距变化为 +0.116 mrad，区间为 [−0.059, +0.276]。',
                     '不能由此推断任务数越多，离散表示越差。发布数据不含执行器指令。'])])
        lookup = {(v['site'],v['mode'],v['view']):v for v in r['transfer.csv']}
        rows = []
        for label,view in [('连续 AE','ae'),('连续 AE 事后量化','post'),('VQ 量化前','pre'),
                           ('VQ 硬量化','vq'),('VQ 重拟合码心','local_vq')]:
            q = lookup['block1','query',view]
            rows.append([label,q['pairs'],lookup['block1','parallel',view]['pairs'],
                         lookup['loop_refresh','query',view]['pairs'],f"{float(q['first_mrad']):.3f}"])
        page(pdf,2,r,'硬量化降低了双布局方向选择的准确率',
             ['验证场景中，物体重量决定目标盘颜色，历史视频决定目标盘位置。相同重量下交换布局，',
              '本体、触觉和采样噪声保持不变。两种布局下首段动作均接近相应专家指令才记一对命中。'],
             '右图仅替换相反重量的触觉或相反布局的视频、键、值。72 对预测共享 3 个验证几何，不能视为独立试验。',
             '跨数据集迁移  /  三列为方向命中对数，末列为普通 Query 首段关节 RMSE',
             ['触觉表示','Query','Parallel','循环重读','mrad'],rows,[
             ('证据',['连续 AE 下只换触觉或只换视频，Query 均从 72 对降至 0 对。只换本体仍为 72 对。',
                    '两条方向相反的专家轨迹用于评分，物体类别和盘位均未输入策略。']),
             ('机制',['共享 VQ 有两个种子把 16 或 18 个训练几何中的轻重物体编码成相同触觉序列。',
                    '用双布局训练集重拟合码心消除了序列相同的情况，但未稳定恢复普通 Query。']),
             ('边界',['重拟合码心是探索性对照。离散向量的作用因读法而异，不能只凭码本利用率选模型。',
                    '布局与重量置换证明模型依赖两种输入，尚不能证明其准确定位了目标盘。'])])
        p = r['training.json']['probes']
        rows = []
        for n,k in [('输入投影后 Query','input_query'),('第一层后 Query','block1_query'),
                    ('第一层后 Parallel','block1_parallel'),('循环固定','loop_fixed_query'),
                    ('循环重读','loop_refresh_query')]:
            row = p[k]
            rows.append([n,*[str(round(row[t]['both_layouts']*72)) for t in ('native','key','value')],
                         f"{row['native']['rmse_mrad']:.3f}"])
        s = r['paths.json']['shared']['ae']['scores']['macro']
        effect = s['hybrid_minus_parallel']['joint_mrad']
        lo,hi = effect['ci95']
        page(pdf,3,r,'查询路径能学会决策，直接触觉仍是必要对照',
            ['本页图表沿用原真机连续 AE，逐项去掉零流时刻、组内共享噪声或交互损失。第一层后仅用查询时，',
             '三项同时开启得到 72 对，去掉共享噪声剩 34 对，去掉零时刻或交互损失均为 0 对。'],
            '右图比较同一权重下交换键或值、均匀读出和交换读法。固定与重读仅在一次速度调用的四轮内有区别。',
            '原冻结 AE  /  方向命中对数与原生首段关节 RMSE',
            ['读取方式','原生','只换键','只换值','mrad'],rows,[
            ('解释',['循环重读模型改用首轮证据时，方向命中降至 0 对。反向交换仍有 72 对命中，',
                   '但误差上升至 7.597 mrad。读法与训练权重相关，方向正确也可能存在较大轨迹误差。']),
            ('增量',[f"仿真 AE 下，Hybrid 比 Parallel 多 {effect['mean']:.3f} mrad，区间为 [{lo:+.3f}, {hi:+.3f}]。",
                   '三任务 Hybrid 只换查询触觉时误差变化为 −0.003 mrad，换直接触觉时增加 1.325 mrad。']),
            ('主张',['优先报告成组训练和条件置换对方向选择的影响。保留 Parallel、纯视觉和查询对照。',
                   '更换触觉编码器后，键值替换的影响也会变，不能把所有检索都归给单一通路。'])])
        rows = []
        for task,name in zip(REAL,('拧盖并放下','取滴管入瓶','滴液并归还','抓放纱布')):
            def get(doc,mode):
                return f"{1000*r[doc+'.json']['tasks'][task]['stats'][mode]['joint']['chunk']:.3f}"
            rows.append([name,get('fr3','hold'),get('fr3','query'),get('fr3_loop','loop_fixed'),
                         get('fr3_loop','loop_refresh')])
        page(pdf,4,r,'四段真机验证没有显示稳定的查询或重读增益',
            ['按整条示范划分训练和验证后，利用末端轨迹与夹爪事件切段。四个子任务分别训练，',
             '只保留 32 帧历史和 16 帧目标都在同段的窗口，共 79,082 个训练窗口和 10,003 个验证窗口。'],
            '右图正值表示关节误差下降。Query 与 Vision 在 5090 配对，重读与固定在 H20 配对。误差线为 95% 区间。',
            '绝对关节指令  /  未来 16 步 RMSE，单位 mrad',
            ['子任务','指令保持','Query','固定读取','循环重读'],rows,[
            ('触觉查询',['取液时较纯视觉改善 0.38%，配对区间为 [−1.22%, 1.80%]。滴液时反而多出 3.44%。',
                    '四段的 Query 均优于直接并联，但均未超过同历史的本体 Ridge 基线。']),
            ('动作质量',['开盖和纱布段的整段误差低于保持指令。单步预测仍输给保持，需分别看近端和整段。',
                    '固定与重读的配对差距在四段均跨零。跨设备数字只用于核验，不作因果比较。']),
            ('局限',['离线分段需要完整轨迹，不代表在线阶段切换。夹爪单独评分，没有吸液量或成功标签。',
                    '建议先冻结连续 AE 和普通四层骨干，再以新场景的闭环控制检验系统可用性。'])])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sim',type=Path)
    p.add_argument('--fr3',type=Path)
    p.add_argument('--data',type=Path,help='Use a published data folder instead of local runs')
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    if a.data is None and not (a.sim and a.fr3):
        p.error('provide --sim and --fr3 or --data')
    a.out.mkdir(parents=True,exist_ok=False)
    data = a.data or (a.out/'data')
    if not a.data:
        collect(a.sim,a.fr3,data)
    raw = evidence(data)
    with plt.rc_context(STYLE):
        figures(a.out,raw)
        brief(a.out,raw)
    print('COMPLETE',a.out,flush=True)


if __name__=='__main__':
    main()
