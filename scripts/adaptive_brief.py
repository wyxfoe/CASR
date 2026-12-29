"""Chinese research review from the verified numeric packet, CPU only.

Each number in a table, plot or pairing panel is read from its source record.
The editorial notes are short interpretations supplied separately after review.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from fontTools.ttLib import TTFont
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

from adaptive_publication import Packet, TM, UNI, T_MODES, TASKS, F_MODES, U_MODES, fmt, pct, fraction, ci, indexed

W, H, L, R = 842, 596, 37, 805
INK, GRAY, LINE = "#142D43", "#486273", "#CFDBDF"
TEAL, BLUE, CLAY = "#006F64", "#245E94", "#AC451F"
MINT, ICE, PEACH, BG = "#DDF4EF", "#E8F1F9", "#FCEADF", "#F2F5F5"
FONTS = {}


def fonts(root, tmp, notes):
    """Noto Sans CJK collection, simplified Chinese member."""
    # PDF Type 42 requires quadratic TrueType outlines. CJK collections on
    # this host contain cubic CFF outlines. Convert only the report glyphs in
    # temporary storage, retaining advance widths, source notices and Unicode.
    used = set(range(32,127))
    for content in [Path(__file__).read_text(encoding="utf8"), *notes.values()]:
        used.update(ord(c) for c in content if c.isprintable())
    for bold, name in ((False,"Regular"),(True,"Bold")):
        path = tmp / (name+".ttf")
        with TTFont(root/f"NotoSansCJK-{name}.ttc",fontNumber=2) as t:
            cmap = {c:g for c,g in t.getBestCmap().items() if c in used}
            missing = used - cmap.keys()
            if missing:
                raise ValueError("missing glyphs "+str([chr(c) for c in sorted(missing)]))
            gs=t.getGlyphSet()
            glyphs={}
            for g in [".notdef",*sorted(set(cmap.values()))]:
                pen=TTGlyphPen(None)
                gs[g].draw(Cu2QuPen(pen, max_err=.5, reverse_direction=True))
                glyphs[g]=pen.glyph()
            fb=FontBuilder(t["head"].unitsPerEm,isTTF=True)
            fb.setupGlyphOrder(list(glyphs))
            fb.setupCharacterMap(cmap)
            fb.setupGlyf(glyphs)
            fb.setupHorizontalMetrics({g:t["hmtx"][g] for g in glyphs})
            fb.setupHorizontalHeader(ascent=t["hhea"].ascent,descent=t["hhea"].descent,
                                     lineGap=t["hhea"].lineGap)
            fb.setupNameTable({key:t["name"].getDebugName(key) for key in (0,8,13,14)
                               if t["name"].getDebugName(key)} |
                              {1:"SC Report Subset",2:name,4:"SC Report "+name,6:"SCReport-"+name})
            fb.setupOS2(sTypoAscender=t["OS/2"].sTypoAscender,sTypoDescender=t["OS/2"].sTypoDescender,
                        usWinAscent=t["OS/2"].usWinAscent,usWinDescent=t["OS/2"].usWinDescent,
                        usWeightClass=t["OS/2"].usWeightClass,fsType=t["OS/2"].fsType)
            fb.setupPost()
            fb.font.recalcTimestamp=False
            fb.font["head"].created=fb.font["head"].modified=t["head"].created
            fb.save(path)
        FONTS[bold] = str(path)
    mpl.rcParams.update({"pdf.fonttype":42, "pdf.compression":7, "axes.unicode_minus":False})


def text(ax,x,y,value,size=10,color=INK,bold=False,ha="left",width=None):
    line=ax.text(x, y, str(value), va="center", ha=ha, color=color, parse_math=False,
                 fontproperties=FontProperties(fname=FONTS[bool(bold)],size=size))
    scale=72/ax.figure.dpi
    bounds=line.get_window_extent()
    if width and bounds.width*scale > width:
        fitted = size * width / (bounds.width*scale)
        if fitted < 7.7:
            raise ValueError("shorten text in brief: "+str(value))
        line.set_fontsize(fitted)
        bounds=line.get_window_extent()
    if bounds.xmin*scale < 4 or bounds.xmax*scale > W-4:
        raise ValueError("page overflow: "+str(value))


def rule(ax,x,y,w,h=.75,color=LINE):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor="none",linewidth=0))


def page(p,n,label,headline,sub):
    fig=plt.figure(figsize=(W/72,H/72),dpi=144,facecolor="white")
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis("off")
    text(ax,L,25,"CASR    /    ADAPTIVE",10,TEAL,True)
    text(ax,L+126,25,label,10,GRAY)
    text(ax,R,25,"开发实验    •    2026 年 12 月" if not p.draft else "开发实验    •    尚未完成",10,GRAY if not p.draft else CLAY,True,"right")
    rule(ax,L,40,R-L)
    text(ax,L,67,headline,21,INK,True,width=R-L)
    text(ax,L,96,sub,10.6,GRAY,width=R-L)
    rule(ax,L,H-37,R-L)
    text(ax,L,H-20,p.meta["run"]+"    /    正常观测    ·    训练种子 0、1、2    ·    未启用正式留出集",8.6,GRAY)
    text(ax,R,H-20,f"{n:02d}   /   {len(PAGES):02d}",9,TEAL,True,"right")
    return ax


def table(ax,top,headers,rows,widths,h=23,left=L,focus=("Full",),size=10.5):
    if left+sum(widths)>R+.1 or len(widths)!=len(headers):
        raise ValueError("table width")
    for i,items in enumerate([headers,*rows]):
        if len(items)!=len(headers):
            raise ValueError("table keys")
        name=str(items[0])
        selected=name in focus
        y=top+i*h
        if i==0 or selected or i%2==0:
            rule(ax,left,y,sum(widths),h,INK if not i else MINT if selected else BG)
        x=left
        for j,(label,w) in enumerate(zip(items,widths)):
            text(ax,x+w-8 if j else x+8,y+h*.48,label,size-.75 if i==0 else size,
                 "white" if not i else TEAL if selected else INK,not i or (not j and selected),
                 "right" if j else "left",w-13)
            x+=w
    rule(ax,left,top+(len(rows)+1)*h,sum(widths))


def paragraph(ax,top,lines,w=R-L,x=L):
    for j,l in enumerate(lines):
        text(ax,x,top+j*18,l,10.5,GRAY,width=w)


def intro(p,notes):
    a=p.pair("T2","Full-DPX")
    b=p.pair("T2","Full-DPX","strict")
    ax=page(p,1,"主要比较    /    TacMind Recog 07",notes["headline"],
            "比较同一份额外触觉读出的两种用法。Full 用它修正历史视觉查询，DPX 将它作为额外残差。两者可训练参数均为 25,109,387。")
    for j,m in enumerate(("Full","DPX","D","V")):
        s=p.stats("T2",m)
        x=L+j*126
        text(ax,x,132,m+"   "+("查询" if m=="Full" else "额外残差" if m=="DPX" else "直接反馈" if m=="D" else "纯视觉"),10.5,GRAY,True)
        text(ax,x,163,pct(s["success_rate"]),25,TEAL if not j else INK,True)
        text(ax,x,192,"官方成功   "+fraction(s),10,GRAY)
    rule(ax,524,122,.9,81)
    text(ax,550,132,"Full − DPX     /     百分点",10.5,GRAY,True)
    text(ax,550,163,fmt(a["delta_pp"],1,True),26,TEAL,True)
    text(ax,550,192,"场景级 95% 区间   "+ci(a),10,GRAY)
    rule(ax,L,217,R-L)
    text(ax,L,238,"15 个新增开发初态的逐场结果",13,INK,True)
    for i,(color,mark,description) in enumerate(((TEAL,"+","仅 Full 成功"),(CLAY,"−","仅 DPX 成功"),(ICE,"=","均成功"),(BG,"×","均失败"))):
        x=399+i*104
        rule(ax,x,230,16,16,color)
        text(ax,x+8,237.2,mark,11,"white" if i<2 else INK,True,"center")
        text(ax,x+20,238,description,9,GRAY)
    for k in range(3):
        text(ax,L,290+k*30,f"seed {k}",10,GRAY)
    for i in range(15):
        x=91+i*47.75
        text(ax,x+22,265,str(9100+i),9,GRAY,False,"center")
        for s in range(3):
            k=[p.e.get(("T2",m,str(s),str(9100+i)),{}) for m in ("Full","DPX")]
            pair=tuple(item.get("success") for item in k)
            mark,color={("True","False"):("+",TEAL),("False","True"):("−",CLAY),("True","True"):("=",ICE),
                        ("False","False"):("×",BG)}.get(pair,("·",BG))
            rule(ax,x,277+s*30,44,26,color)
            text(ax,x+22,289.5+s*30,mark,14,"white" if color in {TEAL,CLAY} else INK,True,"center")
    text(ax,L,389,f"按训练种子配对    {a['wins']} 胜    {a['ties']} 平    {a['losses']} 负",12,INK,True)
    text(ax,R,389,f"复位严格相同    {b['pairs']}/{a['pairs']}    差值 {fmt(b['delta_pp'],1,True)}    区间 {ci(b)}",10.5,GRAY,False,"right",390)
    rule(ax,L,409,R-L)
    text(ax,L,431,"如何解读",12,TEAL,True)
    paragraph(ax,456,[notes["primary"],notes["counterexample"],notes["decision"]])
    text(ax,L,530,"每个初态内先对训练种子配对，再按初态等权重采样 10,000 次。已知五场回归单列。全部回合按官方完整任务成功判定。",9.3,GRAY,width=R-L)
    return ax


def stages(p,notes):
    ax=page(p,2,"任务阶段    /    TacMind Recog 07",notes["stage_title"],
            "T2 为 15 个新增开发初态，T1 为已知的五场回归。试探、选中、提起与放置分别使用各自的合格分母。")
    rows=[]
    for m in T_MODES:
        s=p.stats("T2",m)
        rows.append([m,fraction(s),fraction(s,"selection_target"),fraction(s,"no_clear_selection"),
                     fraction(s,"correct_lift"),fraction(s,"placement"),fraction(s,"correct_lift_without_success"),
                     fraction(s,"continuous"),fmt(s["arm_mae_mrad_median"]),fraction(p.stats("T1",m))])
    table(ax,118,["策略","T2 成功","首选正确","无明确选择","提起","提起后放置","提起未成","连续","跟踪 MAE","T1 成功"],
          rows,[60,76,82,92,63,91,79,61,94,70],23)
    text(ax,L,389,"跟踪 MAE 为七关节全程 MAE 的回合中位数，单位 mrad。提起未成以全部回合为分母。只看条件放置率可能混入提起对象的构成差异。",9.2,GRAY,width=R-L)
    text(ax,L,419,"首次明确选择前，历史视觉能否补充目标位置",12.3,TEAL,True)
    r=p.stats("T2","Full")
    paragraph(ax,444,[notes["stage"],
        f"Full 在首次明确选择前有 {r['history_before_n']} 条可审查请求，双视角均不可见且历史可判的有 {r['history_eligible']} 条，过去帧提供目标位置的有 {r['history_positive']} 条。",
        notes["visibility"],
        "记录到过去画面提供位置，仍不能判定策略利用了这条信息。触觉可读以实际动作块的发出时间为界。"])
    return ax


def comparison(p,notes):
    ax=page(p,3,"机制对照    /    TacMind Recog 07",notes["mechanism_title"],
            "横轴为新增开发场景的官方成功率差值。正值有利于左项。横线为场景配对的 95% 区间，单位为百分点。")
    names = {"Full-DPX":"同预算查询","Full-D":"直接反馈对照","Full-V":"纯视觉对照","Full-IS":"动态门，独立读出",
             "SD-SS":"动态门，共享读出","Full-SD":"独立读出，动态门","IS-SS":"独立读出，静态门",
             "Full-NH":"过去画面","Full-NF":"直接反馈分支","Full-POS":"门内动作状态",
             "(Full-IS)-(SD-SS)":"交互差"}
    pairs = [p.pair("T2",c) for c in p.contrasts("T2")]
    maximum = max([10.]+[abs(float(r[k])) for r in pairs for k in ("ci95_low_pp","ci95_high_pp","delta_pp") if r[k]])
    bound=math.ceil(maximum/10)*10
    def at(x):
        return 421+138*x/bound
    for k in range(-2,3):
        tick=bound*k/2
        rule(ax,at(tick),142,1,275,GRAY if k==0 else LINE)
        text(ax,at(tick),127,fmt(tick,0),9,GRAY,ha="center")
    for x,desc in ((L,"对照"),(160,"比较内容"),(635,"差值"),(735,"95% 区间")):
        text(ax,x,127,desc,9.6,GRAY,True,"left" if x<260 else "center")
    for i,r in enumerate(pairs):
        name=r["contrast"]
        y=155+25*i
        color=TEAL if not i else INK
        text(ax,L,y,"(Full−IS)−(SD−SS)" if name.startswith("(") else name.replace("-"," − "),10,color,True)
        text(ax,160,y,names[name],10,color)
        if r["delta_pp"]:
            if r["ci95_low_pp"]:
                left,right=map(float,(r["ci95_low_pp"],r["ci95_high_pp"]))
                ax.plot([at(left),at(right)],[y,y],lw=1.8,c=TEAL if not i else BLUE)
            ax.plot(at(float(r["delta_pp"])),y,"o",markersize=6.5 if not i else 4.8,markeredgecolor="white",
                    markeredgewidth=.6,c=TEAL if not i else BLUE)
        text(ax,635,y,fmt(r["delta_pp"],1,True),10.8,color,True,"center")
        text(ax,735,y,ci(r),10.4,color,not i,"center")
    rule(ax,L,430,R-L)
    paragraph(ax,453,[notes["history"],notes["gates"],
        "动态门增加 328,064 个参数，独立读出增加 787,968 个参数。Full 与 DPX 参数量相同。只有首行是预先指定的主要比较。",
        "固定训练探针中，Full 历史门方差的 86.4% 对应流时间，0.36% 对应未来动作位置。门值变化不足以证明模型识别了接触阶段。"])
    return ax


def feedback(p,notes):
    from adaptive_live import registry, quartet, phase, INTERACTION
    arms, same=registry(p.rows("rollout_plan"),p.rows("episodes"),p.rows("reset_differences"))
    coverage, pairs, stats=quartet(arms,same)
    _, groups, _=phase(arms,pairs)
    ax=page(p,4,"事后复核    /    同场景、同种子的四组观察","去掉直接反馈后，差异发生在哪一步？",
            "在查看早期表现后增加的分析。先取 V、D、NF、Full 均有有效结果的键，场景内配对后再按场景等权。")
    selected={(r["queue"],r["contrast"]):r for r in stats
              if r["design"]=="quartet" and r["seed"]=="all" and r["subset"]=="all"}
    names={"NF-V":"无直接反馈时加入查询修正","Full-D":"有直接反馈时加入查询修正",
           "D-V":"无查询修正时加入直接反馈","Full-NF":"有查询修正时加入直接反馈",INTERACTION:"两种设计的交互差"}
    rows=[]
    for name, gloss in names.items():
        r=selected["T2",name]
        bounds=("["+fmt(r["low_pp"],1)+", "+fmt(r["high_pp"],1)+"]") if r["low_pp"] is not None else "N/A"
        vals=[fmt(selected[q,name]["delta_pp"],1,True) for q in ("T2","T1","U1")]
        rows.append([name.replace("-","−"), gloss,vals[0],bounds,*vals[1:]])
    table(ax,118,["差值","改变","T2","T2 场景 95% 区间","T1","U1"],rows,[150,216,84,148,84,86],23,focus=())
    keys=[sum(r["queue"]==q and r["common"] for r in coverage) for q in ("T2","T1","U1")]
    text(ax,L,278,f"单位为百分点。T2、T1、U1 共同键分别有 {keys[0]}、{keys[1]}、{keys[2]} 组。U1 只匹配场景编号和种子，严格配对为空。",10,GRAY,width=R-L)
    text(ax,L,312,"T2   /   按两两有效键核对正确提起与完整成功",12.5,TEAL,True)
    details={(r["contrast"],r["direction"]):r for r in groups if r["queue"]=="T2" and r["subset"]=="all"}
    rows=[]
    for partner in ("Full","V"):
        name="NF-"+partner
        row=details[name,"all"]
        parts=[details[name,k]["both"] for k in ("left","right","both","neither")]
        rows.append(["NF 对 "+partner,row["n"],row["left"],row["right"],row["both"],*parts])
    table(ax,335,["对照","总对数","仅 NF 提对","仅对照提对","都提对","仅 NF 成功","仅对照成功","均成功","均失败"],
          rows,[104,67,93,103,70,97,103,65,66],25,focus=())
    text(ax,L,428,"最后四列只拆分双方都提对的配对。其余单方提起后能否完成，见逐键分歧表。",10,GRAY,width=R-L)
    paragraph(ax,461,["NF 首次请求没有有效过去，即便 UniVTAC 已预抓且双指有触觉输入，查询修正也不能改变首块输出。",
                      "Full 与 NH 的差异只能说明 Full 对过去画面的依赖。NF 没有只读当前视觉的匹配对照。",
                      "各策略的参数量与训练过程不同。观察到交互差不能据此断定触觉干扰或梯度竞争。"])
    return ax


def transfer(p,notes):
    ax=page(p,5,"跨任务核对    /    UniVTAC 与 FR3",notes["transfer_title"],
            "UniVTAC 按五场预抓持开发场景统计。FR3 为四段独立示范预测。两种指标的单位和实验含义不同。")
    text(ax,L,128,"UniVTAC    /    Grasp Classify",12.4,TEAL,True)
    text(ax,R,128,"连续性按整段判断。右侧三列为回合中位数，单位 mrad。",9.8,GRAY,ha="right")
    rows = [r[:5]+[r[i] for i in (6,7,8,10)] for r in p.utable()]
    table(ax,147,["策略","完整成功","粗糙","光滑","平衡首达","连续达标","重规划改写","指令跳变","跟踪 MAE"],
          rows,[72,119,68,68,87,86,94,86,88],22)
    paragraph(ax,275,[notes["uni"],notes["uni_limits"]])
    text(ax,L,329,"FR3    /    未来 16 步绝对指令",12.4,TEAL,True)
    text(ax,R,329,"每格为七关节 RMSE（mrad）与夹爪开度比例 RMSE，越低越好。",9.8,GRAY,ha="right")
    arm,finger=p.fr3("joint_rmse_mrad"),p.fr3("gripper_rmse")
    vals=[[a[0],*(a[i]+"   /   "+b[i] for i in range(1,len(a)))] for a,b in zip(arm,finger)]
    table(ax,347,["策略","Cap   拧瓶盖","Draw   取滴管","Dispense   滴碘伏","Gauze   抓放纱布"],
          vals,[92,169,169,169,169],22)
    paragraph(ax,476,["纯视觉四段的七轴误差均最低。Full 相对 D 在滴碘伏低 0.321 mrad，在拧瓶盖高 0.338 mrad。",
        "同时对独立示范与训练种子重采样时，四项 Full − D 关节误差差值区间都包含零。",
        "仅使用训练和验证示范。F1 未评估 NF。未执行真机任务。不同分段来自同一批机器人示范。"])
    return ax


def deploy(p,notes):
    ax=page(p,6,"部署开销    /    本地规划与跨机等待",notes["timing_title"],
            "独占 H200，每组 batch 1、预热 20 次、同步计时 100 次。成对时间为 P50 / P95，单位 ms。分项独立计时，不能直接相加。")
    rows=[r[:8] + [r[8]] for r in p.timing()]
    table(ax,118,["策略","参数 M","当前图","历史图","双指","速度 ×20","完整规划","超预算","峰值 MiB"],
          rows,[93,70,92,90,82,98,109,64,70],22)
    text(ax,L,358,"Full 在原生仿真中的跨机请求",12,TEAL,True)
    online=[]
    for row in p.online():
        q,m=row[0].split()
        if m=="Full":
            online.append([q, *row[1:]])
    table(ax,377,["组别","请求","打包","工作端","客户端","端到端","超预算","最大值"],
          online,[65,70,100,103,104,118,110,98],21,focus=())
    paragraph(ax,482,["Recog 的执行前缀为 200 ms，UniVTAC 为 133.33 ms。包含等待的往返耗时另列。客户端已经含工作端计算。",
        notes["timing"],
        "物理时钟在等待推理时暂停。冷启动、峰值、首对缺失分项和分母见数字附表。没有独立记录的排队与序列化耗时保留为空。"])
    return ax


PAGES=(intro,stages,comparison,feedback,transfer,deploy)
EXAMPLES=dict(headline="触觉调制历史视觉查询能否提升完整成功率",primary="主比较尚未完成。",
              counterexample="待全部场景完成后按冻结顺序核对胜、负及持平案例。",
              decision="保留所有已执行回合。",stage_title="从选择到提起，再到放置",stage="阶段数据尚未完整。",
              visibility="可见性分析待完整核对。",mechanism_title="独立读出、动态门与视觉历史",
              history="待完整配对数据。",gates="实施时没有依据任务阶段切换门。",
              transfer_title="跨任务表现取决于操作目标",uni="等待全部五个场景。",uni_limits="需逐场核对预抓持后的关节和物体初态。",
              timing_title="本地规划与仿真往返分别计时",timing="执行时保留跨机等待记录。")


def generate(p, path, font_dir, notes):
    if path.exists() or set(notes)!=set(EXAMPLES):
        raise ValueError("need a new destination and all notes")
    if not p.draft and any(not v.strip() for v in notes.values()):
        raise ValueError("empty interpretation")
    with tempfile.TemporaryDirectory() as tmp:
        fonts(font_dir,Path(tmp),notes)
        meta={"Title":"CASR Adaptive · 视触觉操作开发实验","CreationDate":None,"ModDate":None}
        with PdfPages(path,metadata=meta) as pdf:
            for fn in PAGES:
                axis=fn(p,notes)
                pdf.savefig(axis.figure)
                plt.close(axis.figure)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--font-dir",type=Path,default=Path("/usr/share/fonts/opentype/noto"))
    ap.add_argument("--notes",type=Path)
    ap.add_argument("--preview",action="store_true")
    args=ap.parse_args()
    p=Packet(args.data,args.preview)
    if p.draft:
        notes=EXAMPLES
    else:
        if not args.notes:
            ap.error("supply the reviewed interpretations for the sealed data")
        notes=json.loads(args.notes.read_text(encoding="utf8"))
    generate(p,args.out,args.font_dir,notes)


if __name__=="__main__":
    main()
