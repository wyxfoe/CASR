"""Reader's guide to the one actual Adaptive DiT. No model invocation."""
from pathlib import Path
import argparse
import tempfile
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from adaptive_brief import (fonts, plt, text, rule, W, H, L, R, TEAL, BLUE,
                            INK, GRAY, LINE, MINT, ICE, CLAY, PEACH, BG)


def draw(out):
    fig = plt.figure(figsize=(W/72, H/72), dpi=157, facecolor="white")
    ax = fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0))
    ax.axis("off")

    def put(x,y,value,size=10,color=INK,bold=False,center=False,width=None):
        text(ax,x,y,value,size,color,bold,"center" if center else "left",width)

    def box(x,y,w,h,fc):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=6",
                                    facecolor=fc,linewidth=0))

    def arrow(x1,y1,x2,y2,col=GRAY):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",linewidth=1.35,
                                    color=col,mutation_scale=10,shrinkA=0,shrinkB=0))

    put(L,26,"CASR  /  ADAPTIVE     •     Full",10,TEAL,True)
    put(615,26,"一次速度评估     /     16 个未来动作位置",10,GRAY,False,False,190)
    rule(ax,L,42,R-L)
    put(L,67,"四层 FM-DiT，只在第 1 层后加入一次感知增量",21,INK,True)
    put(L,94,"控制时刻 t  固定已到达的观测       ·       流时间 τ  决定生成进度       ·       位置 i  对应动作块中的第 i 步",11,GRAY)
    blocks=[(37,146,"当前生成中的动作块","16 × 8    +    S3、τ"),
            (204,105,"Block 1","H    16 × 512"),
            (330,156,"加入读出增量","H′ = H + δ"),
            (507,115,"Blocks 2–4","同一条动作主干"),
            (643,162,"速度头","v    16 × 8")]
    for j,(x,w,label,hint) in enumerate(blocks):
        fc,fg,sub=(TEAL,"white",MINT) if j==2 else (INK,"white",ICE)
        box(x,117,w,68,fc)
        put(x+w/2,139,label,12,fg,True,True,w-12)
        put(x+w/2,163,hint,10,sub,False,True,w-10)
        if j: arrow(x-18,151,x-3,151)
    arrow(408,210,408,185,TEAL)
    put(L,216,"每个位置怎样读入信息",13,INK,True)
    put(440,216,"冻结编码每次规划只做一次。以下读出在每次速度评估重算。",10,GRAY)
    cols=[(37,240,ICE,BLUE,"1   当前双视角",["每路最新图重复 4 帧","32 个当前视觉 token","H 查询当前画面，得到 C","X = LN(H + C)"]),
          (300,240,MINT,TEAL,"2   左右指触觉",["近 32 帧 → 16 个触觉 token","当前双指特征 E 各为 64 维","X 独立读出 A 和 U","反馈 F = A + 投影(E)"]),
          (563,242,ICE,BLUE,"3   过去双视角",["只用帧龄 31、29、…、1 的图像","64 个历史视觉 token","Q = LN(X + gq U)","Q 查询历史画面，得到 R"])]
    for x,w,bg,col,label,lines in cols:
        box(x,243,w,151,bg)
        put(x+15,264,label,13,col,True)
        for j,line in enumerate(lines):
            put(x+15,293+25*j,line,10.8,INK if j>=2 else GRAY,j>=2,False,w-30)
    arrow(281,344,297,344,BLUE)
    arrow(544,344,560,344,TEAL)
    parts=[("C","当前画面始终加入"),("gf F","直接反馈"),("b gh R","没有过去时 b = 0")]
    for (x,w,_,col,_,_), (formula,note) in zip(cols,parts):
        mid=x+w/2
        arrow(mid,396,mid,410,col)
        box(x,414,w,44,BG)
        put(mid,436,formula+"     /     "+note,11,col,True,True,w-15)
    for x in (288.5,551.5):
        put(x,436,"+",15,INK,True,True)
    put(L,483,"三个分量相加得到 Y，经过残差前馈层和输出投影形成 δ。三个门分别用 sigmoid，按动作位置更新。",11,INK,True,False,768)
    put(L,507,"gf 和 gq 读取动作、当前视觉及双指时序摘要。gh 只读取动作与当前视觉。当前、过去两路共用冻结的 V-JEPA 2。",10.4,GRAY,False,False,768)
    rule(ax,L,529,R-L)
    put(L,550,"标准高斯起点    →    中点法 10 步，共 20 次速度评估    →    16 步绝对目标    →    前缀执行后重规划",12,TEAL,True,False,768)
    put(L,574,"Recog 07 执行 4 步，20 Hz。UniVTAC 执行 8 步，60 Hz。FR3 仅离线评分，不接控制器。",10,GRAY)
    for kind in ("png","pdf"):
        path=out/("forward_zh."+kind)
        if path.exists():
            raise FileExistsError(path)
        fig.savefig(path,metadata={"CreationDate":None,"ModDate":None} if kind=="pdf" else {})
    plt.close(fig)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--font-dir",type=Path,default=Path("/usr/share/fonts/opentype/noto"))
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        fonts(args.font_dir, Path(tmp), {"labels": Path(__file__).read_text(encoding="utf8")})
        draw(args.out)
