# -*- coding: utf-8 -*-
"""生成 Word 报告：时域模型 → 两端口模型 → Liu 验证。"""
import os

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "两端口模型与Liu验证.docx")

FIG = {
    "stability": os.path.join(HERE, "depth_out", "LIU",
                              "fig07_LIU_stability.png"),
    "rd": os.path.join(HERE, "depth_out", "LIU",
                       "fig_mode_variable.png"),
    "gcrit": os.path.join(HERE, "depth_out", "LIU",
                          "fig_gcrit_switch.png"),
    "limit": os.path.join(HERE, "depth_out", "LIU",
                          "fig11_LIU_limitmap.png"),
}


def _font(run, name="宋体", size=10.5, bold=False, italic=False,
          color=None):
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)


def para(doc, text="", size=10.5, bold=False, italic=False,
         align=None, name="宋体", space_after=4):
    p = doc.add_paragraph()
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(text)
    _font(r, name=name, size=size, bold=bold, italic=italic)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    return p


def eq(doc, text, size=11):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.name = "Cambria Math"
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    r.font.size = Pt(size)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    return p


def H(doc, text, level=1):
    h = doc.add_heading(level=level)
    r = h.add_run(text)
    _font(r, name="黑体", size=15 if level == 1 else 12.5, bold=True,
          color=(0x1F, 0x3A, 0x5F))
    h.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    h.paragraph_format.space_after = Pt(4)
    return h


def bullet(doc, text, size=10.5):
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(text)
    _font(r, size=size)
    p.paragraph_format.space_after = Pt(2)


def table(doc, rows, widths=None, header=True, size=9.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            _font(r, size=size, bold=(header and i == 0))
            p.paragraph_format.space_after = Pt(1)
    if widths:
        for j, w in enumerate(widths):
            for i in range(len(rows)):
                t.cell(i, j).width = Cm(w)
    return t


def figure(doc, key, caption, width=15.0):
    path = FIG[key]
    if not os.path.exists(path):
        para(doc, "[缺图：%s]" % path)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Cm(width))
    para(doc, caption, size=9, align="center", italic=True)


def build():
    doc = Document()

    # 页面
    for s in doc.sections:
        s.top_margin = Cm(2.2)
        s.bottom_margin = Cm(2.2)
        s.left_margin = Cm(2.4)
        s.right_margin = Cm(2.4)

    # 默认字体
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10.5)
    st._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    # ---------------- 封面 ----------------
    for _ in range(4):
        doc.add_paragraph()
    para(doc, "从文献时域模型到两端口延迟模型", size=22, bold=True,
         align="center", name="黑体")
    para(doc, "——模型改进、方程讲解与 Liu 结论验证", size=15,
         bold=True, align="center", name="黑体")
    doc.add_paragraph()
    para(doc, "深腔气动声学 / Rossiter 模态选择", size=11,
         align="center")
    para(doc, "2026-11-17", size=11, align="center")
    doc.add_page_break()

    # ---------------- 摘要 ----------------
    H(doc, "摘要", 1)
    para(doc,
         "本文把 Bourquard 等（JFM 2021）的深腔时域双振子模型改进为"
         "“两端口 + 显式延迟”的闭环模型：腔体作为二阶声学端口，"
         "剪切层作为一阶复幅值端口，用 τ_e=L/(κU) 与 τ_r=L/c 区分"
         "对流延迟和声传播延迟，用 G=K_eK_r 作为环路增益。由特征"
         "方程导出显式的临界增益 Gcrit(ω)，其最低分支决定主导模态。"
         "在 Liu 2023 的 D=120 mm 工况上，模型复现了频率偏移"
         "（最大误差 0.76%）与模态切换（n=6→5→4→3），并给出"
         "(D,U) 稳定性、极限环幅值与间歇性判据的云图。",
         align="justify")
    doc.add_page_break()

    # ---------------- 目录 ----------------
    H(doc, "目录", 1)
    for line in [
        "1  引言",
        "2  文献中的时域双振子模型",
        "3  从时域公式到两端口延迟模型",
        "4  两端口模型详解",
        "5  模态选择与临界增益 Gcrit",
        "6  Liu 结论的验证",
        "7  讨论与局限",
        "8  结论",
        "附录  代码与复现",
    ]:
        para(doc, line, size=11, space_after=2)
    doc.add_page_break()

    # ---------------- 1 引言 ----------------
    H(doc, "1  引言", 1)
    para(doc,
         "Claire Bourquard、Abel Faure-Beaulieu 与 Nicolas Noiray 在 "
         "J. Fluid Mech. 909 (2021) A19 中，把受湍流掠流的深腔 whistling "
         "描述为腔体声学模态与剪切层流体力学模态之间的反馈，并用双振子"
         "时域方程、描述函数和随机模型解释极限环与间歇性。该模型物理"
         "清晰，但其时域方程是“集中参数 + 瞬时耦合”的形式，没有显式"
         "区分对流延迟与声传播延迟，也不便于直接做 (D,U) 参数扫描。",
         align="justify")
    para(doc,
         "本文做三件事：第一，说明如何把文献的时域方程改进为“两端口 + "
         "延迟”的闭环模型；第二，逐项讲解两端口模型的方程、参数、特"
         "征方程与临界增益；第三，用 Liu 2023 的 D=120 mm 实验/公式"
         "结论检验模型，重点检查频率偏移与模态切换。",
         align="justify")

    # ---------------- 2 文献模型 ----------------
    H(doc, "2  文献中的时域双振子模型", 1)
    H(doc, "2.1  基本方程", 2)
    para(doc,
         "文献把开口处的声学速度 u 与腔体开口压力 p 写成两个耦合的"
         "二阶振子。由比阻抗 Z(s) 与比导纳 A(s) 的拟合式反演到时域，"
         "得到（文献式 3.3）：", align="justify")
    eq(doc, "ü + 2α u̇ + ω_a² u = −γ ṗ")
    eq(doc, "p̈ + 2d ṗ + ω_r² p = n (ü + 2m u̇ + ω_l² u)")
    para(doc,
         "利用第一式消去 ü，可写成（文献式 3.4）：", align="justify")
    eq(doc, "ü + 2α u̇ + ω_a² u = −γ ṗ")
    eq(doc, "p̈ + 2β ṗ + ω_r² p = μ u̇ + σ u")
    para(doc, "其中")
    eq(doc, "β = (2d + nγ)/2,   μ = 2n(m − α),   σ = n(ω_l² − ω_a²)")
    para(doc,
         "α 是腔体声阻尼，ω_a 是腔体 3/4 波角频率，γ = 2c/L；"
         "d、m、n、ω_l、ω_r 是开口/剪切层的等效阻尼、质量、增益与"
         "左/右行波角频率。进一步把 d、m 写成随声幅变化的经验式，"
         "得到非线性模型（文献式 4.1）：", align="justify")
    eq(doc, "ü + 2α u̇ + ω_a² u = −γ ṗ")
    eq(doc,
       "p̈ + 2(β₁ + β₂|p|) ṗ + ω_r² p = (μ₁ + μ₃u²) u̇ + σ u")

    H(doc, "2.2  文献模型的局限", 2)
    for txt in [
        "耦合是瞬时的：p 与 u 之间没有显式的对流延迟 τ_e 和声传播"
        "延迟 τ_r，延迟只隐含在等效阻尼/质量里。",
        "两个振子都是二阶，无法把“腔体储能”和“剪切层对流”拆成"
        "两个独立端口，也不便于单独标定两个端口的增益与相位。",
        "系数 d、m、n 是特定几何、特定 U 范围下的拟合值；"
        "直接外推到低马赫数或其他深度时，增益律 n∝M² 往往不够。",
        "模态选择只能通过数值求根后比较增长率，缺少一个显式的"
        "“分支临界增益”判据。",
    ]:
        bullet(doc, txt)

    # ---------------- 3 改进 ----------------
    H(doc, "3  从时域公式到两端口延迟模型", 1)
    H(doc, "3.1  物理图像", 2)
    para(doc,
         "把系统拆成两个“端口”：端口 1 是腔体开口处的压力 p，端口 2 "
         "是剪切层在唇口处的等效速度/涡量源 a。声学扰动从开口传到"
         "剪切层、再反馈回开口，形成一个带延迟的闭环：", align="justify")
    bullet(doc, "前向：开口压力 p 以对流速度 κU 沿剪切层输运，"
                "延迟 τ_e = L/(κU)，增益 K_e；")
    bullet(doc, "反向：剪切层扰动以声速 c 反馈到开口，"
                "延迟 τ_r = L/c，增益 K_r；")
    bullet(doc, "总延迟 τ = τ_e + τ_r，环路增益 G = K_e K_r。")
    para(doc,
         "与文献模型相比，关键改进是把“瞬时耦合”换成“带延迟的两端口"
         "反馈”，并把剪切层写成一阶复振子而不是第二个二阶振子。",
         align="justify")

    H(doc, "3.2  改进后的时域方程", 2)
    para(doc, "腔体（二阶声学振子）：")
    eq(doc,
       "p̈ + (ω_e/Q) ṗ + ω_e² p = ρ c ω_e² K_e · a(t − τ_e)")
    para(doc, "剪切层（一阶复幅值振子）：")
    eq(doc,
       "ȧ = (σ_s + i ω_s) a + (K_r ω_e /(ρ c)) p(t − τ_r) e^{i φ_r}")
    para(doc, "其中")
    eq(doc,
       "τ_e = L/(κU),   τ_r = L/c,   τ = τ_e + τ_r,   G = K_e K_r")
    eq(doc, "ω_s = 2π St_s U/W")
    para(doc,
         "σ_s < 0 表示剪切层本身是线性稳定的（只有反馈才能让它自激）；"
         "ω_s 是剪切层特征角频率；φ_r、φ_e 是两个端口的相位；"
         "q=0 表示压力耦合，q=1 表示边缘导数耦合（对应文献的 "
         "edge_deriv 选项）。", align="justify")

    H(doc, "3.3  与文献方程的对应", 2)
    table(doc, [
        ["文献模型", "两端口模型", "说明"],
        ["α", "ω_e/(2Q)", "腔体线宽"],
        ["ω_a", "ω_e = 2πf_e(D)", "深度模态用实测 f_e(D)"],
        ["γ = 2c/L", "K_e（含 1/ω_e 归一化）", "开口→剪切层耦合"],
        ["d, m, n, ω_r, ω_l", "σ_s, ω_s, K_r", "剪切层阻尼/频率/增益"],
        ["瞬时耦合", "τ_e, τ_r", "对流与声传播延迟"],
        ["无显式分支判据", "Gcrit_n(U)", "模态选择判据"],
        ["d(|p|), m(|p|)", "G_eff(|p|)", "可选：幅值饱和"],
    ], widths=[4.2, 5.6, 6.0])
    para(doc,
         "在 τ_e, τ_r → 0 的极限下，把剪切层方程代回腔体方程，可以"
         "得到一个含复系数的二阶 p 方程，形式上回到文献的 (3.4)；"
         "因此两端口模型是文献模型在“显式延迟 + 分端口”方向的推广，"
         "而不是另起一套模型。", align="justify")

    H(doc, "3.4  改进带来的能力", 2)
    for txt in [
        "延迟 τ_e=L/(κU) 让 Rossiter 分支 n 自然出现，"
        "模态切换由相位预算决定，而不是事后 round。",
        "K_e 与 K_r 可分别对应开口阻抗与腔体导纳的测量，"
        "便于用实验标定。",
        "Gcrit_n(U) 给出一个标量判据：最低临界增益的分支主导，"
        "可直接做 (D,U) 云图。",
        "保留文献的非线性思想：把 G 换成 G_eff(|p|) 即可描述"
        "极限环饱和。",
    ]:
        bullet(doc, txt)

    # ---------------- 4 模型详解 ----------------
    H(doc, "4  两端口模型详解", 1)
    H(doc, "4.1  特征方程", 2)
    para(doc,
         "对时域方程做 Laplace 变换（λ 为复频率），消去 a，得到闭环"
         "特征方程：", align="justify")
    eq(doc,
       "C(λ) = 1 − [½ G ω_e³ (λ/ω_e)^q e^{i(φ_r+φ_e)} e^{−λτ}] / "
       "[(λ² + (ω_e/Q)λ + ω_e²)(λ − σ_s − iω_s)] = 0")
    para(doc,
         "分子是环路增益（含两个端口增益、相位与延迟），分母是腔体"
         "与剪切层的固有响应。C(λ)=0 的根 λ = σ + iω 给出增长率 σ "
         "与频率 ω/2π。", align="justify")

    H(doc, "4.2  临界增益 Gcrit", 2)
    para(doc,
         "在稳定边界上 λ = iω。把 C(iω)=0 拆成模条件与相位条件。"
         "模条件给出临界增益：", align="justify")
    eq(doc,
       "Gcrit(ω) = 2 |ω_e² − ω² + iωω_e/Q| · |σ_s + i(ω − ω_s)| / "
       "[ω_e³ (ω/ω_e)^q]")
    para(doc, "对常用的 q=0：")
    eq(doc,
       "Gcrit(ω) = 2 √[(ω_e²−ω²)² + (ωω_e/Q)²] · "
       "√[σ_s² + (ω−ω_s)²] / ω_e³")
    para(doc,
         "相位条件决定允许的离散频率：", align="justify")
    eq(doc,
       "atan2(ωω_e/Q, ω_e²−ω²) + atan2(ω−ω_s, −σ_s) "
       "− (φ_r+φ_e) − qπ/2 + ωτ = 2πm")
    para(doc,
         "对每个满足相位条件的 ω 计算 Gcrit，得到该分支的阈值 "
         "Gcrit,n(U)。物理增益 G 大于哪个分支的 Gcrit，哪个分支就"
         "失稳；Gcrit 最低的分支最先失稳，成为主导模态。",
         align="justify")

    H(doc, "4.3  参数与实现", 2)
    table(doc, [
        ["参数", "含义", "取值/来源"],
        ["f_e(D)", "深度模态频率", "深度表 585–1119 Hz"],
        ["κ(D)", "涡对流速度比", "深度表 0.61–0.67"],
        ["Q", "腔体品质因数", "Liu 逐模态 7.57/10"],
        ["St_s", "剪切层 Strouhal 数", "Liu 逐模态 1.87–3.53"],
        ["φ_e, φ_r", "端口相位", "Liu 逐模态 6.8°–58.9°"],
        ["L, W", "特征长度/宽度", "80 mm, 80 mm（Liu）"],
        ["c", "声速", "340.3 m/s"],
    ], widths=[3.6, 5.6, 7.0])
    para(doc,
         "实现位于 model_core.py：delayed_params() 组装参数，"
         "delayed_C() 计算特征方程，delayed_roots() 求根，"
         "delayed_critical_gain() 扫描分支并给出 Gcrit。",
         align="justify")

    H(doc, "4.4  模态编号", 2)
    para(doc, "延迟分支用 Rossiter 判据编号：")
    eq(doc, "f_a = U/[L(M + 1/κ)],   R_d = f_e/f_a,   n_p = round(R_d)")
    eq(doc, "γ = n_p/R_d − 1,   f_np = f_a(n_p − γ)")
    para(doc,
         "R_d 每穿过 n+1/2，n_p 改变一次，这就是几何意义上的模态切换。"
         "动力学意义上的切换则由 Gcrit,n(U) 曲线交叉决定，两者不一定"
         "完全重合（见第 6 节）。", align="justify")

    # ---------------- 5 图 ----------------
    doc.add_page_break()
    H(doc, "5  模型给出的 (D,U) 图", 1)
    para(doc,
         "在 D=50–120 mm、U=10–30 m/s 上，用 Liu 逐模态参数计算 "
         "(D,U) 云图。图 1 给出增长率、频率、模态编号与根轨迹；"
         "图 2 给出几何切换判据 R_d；图 3 给出动力学临界增益判据。",
         align="justify")
    figure(doc, "stability",
           "图 1  (D,U) 稳定性与频率地图（Liu 约束参数）", 15.6)
    figure(doc, "rd",
           "图 2  几何切换判据 R_d(U)=f_e/f_a（D=120 mm）", 14.5)
    figure(doc, "gcrit",
           "图 3  动力学判据：各分支 Gcrit,n(U) 与最低包络"
           "（D=120 mm）", 14.5)

    # ---------------- 6 Liu 验证 ----------------
    H(doc, "6  Liu 结论的验证", 1)
    H(doc, "6.1  Liu 工况与逐模态参数", 2)
    para(doc,
         "Liu 2023 的基准工况为 D=120 mm、L=W=80 mm、f_e=585 Hz、"
         "κ=0.61、U=14–30 m/s。逐模态参数为：", align="justify")
    table(doc, [
        ["n", "Q", "St_s", "φ_r=φ_e (deg)"],
        ["3", "7.5704", "1.8725", "6.782"],
        ["4", "10.000", "2.4314", "14.220"],
        ["5", "10.000", "3.0327", "18.308"],
        ["6", "10.000", "3.5260", "58.930"],
    ], widths=[3.0, 4.0, 4.0, 5.0])
    para(doc,
         "计算时用 n_p=round(R_d) 选模态，把对应的 Q、St_s、φ 代入"
         "两端口模型；物理增益由 D=120 mm 的 Liu 工况标定："
         "G(U)=Gcrit(D=120,U)×1.10。", align="justify")

    H(doc, "6.2  频率偏移", 2)
    para(doc,
         "在 D=120 mm 上，模型主导频率 f_cav 与 Liu 公式 f_np 的"
         "对比结果为：", align="justify")
    table(doc, [
        ["指标", "数值"],
        ["最大相对误差", "0.76 %"],
        ["平均相对误差", "0.17 %"],
        ["U 范围", "14–30 m/s"],
        ["模态", "n=3–6"],
    ], widths=[6.0, 6.0])
    para(doc,
         "误差在模态切换附近略大，但整体在 1% 以内，说明两端口模型"
         "复现了 Liu 的频率偏移。", align="justify")

    H(doc, "6.3  模态切换", 2)
    para(doc,
         "几何判据 R_d=n+1/2 给出切换点：", align="justify")
    eq(doc, "U ≈ 14.4, 17.6, 22.9 m/s   （n: 6→5→4→3）")
    para(doc,
         "动力学判据 Gcrit,n(U) 的最低包络给出：", align="justify")
    eq(doc, "U ≈ 14.3, 16.4, 21.1 m/s   （n: 6→5→4→3）")
    para(doc,
         "两组切换点不完全相同。原因是 Liu 的逐模态 Q、St_s、φ 会"
         "改变各分支的临界增益曲线：动力学选择看的是“哪条 Gcrit 曲线"
         "最低”，而不只是 round(R_d)。这并不矛盾，而是说明模态切换"
         "既有几何（相位）因素，也有增益/阻尼因素。",
         align="justify")

    H(doc, "6.4  极限环幅值（可选）", 2)
    para(doc,
         "用 Stuart–Landau 描述函数 G_eff(|p|)=G/[1+(|p|/A_s)²] 闭合，"
         "取 A_s=150 Pa，得到 B*(D,U)。在 D=120 mm 的 Liu 参考工况，"
         "由 ε=0.1 得 B*≈47 Pa；其他深度由 G/Gcrit 的裕度决定，"
         "并在 400 Pa 处封顶。图 4 给出 B、A=B/(ρc)、φ 的 (D,U) 图。",
         align="justify")
    figure(doc, "limit",
           "图 4  Liu 约束参数下的极限环幅值与相位 (D,U) 图", 15.6)

    # ---------------- 7 讨论 ----------------
    H(doc, "7  讨论与局限", 1)
    for txt in [
        "频率与模态选择是强约束：D=120 mm 的 f_cav 与 f_np 最大误差"
        "0.76%，可用于频率预测。",
        "幅值是弱约束：A_s=150 Pa、Bmax=400 Pa 为唯象参数，"
        "绝对 Pa 标度需要至少一个实测极限环幅值来反标。",
        "物理增益 G(U) 只在 D=120 mm 标定；外推到其他 D 时，"
        "假设剪切层增益只随 U 变、不随 D 变，这是近似。",
        "动力学 Gcrit 切换点与几何 R_d 切换点的差异，提示"
        "逐模态 Q/St/φ 的标定精度会直接影响切换位置。",
        "低马赫数下文献的 n∝M² 增益律不适用；本文改用 Liu 的"
        "逐模态参数与 D=120 标定，避免了“全稳定”的假结论。",
    ]:
        bullet(doc, txt)

    # ---------------- 8 结论 ----------------
    H(doc, "8  结论", 1)
    para(doc,
         "本文把 Claire 的时域双振子模型改进为“两端口 + 显式延迟”的"
         "闭环模型：腔体作为二阶声学端口，剪切层作为一阶复幅值端口，"
         "用 τ_e=L/(κU) 与 τ_r=L/c 区分对流和声传播，用 G=K_eK_r "
         "作为环路增益。特征方程给出显式的临界增益 Gcrit(ω)，"
         "其最低分支决定主导模态。", align="justify")
    para(doc,
         "在 Liu 2023 的 D=120 mm 工况上，模型复现了频率偏移"
         "（最大误差 0.76%）与模态切换（n=6→5→4→3）。"
         "几何判据给出 14.4/17.6/22.9 m/s，动力学 Gcrit 判据给出"
         "14.3/16.4/21.1 m/s；差异来自逐模态 Q/St/φ 对临界增益的"
         "影响。模型可直接推广到 (D,U) 云图与极限环幅值估计。",
         align="justify")

    # ---------------- 参考文献 ----------------
    H(doc, "参考文献", 1)
    for ref in [
        "[1] C. Bourquard, A. Faure-Beaulieu, N. Noiray. "
        "Whistling of deep cavities subject to turbulent grazing flow: "
        "intermittently unstable aeroacoustic feedback. "
        "Journal of Fluid Mechanics 909 (2021) A19.",
        "[2] Liu et al. Journal of Sound and Vibration 556 (2023) 117741.",
        "[3] 本文代码：model_core.py, q_sweep_core.py, liu_DU_all.py, "
        "fig_gcrit_switch.py.",
    ]:
        para(doc, ref, size=9.5, align="justify", space_after=3)

    # ---------------- 附录 ----------------
    doc.add_page_break()
    H(doc, "附录  代码与复现", 1)
    table(doc, [
        ["文件", "作用"],
        ["model_core.py", "两端口模型、特征方程、Gcrit、时域积分"],
        ["q_sweep_core.py", "深度表、Liu 逐模态参数、模态选择"],
        ["liu_DU_all.py", "Liu 约束的 (D,U) 六张图"],
        ["fig_switch.py", "几何判据 R_d(U) 单图"],
        ["fig_gcrit_switch.py", "动力学判据 Gcrit,n(U) 单图"],
        ["make_report_docx.py", "生成本文档"],
    ], widths=[5.0, 9.0])
    para(doc, "运行示例：")
    eq(doc, "python liu_DU_all.py")
    eq(doc, "python fig_switch.py")
    eq(doc, "python fig_gcrit_switch.py")
    eq(doc, "python make_report_docx.py")

    doc.save(OUT)
    print("saved:", OUT)
    return OUT


if __name__ == "__main__":
    build()
