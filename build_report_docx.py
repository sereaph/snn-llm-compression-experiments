# -*- coding: utf-8 -*-
"""复盘报告确定性生成脚本：用 python-docx 从零重建 SNN可行性复盘报告.docx，
含封面、目录域、各章正文、表格（自动编号）与 figs_report 下配图。
内容改动一律改本脚本后重跑，再用 word skill 的 catalogue.py 刷新目录域；
输出路径可用环境变量 REPORT_OUT 覆盖，默认写回项目内同名 docx。"""
import os, pathlib
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
FIG = BASE / "figs_report"
OUTDOC = pathlib.Path(os.environ.get("REPORT_OUT", str(BASE / "SNN可行性复盘报告.docx")))

HEI, SONG, KAI, TNR = "黑体", "宋体", "楷体", "Times New Roman"
BLACK = RGBColor(0, 0, 0)


def set_run(run, cn_font, size, bold=False, en_font=TNR):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = en_font
    run.font.color.rgb = BLACK
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:eastAsia"), cn_font)


def body(doc, text, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, space_after=0):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    run = p.add_run(text)
    set_run(run, SONG, size)
    return p


def bullet(doc, text, size=12):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.left_indent = Pt(size * 2)
    pf.first_line_indent = Pt(0)
    run = p.add_run(text)
    set_run(run, SONG, size)
    return p


def numbered(doc, text, size=12):
    p = doc.add_paragraph(style="List Number")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.left_indent = Pt(size * 2)
    pf.first_line_indent = Pt(0)
    run = p.add_run(text)
    set_run(run, SONG, size)
    return p


def h1(doc, text):
    p = doc.add_heading(text, level=1)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(14)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.5
    pf.first_line_indent = Pt(0)
    pf.keep_with_next = True
    for r in p.runs:
        set_run(r, HEI, 16, bold=True)
    return p


def h2(doc, text):
    p = doc.add_heading(text, level=2)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(11)
    pf.space_after = Pt(5)
    pf.line_spacing = 1.5
    pf.first_line_indent = Pt(0)
    pf.keep_with_next = True
    for r in p.runs:
        set_run(r, HEI, 14, bold=True)
    return p


def caption(doc, text, before=4, after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.first_line_indent = Pt(0)
    pf.keep_with_next = True
    run = p.add_run(text)
    set_run(run, SONG, 10.5)
    return p


def figure(doc, name, cap):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(0)
    pf.first_line_indent = Pt(0)
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(13.5))
    c = caption(doc, cap, before=4, after=10)
    c.paragraph_format.keep_with_next = False


def _shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def _borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "808080")
        borders.append(el)
    tblPr.append(borders)


def _cell_margins(table):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "85" if side in ("left", "right") else "30")
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def table(doc, cap, headers, rows, aligns=None, size=10.5, widths=None,
          first_col_center=True, zebra=False, cont_note=None):
    caption(doc, cap, before=10, after=4)
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    try:
        tbl.style = "Table Grid"
    except Exception:
        pass
    tbl.autofit = False

    if aligns is None:
        aligns = ["left"] * len(headers)

    hdr = tbl.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    cs = OxmlElement("w:cantSplit")
    trPr.append(cs)
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    for i, htext in enumerate(headers):
        cell = hdr.cells[i]
        _shade(cell, "D9D9D9")
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = para.paragraph_format
        pf.first_line_indent = Pt(0)
        pf.left_indent = Pt(0)
        pf.right_indent = Pt(0)
        pf.line_spacing = 1.0
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        run = para.add_run(htext)
        set_run(run, SONG, size, bold=False)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    for ri, row in enumerate(rows):
        r = tbl.add_row()
        trPr = r._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        for ci, val in enumerate(row):
            cell = r.cells[ci]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if zebra and ri % 2 == 1:
                _shade(cell, "F2F2F2")
            para = cell.paragraphs[0]
            al = aligns[ci]
            para.alignment = {
                "left": WD_ALIGN_PARAGRAPH.LEFT,
                "right": WD_ALIGN_PARAGRAPH.RIGHT,
                "center": WD_ALIGN_PARAGRAPH.CENTER,
            }[al]
            pf = para.paragraph_format
            pf.first_line_indent = Pt(0)
            pf.left_indent = Pt(0)
            pf.right_indent = Pt(0)
            pf.line_spacing = 1.0
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            run = para.add_run(str(val))
            set_run(run, SONG, size)

    if widths:
        for ci, w in enumerate(widths):
            tbl.columns[ci].width = Cm(w)
            for row in tbl.rows:
                row.cells[ci].width = Cm(w)
    if cont_note:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_before = Pt(2)
        pf.space_after = Pt(10)
        pf.first_line_indent = Pt(0)
        pf.line_spacing = 1.0
        run = p.add_run(cont_note)
        set_run(run, SONG, 9)
    else:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 0.5
        pf.first_line_indent = Pt(0)
        run = p.add_run("")
        set_run(run, SONG, 5)
    return tbl


def add_page_field(paragraph):
    run = paragraph.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    paragraph._p.append(fld)


# ============================= 文档骨架 =============================
doc = Document()

sec = doc.sections[0]
sec.page_width = Cm(21)
sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.5)
sec.bottom_margin = Cm(2.5)
sec.left_margin = Cm(2.5)
sec.right_margin = Cm(2.5)

normal = doc.styles["Normal"]
normal.font.name = TNR
normal.font.size = Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), SONG)

# ---------------- 封面 ----------------
for _ in range(4):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(18)
p.paragraph_format.line_spacing = 1.0
run = p.add_run("脉冲神经网络移植项目可行性复盘报告")
set_run(run, HEI, 22, bold=True)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(12)
p.paragraph_format.line_spacing = 1.0
run = p.add_run("事实、实验与结论边界")
set_run(run, KAI, 14)

for _ in range(6):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0

info = [
    ("记录对象", "new SNN要求书 所提出的第二代模型向第三代模型移植方案"),
    ("实验载体", "Qwen3-0.6B 预训练模型，spikingjelly 2.0.0，本地 CPU 环境"),
    ("记录日期", "2026 年 11 月 14 日"),
    ("文档性质", "内部技术复盘，供方案决策与后续开发引用"),
]
for k, v in info:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.5
    run = p.add_run(f"{k}：{v}")
    set_run(run, SONG, 11)

# ---------------- 目录页 ----------------
p = doc.add_paragraph()
p.paragraph_format.line_spacing = 1.0
p.paragraph_format.space_after = Pt(0)
run = p.add_run()
run.add_break(WD_BREAK.PAGE)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(0)
p.paragraph_format.space_after = Pt(14)
p.paragraph_format.line_spacing = 1.0
run = p.add_run("目　　录")
set_run(run, HEI, 16, bold=True)

p = doc.add_paragraph()
p.paragraph_format.line_spacing = 1.0
p.paragraph_format.space_after = Pt(0)
run = p.add_run()
fldChar = OxmlElement("w:fldChar")
fldChar.set(qn("w:fldCharType"), "begin")
run._r.append(fldChar)
run2 = p.add_run()
instr = OxmlElement("w:instrText")
instr.set(qn("xml:space"), "preserve")
instr.text = r'TOC \o "1-2" \h \z \u'
run2._r.append(instr)
run3 = p.add_run()
fldChar = OxmlElement("w:fldChar")
fldChar.set(qn("w:fldCharType"), "separate")
run3._r.append(fldChar)
run4 = p.add_run("请在 Word 中按 F9 更新目录")
set_run(run4, SONG, 12)
run5 = p.add_run()
fldChar = OxmlElement("w:fldChar")
fldChar.set(qn("w:fldCharType"), "end")
run5._r.append(fldChar)

# ---------------- 正文分节 ----------------
new_sec = doc.add_section(WD_SECTION.NEW_PAGE)
new_sec.page_width = Cm(21)
new_sec.page_height = Cm(29.7)
new_sec.top_margin = Cm(2.5)
new_sec.bottom_margin = Cm(2.5)
new_sec.left_margin = Cm(2.5)
new_sec.right_margin = Cm(2.5)

sectPr = new_sec._sectPr
pgNum = OxmlElement("w:pgNumType")
pgNum.set(qn("w:start"), "1")
sectPr.append(pgNum)

footer = new_sec.footer
footer.is_linked_to_previous = False
fp = footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_page_field(fp)

# ============================= 1 结论摘要 =============================
h1(doc, "1　结论摘要")

h2(doc, "1.1　核心结论")
body(doc, "本轮评估围绕一个具体问题展开：能否用要求书提出的方式，把已经预训练好的 Qwen3-0.6B 转换成脉冲神经网络，并使其在 CPU 上更高效地运行。评估结果不是简单的可行或不可行，而是分层成立：思路成立、原样实施不成立、收缩范围后有条件成立。")

table(doc, "表 1　六项核心结论与证据强度",
      ["评估对象", "结论", "证据强度"],
      [
          ["核心思路（定常激活换算为发放频率）", "成立，即 ANN2SNN 的发放率编码，具备恒等定理", "理论确定"],
          ["原样一次性转换 Qwen3-0.6B", "不可行：时间步 T 取 16 时典型激活不足 1 个量化级", "实测"],
          ["混合转换（脉冲矩阵乘 + 模拟注意力）", "可行，精度退化预判 5%～15%（未实测）", "推断"],
          ["CPU 上更高效运行", "有条件可行：需权重二值化、自写跳零内核、小模型", "实测与上限推算"],
          ["发放率编码在 CPU 上快于同参数 ANN", "结构性不能：代价为 T 与平均发放率之积", "实测"],
          ["下一步应做什么", "收缩为千万参数级小模型，双后端内核并行推进", "决策"],
      ],
      aligns=["left", "left", "center"],
      widths=[5.4, 7.6, 2.8])

h2(doc, "1.2　基本判断")
body(doc, "要求书“用频率联系两代模”的直觉是对的，但缺少两个环节：一是第三代模型并非对所有算子都可转换，softmax 自注意力没有对应实现；二是在通用处理器上，脉冲本身不节省乘加，节省只来自少算与少读。前者决定架构必须混合，后者决定效率必须另找来源。")
body(doc, "因此本报告把结论写成三层：理论层确认发放率编码成立；实测层确认直接转换会在量化分辨率与符号信息上失效；工程层给出范围收缩后的可行规格。三层分别对应第 3、5、8 章。")

# ============================= 2 要求书解读 =============================
h1(doc, "2　要求书解读")

h2(doc, "2.1　文本与图示构成")
body(doc, "要求书正文共 11 段、417 字，另含三张手绘图。文字部分未展开第二代模型的结构，而是直接跳到转换方法；图示承担了文字未说清的三个环节，因此解读必须图文合并。")
bullet(doc, "图 1 为单次脉冲的放电曲线：快速上升、超射、随后带振荡的衰减，即动作电位形态。")
bullet(doc, "图 2 为一条近似水平的直线，对“单神经元权重恒定、与时间无”的表述。")
bullet(doc, "图 3 为两组疏密不同的脉冲串，旁边标注 RMS，对“用均方根把固定值换算成频”。")
body(doc, "三张图合起来构成一条完整的论证链：生物神经元以脉冲放电，若干脉冲的疏密承载强度，第二代模型的定常权重可以通过某种映射变成疏密。这条链的前半段成立，后半段的映射口径需要修正，具体见 3.4 节。")

h2(doc, "2.2　五项主张的逐条判定")
table(doc, "表 2　要求书五项主张的技术判定",
      ["编号", "原文主张", "技术对应", "判定"],
      [
          ["C1", "寻求把第二代快速移植到第三代的办法", "ANN2SNN 转换（权重与阈值定标）", "方法存在，但对语言模型不成熟"],
          ["C2", "理想神经元单次脉冲曲线接近生物（图 1）", "动作电位波形", "概念冗余，波形不参与运算"],
          ["C3", "若干脉冲构成单一神经元行为（图 2）", "定常权重由发放率承载", "成立"],
          ["C4", "用频率联系两代模型，以均方根换算（图 3）", "发放率编码", "方向正确，数学口径需修正"],
          ["C5", "用 PyTorch 系框架实现，需底层修改", "spikingjelly 多步展开", "成立，改动量远超预期"],
      ],
      aligns=["center", "left", "left", "left"],
      widths=[1.4, 4.6, 4.4, 5.4])
body(doc, "需要特别指出 C5 中的用词。原“这个时间可以用基于 PyTorch 的脉冲神经网络专用框架实”里“时”，实际指时间步 T，而非膜时间常数 τ。两者在实现阶段会导向完全不同的设计，方案文本应统一写作 T（time steps），避免歧义传递到代码。")

# ============================= 3 事实性知识 =============================
h1(doc, "3　事实性知识")

# ---------------- 3.1 ----------------
h2(doc, "3.1　发放率与输入的恒等关系")
body(doc, "对无泄漏的积分放电神经元（阈值 V_th、硬重置），恒定输入 x 在 T 个时间步内的平均发放率满足：")
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(4)
p.paragraph_format.space_after = Pt(4)
run = p.add_run("r = clamp(x / V_th, 0, 1)")
set_run(run, TNR, 12)
body(doc, "“发放率正比于输”。这是整个转换方案的全部理论基础，也解释了要求书为什么可以用频率把两种模型联系起来。该关系并非本报告提出，而是 Cao 等（2015）、Diehl 等（2015，权重与阈值定标）、Rueckauer 等（2017，末层膜电位读出、批归一化与偏置处理）等工作的共同基础，此处作为领域共识引用，未逐篇核验原文与版本。")
body(doc, "由该式可直接推出一个设计结论：转换场景应当使用无泄漏的积分放电神经元，而不是带泄漏的版本。泄漏会使稳态发放率偏离 x/V_th，破坏恒等关系，需要额外的补偿项才能修正。")

# ---------------- 3.2 ----------------
h2(doc, "3.2　转换可行的四个前提")
numbered(doc, "激活函数为 ReLU 类，即非负、单调、以零为下界；")
numbered(doc, "算子限于线性层、卷积、池化与批归一化，不含跨位置的归一化；")
numbered(doc, "输入为静态量，而非天然的时间序列；")
numbered(doc, "具备校准数据，可为每一层确定阈值。")
body(doc, "Qwen3 同时违反第 1 条与第 2 条：激活函数是 SiLU，注意力含 softmax。这两条不是实现细节，而是转换定理的适用边界，因此后文所有方案都必须围绕它们做取舍。")

# ---------------- 3.3 ----------------
h2(doc, "3.3　脉冲波形不参与运算")
body(doc, "图 1 画的波形在框架里并不存在。spikingjelly 的神经元输出是 0 或 1 的事件，波形不参与任何计算，参与计算的只有发放时刻与发放率。因此复现动作电位的物理形状属于无收益的复杂度：它既不影响精度，也不影响速度，只增加实现负担。")
body(doc, "转换场景真正需要确定的是三项超参数：膜时间常数、阈值、重置方式。按 3.1 节的推论，膜时间常数应设为不衰减，阈值由校准数据确定，重置采用硬重置。")

# ---------------- 3.4 ----------------
h2(doc, "3.4　均方根口径的数学后果")
body(doc, "要求书图 3 用均方根来建立固定值与频率的对应。若这里的均方根指同一时间窗内脉冲串的有效值，则二值脉冲串满足有效值等于发放率的平方根，于是权重与发放率呈平方关系：")
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(4)
p.paragraph_format.space_after = Pt(4)
run = p.add_run("RMS = √r　⟹　r ∝ w²")
set_run(run, TNR, 12)
body(doc, "这一口径的后果是压缩动态范围的方向反了。实测层内动态范围为 21 至 55 倍（见 5.1 节），经平方律放大后变为 441 至 3000 倍，量化分辨率进一步恶化。正确口径应为时间窗内的积分守恒，即发放率正比于输入的一次方；换算也不该通过计算均方根完成，而应通过逐层、逐通道的阈值定标实现。")
body(doc, "这一条是本轮评估对要求书唯一的实质性修正，且直接影响实现方案，因此单列成节。")

# ---------------- 3.5 ----------------
h2(doc, "3.5　softmax 注意力的不可转换性")
body(doc, "发放率编码覆盖的是逐点非线性与线性算子。softmax 是跨位置的指数归一化，其分母依赖同一行全部元素，脉冲域没有与之对应的实现；查询与键的乘积、按分数的加权求和同样不属于可转换算子。三条退路各有代价：")
bullet(doc, "注意力整块保留在模拟域，只把前馈网络脉冲化。精度损失最小，但架构变成混合体，不再是纯粹的第三代模型。")
bullet(doc, "改用脉冲驱动的自注意力，以逐元素乘积替代 softmax。结构上成立，但必须重新训练，属于另一条技术路线而非转换。")
bullet(doc, "用积分放电神经元近似 softmax。没有误差界，不建议采用。")
body(doc, "这一条是可行性的分水岭：接受混合架构，方案可做；不接受，则只能走重训路线。")

# ---------------- 3.6 ----------------
h2(doc, "3.6　通用处理器上能效叙事不成立")
body(doc, "脉冲把乘法累加变为纯累加，能效收益只在神经形态硬件上兑现，因为那类硬件的累加单元本身比乘加单元便宜。在通用处理器上，乘与加占用同等级资源，把乘加换成累加不会减少指令数。")
body(doc, "更关键的是访存。CPU 上单个 token 的推理成本主要由权重字节数与带宽决定，脉冲只减少激活的流量，一分钱都不减少权重的流量。同参数、同精度的情况下，脉冲网络每个 token 仍要完整读取一遍全部权重。因此效率只能来自两处：少做事，即跳过零；少读权重，即压缩位宽。")

# ---------------- 3.7 ----------------
h2(doc, "3.7　模型参数构成")
body(doc, "按配置文件推算并核对实测总数，Qwen3-0.6B 的 5.96 亿参数分布如下。该分布决“只脉冲化前馈网”能覆盖多少计算量。")
table(doc, "表 3　Qwen3-0.6B 参数构成",
      ["模块", "参数量", "占比", "说明"],
      [
          ["前馈网络（门控、升维、降维，28 层）", "约 2.64 亿", "44%", "矩阵乘主体，可脉冲化"],
          ["注意力（查询、键、值、输出，28 层）", "约 1.76 亿", "30%", "含 softmax，转换受阻"],
          ["词嵌入（与输出层共享，151936×1024）", "约 1.56 亿", "26%", "查表操作，不占算力"],
          ["合计", "5.96 亿", "100%", "实测参数总数 596.0 M"],
      ],
      aligns=["left", "center", "center", "left"],
      widths=[6.8, 2.4, 1.6, 5.0])
body(doc, "词嵌入虽占四分之一参数，却是查表而非矩阵乘，不计入算力成本。真正消耗算力的是前馈与注意力两部分的 74%，这解释了为什么混合方案把前馈网络作为脉冲化的首选目标。")

# ============================= 4 环境实测 =============================
h1(doc, "4　环境实测")

h2(doc, "4.1　硬件与软件基线")
body(doc, "本节记录实测所依赖的具体环境。版本号必须写清，因为后续所有数字都绑定在这一组版本上。")
table(doc, "表 4　实测环境基线",
      ["项目", "实测值", "对任务的含义"],
      [
          ["显卡", "RTX 4050 Laptop，6 GB，sm_89", "显存偏紧：0.6B fp32 占 2.4 GB；1.7B bf16 实测分配 3.30 GB"],
          ["处理器与内存", "i5-13500H，8 线程；15.6 GB", "推理可跑，训练吃力"],
          ["PyTorch", "2.14.1+cu130，CUDA 可用（Runtime 13.0）", "原 2.15.0+cpu 已替换为 CUDA 版；cu130 与驱动 13.1 兼容"],
          ["spikingjelly", "2.0.0", "导入与 activation_based 正常；训练路径 API 兼容性未验证"],
          ["其他依赖", "numpy 2.5.4、scipy 1.18.1、torchvision 0.29.1+cu130、torchaudio 2.11.0+cu130、modelscope 1.40.3", "数值、绘图与下载链路完整"],
          ["补装依赖", "transformers 5.23.0、safetensors 0.8.0、accelerate 1.15.0", "transformers 跨大版本，接口已在 1.7B 前向复核"],
          ["模型文件", "0.6B 1.50 GB；1.7B 两分片合计 4.06 GB（D:\\models\\Qwen3-1.7B）", "1.7B 与 bf16 精度、共享词嵌入一致"],
          ["模型加载耗时", "0.6B 30.3 s（fp32，CPU）；1.7B 约 4 s（bf16，cuda:0）", "冷启动成本可接受"],
      ],
      aligns=["left", "left", "left"],
      widths=[3.6, 6.2, 6.2])

h2(doc, "4.2　两个阻断性问题")
body(doc, "第一，PyTorch 是 CPU 版本，CUDA 不可用，但机器本身具备 6 GB 显存的 Ada 架构显卡。这意味着当前环境只能做算法验证，任何涉及训练或大规模并行的实验都必须先替换为 CUDA 版本。第二，依赖缺项较多，transformers 完全缺失，spikingjelly 虽在但未验证与新版本 PyTorch 的接口兼容性。这两项在实测开始前都不构成结论，但决定了后续路线必须把环境修复单列为前置步骤。")

h2(doc, "4.3　GPU 环境补装（后续阶段）")
body(doc, "进入下一阶段选型前，已在同一环境补装 CUDA 版 PyTorch，替换原 2.15.0+cpu。实测：torch 2.14.1+cu130、CUDA Runtime 13.0，torchvision 0.29.1+cu130、torchaudio 2.11.0+cu130；torch.cuda.is_available()=True，设备为 NVIDIA GeForce RTX 4050 Laptop GPU，计算能力 8.9（sm_89）。")
body(doc, "验证项：1024×1024 矩阵乘前向 + 反向在 GPU 完成并同步，占用 25.4 MB；0.6B 模型以 fp32 载入 cuda:0 完成一次前向，logits 位于 cuda:0，显存占用 2401.9 MB。transformers 5.23.0、spikingjelly.activation_based、numpy/scipy/safetensors/accelerate 导入正常。")
body(doc, "残留限定：CUDA wheel 为 cu130（CUDA 13.0），与驱动 CUDA 13.1 兼容；本机 6 GB 显存仍为硬约束，1.7B BF16 权重约 3.4 GB 可放下，4B BF16 约 8 GB 需 INT8 或分层卸载；全量微调的优化器状态在本机显存内仍装不下，后训练以 LoRA/QLoRA 为主。")

h2(doc, "4.4　Qwen3-1.7B GPU 基线复测（主选模型对照）")
body(doc, "主选 Qwen3-1.7B 落地后，在与 0.6B 相同的两条提示词上重测基线，作为后续蒸馏与转换的对照基准，不再引用 0.6B 基线作为 1.7B 对照。模型载入 cuda:0，精度 bf16（fp32 约 6.8 GB 放不下），eager 注意力；config 为 28 层、hidden 2048、intermediate 6144、16 注意力头 / 8 KV 头、词表 151936、tied 嵌入。载入后显存分配 3303.8 MB、预留 4212.0 MB，6 GB 卡有余量。")
table(doc, "表 53　Qwen3-1.7B GPU 基线指标（N_GEN=24，warmup 1 次 4 token，单次测量）",
      ["样本", "词元", "ppl", "CE loss", "解码中位时延 / ms", "解码平均时延 / ms", "吞吐 / tok·s⁻¹"],
      [
          ["EN", "34", "45.59", "3.820", "57.4", "59.2", "16.9"],
          ["ZH", "40", "75.66", "4.326", "53.8", "56.5", "17.7"],
      ],
      aligns=["center", "center", "center", "center", "center", "center", "center"],
      widths=[1.4, 1.2, 1.6, 1.6, 2.4, 2.4, 1.8], size=10)
body(doc, "读数：1.7B 基线 ppl 明显低于 0.6B 旧基线（EN 84.01 / ZH 107.51），与规模上一档的方向一致；但两者存在精度（bf16 对 fp32）与设备（GPU 对 CPU）差异，跨规模比较必须带此限定。基线自身余弦与 top5 重叠为 1；24 步生成 logits 已落盘为对照文件，供后续候选臂比较。贪心续写退化为重复（EN「: 1000000000000000000000」，ZH「: 1. 1. 1. 1. 1. 1. 1. 1」），属短提示下的贪婪退化，不据此判断生成质量。")
body(doc, "局限：两条提示词、单次测量、未重复统计方差；仅测基线前向与贪心解码，未测 beam/采样、长文本、多语言与代码；bf16 溢出风险未在全激活范围扫描；1.7B 的 CPU 解码速度与 4B 卸载/INT8 可行性未测。")

# ============================= 5 实验记录 =============================
h1(doc, "5　实验记录")
body(doc, "本章按时间顺序记录十一项实验。每项实验均给出目的、配置、数据与局限四部分。局限部分的写法刻意保留，因为多数数字的方向可靠而幅度存疑，去掉限定语会导致误用。")

# ---------------- 5.1 ----------------
h2(doc, "5.1　实验一：全模型激活统计")
body(doc, "目的是判定发放率编码能否承载真实激活分布。方法是在 Qwen3-0.6B 上做一次只读前向，对 28 层的全部线性层与激活函数输出挂钩子，取输入张量的统计量。样本为一条 53 个词元的英文句子，精度 fp32，设备 CPU。")
body(doc, "先看代表层的取值。负值占比一列最为关键，它决定符号信息能否被非负的发放率承载。")
table(doc, "表 5　代表层的激活统计（激活函数输出，即前馈网络降维层的输入）",
      ["层序号", "均方根", "最大绝对值", "最大/均方根", "99.9 分位/均方根", "负值占比"],
      [
          ["0", "0.632", "3.0", "4.7", "3.9", "60.8%"],
          ["1", "2.578", "7.1", "2.8", "2.6", "90.8%"],
          ["5", "0.120", "0.4", "3.7", "3.4", "6.3%"],
          ["13", "0.127", "0.6", "5.1", "3.6", "37.6%"],
          ["20", "0.239", "1.0", "4.4", "3.5", "18.9%"],
          ["27", "10.019", "275.9", "27.5", "19.0", "66.5%"],
      ],
      aligns=["center", "right", "right", "right", "right", "right"],
      widths=[2.0, 2.4, 2.8, 3.0, 3.4, 2.4])
body(doc, "28 层汇总后得到两组量级不同的数据：符号侧，负值占比均值 33.6%，范围 2.5% 至 90.8%；幅度侧，降维层输入的动态范围均值 21.2 倍，最大 55.4 倍。")
table(doc, "表 6　28 层汇总统计",
      ["指标", "均值", "极值"],
      [
          ["激活函数输出负值占比", "33.6%", "2.5% ～ 90.8%"],
          ["激活函数输出 最大/均方根", "8.4", "最大 42.3"],
          ["降维层输入 最大/均方根", "21.2", "最大 55.4"],
          ["升维层输入 最大/均方根", "23.2", "最大 32.0"],
          ["注意力输出层输入 最大/均方根", "10.1", "最大 15.5"],
      ],
      aligns=["left", "center", "center"],
      widths=[8.0, 3.0, 5.0])
figure(doc, "fig1_activation.png",
       "图 1　激活分布随层变化（柱为负值占比，折线为动态范围）")
body(doc, "图 1 显示出两个无法用单一阈值概括的特征。其一，负值占比在层间剧烈波动，第 1 层高达 90.8%，第 5 层只有 6.3%，说明符号处理不能按全局常数设计。其二，动态范围在第 19 层与第 27 层出现尖峰，峰值与邻近层相差数倍，说明阈值标定必须逐层进行。")
body(doc, "本项实验的局限必须与数据同时引用：样本仅一条 53 词元的英文句子，无法代表中文、代码、长文本与多轮对话的尾部分布；统计在批与序列的全部元素上聚合，掩盖了词元之间与位置之间的差异；只可视化了 6 个代表层，全部 28 层原始数据另存为文件；统计对象是前向输入，不含反向；未验证 bf16 精度下的溢出风险。因此 33.6% 与 21.2 倍应作为量级判断使用，不宜作为精确常数写入设计指标。")

# ---------------- 5.2 ----------------
h2(doc, "5.2　实验二：量化分辨率估算")
body(doc, "本项不是独立测量，而是由实验一的数据推导。做法是：按每层的最大绝对值确定阈值，计算典型取值（一个均方根）可分辨出多少个量化级，级数等于时间步与均方根之积除以最大绝对值。")
table(doc, "表 7　时间步与量化级数（按层最大绝对值定阈值）",
      ["输入位置（动态范围）", "T=16", "T=32", "T=64", "T=128", "T=256"],
      [
          ["降维层（21.2）", "0.76", "1.5", "3.0", "6.0", "12.1"],
          ["升维层（23.2）", "0.70", "1.4", "2.8", "5.6", "11.1"],
          ["注意力输出层（10.1）", "1.59", "3.2", "6.3", "12.6", "25.3"],
      ],
      aligns=["left", "right", "right", "right", "right", "right"],
      widths=[5.5, 2.1, 2.1, 2.1, 2.1, 2.1])
figure(doc, "fig2_resolution.png",
       "图 2　量化级数随时间步的变化（红色虚线为 1 个量化级的信息临界）")
body(doc, "图 2 的读法是看曲线与红色虚线的交点。降维层与升维层的曲线在 T 取 16 至 32 之间仍贴着临界线以下，意味着此时几乎全部典型激活只能被判“不”“发一”，信息被压缩成二值。要拿到 6 个可用级数，T 需达到 128，而这时计算量已是稠密实现的数十倍。")
body(doc, "本项局限有三点。其一，这是最坏情形的估算，即按最大绝对值统一确定阈值；逐通道标定配合分位裁剪会有改善，改善幅度未实测。其二，推导只取均方根一个统计量，未考虑分布形状。其三，注意力输出层的动态范围较小，级数明显更好，说明各层不能采用同一套时间步参数。")

# ---------------- 5.3 ----------------
h2(doc, "5.3　实验三：CPU 推理速度")
body(doc, "目的是给出可将方案折算到实际时间尺度的基准。测试在同一 0.6B 模型上进行，批大小为 1，未启用缓存优化之外的任何加速。")
table(doc, "表 8　CPU 推理速度实测与折算",
      ["场景", "实测", "折算"],
      [
          ["预填充 53 词元", "1.27 秒，约 41.8 词元/秒", "—"],
          ["逐词生成", "0.16 秒/词元", "—"],
          ["折算到 T=16 的脉冲实现", "—", "约 2.6 秒/词元，即 0.4 词元/秒"],
          ["折算到 T=64 的脉冲实现", "—", "约 10 秒/词元"],
          ["折算到 100 词元的生成任务", "—", "T=16 时约 4.3 分钟"],
      ],
      aligns=["left", "left", "right"],
      widths=[6.2, 5.2, 4.6])
body(doc, "本项局限最需要提示。逐词生成的计时中，缓存复用方式未严格守恒，存在重复计算的可能，因此 0.16 秒应视为量级估计而非精确基准；全部数据为单次测量，没有重复试验与方差；未启用 bf16，未测多线程扩展，未测显卡路径。引用时应写“约二百毫秒量”，不宜写成两位有效数字的定值。")

# ---------------- 5.4 ----------------
h2(doc, "5.4　实验四：稠密与稀疏矩阵乘")
body(doc, "目的是检“脉冲稀疏能省算”这一假设在 CPU 上是否成立。测试对象是 Qwen3 前馈网络升维层的形状，即 1024 维输入、3072 维输出，批大小为 1。稀疏实现采用按活跃输入取行再求和的写法，活跃行数按比例随机确定。")
table(doc, "表 9　稠密与稀疏实现对比（单次前向）",
      ["实现", "单步耗时", "T=8 累计", "相对稠密"],
      [
          ["numpy 稠密 fp32", "0.158 毫秒", "—", "1.00 倍（39.8 GFLOP/s）"],
          ["PyTorch 稠密 fp32", "0.124 毫秒", "—", "0.78 倍（50.5 GFLOP/s）"],
          ["稀疏 95%（51 个活跃输入）", "0.032 毫秒", "0.259 毫秒", "1.64 倍慢"],
          ["稀疏 90%（102 个活跃输入）", "0.047 毫秒", "0.377 毫秒", "2.39 倍慢"],
          ["稀疏 80%（204 个活跃输入）", "0.073 毫秒", "0.584 毫秒", "3.70 倍慢"],
          ["稀疏 70%（307 个活跃输入）", "0.470 毫秒", "3.756 毫秒", "23.76 倍慢"],
          ["稀疏 50%（512 个活跃输入）", "0.792 毫秒", "6.339 毫秒", "40.10 倍慢"],
          ["稀疏 10%（921 个活跃输入）", "1.480 毫秒", "11.836 毫秒", "74.88 倍慢"],
      ],
      aligns=["left", "right", "right", "right"],
      widths=[6.0, 3.0, 2.9, 4.1])
figure(doc, "fig3_sparsity.png",
       "图 3　稀疏度与耗时（左：单步耗时；右：T=8 累计与稠密的比值）")
body(doc, "图 3 给出两个与直觉相反的读数。第一，在 95% 稀疏度下单步比稠密快 4.9 倍，但乘以 8 个时间步后反而慢 1.64 倍——瓶颈不是稀疏度，而是时间步的乘法效应。第二，活跃行从 204 增至 307 时耗时由 0.073 毫秒跃升至 0.470 毫秒，这是工作集跨出二级缓存的台阶，说明稀疏收益对数据规模极其敏感，不能按线性外推。")
body(doc, "由此可导出本项目的核心判据：脉冲实现的等效工作量约等于时间步与平均发放率之积，只有该积小于 1 才可能胜过稠密实现。")
figure(doc, "fig4_cost.png",
       "图 4　等效工作量矩阵（时间步与平均发放率之积，相对稠密实现的倍数）")
body(doc, "图 4 显示，绿色区域只有左下角一行，即 T 不超过 8 且平均发放率不超过 0.1 的组合。而 5.2 节的结论是精度要求把 T 推向 32 以上，两者直接冲突——这就“发放率编码在 CPU 上结构性亏”的完整表述。")
body(doc, "本项局限有四点。其一，稀疏索引为随机采样，未模拟真实脉冲在通道维上的聚集性，真实脉冲的缓存行为可能更好也可能更差。其二，只测了单步的取行求和，未测多步共享输入的批式实现。其三，实现语言为 numpy，其花式索引自带约三至五倍开销，因此表中的稀疏数字是实现层面的下界，不代表理论上限。其四，全部为单次测量，无方差。")

# ---------------- 5.5 ----------------
h2(doc, "5.5　实验五：量化基线与位打包")
body(doc, "目的是确认真正的竞争基线，并检验权重压缩这一替代路径。竞争基线选同尺寸的 int8 动态量化线性层；替代路径选二值权重的位打包实现，以按位与加逐位计数替代乘加。")
table(doc, "表 10　三种实现的耗时与内存",
      ["实现", "单次耗时", "权重体积", "备注"],
      [
          ["fp32 线性层", "0.177 毫秒", "12.0 MB", "基线"],
          ["int8 动态量化", "0.239 毫秒", "约 3.0 MB", "反而慢 0.74 倍"],
          ["位打包（T=8，发放率 0.02 至 0.4）", "1.270 毫秒", "0.38 MB", "耗时不随发放率变化"],
      ],
      aligns=["left", "right", "right", "left"],
      widths=[6.2, 2.9, 2.5, 4.4])
figure(doc, "fig5_impl.png",
       "图 5　实现对比（左：耗时；右：权重体积）")
body(doc, "图 5 有三个读数。第一，int8 动态量化在单 token 场景反而比 fp32 慢，因为动态量化要在运行时额外量化激活，开销压过了收益——说明基线不能想当然，必须实测最优工程实现。第二，位打包版本的耗时与发放率完全无关，因为逐位计数算子不会跳过零字，把 32 倍的压缩优势全部浪费在计算零上。第三，权重压缩本身确实成立，12.0 MB 降至 0.38 MB。")
body(doc, "本项局限：二值权重为随机生成，未经训练，因此该实验只证明机制可行，不证明精度可用；未测跳零字加索引取行的变体，而这正是下一步要做的；未测手写向量化内核，理论上限来自访存带宽与指令吞吐的推算，不是实测值。")

# ---------------- 5.6 实验六 ----------------
h2(doc, "5.6　实验六：同上下文重复前向的稳定性与收益")
body(doc, "目的是检验对同一段上下文多次前向能否带来精度提升，并测量前向输出的确定性与稳定性。模型处于 eval 模式、fp32、CPU；英文 31 个词元、中文 30 个词元各重复 9 次前向，记录困惑度、top-1/top-5、logits 余弦、最大与平均绝对差及时延。")
table(doc, "表 11　重复前向稳定性实测（9 次重复）",
      ["样本", "词元", "重复", "困惑度", "top1 一致", "top5 重叠", "余弦", "时延（ms）"],
      [
          ["英文", "31", "9", "36.9521", "100%", "100%", "1.0000", "258.5±34.2"],
          ["中文", "30", "9", "137.4087", "100%", "100%", "1.0000016", "246.7±26.1"],
      ],
      aligns=["center", "center", "center", "right", "center", "center", "center", "right"],
      widths=[1.8, 1.5, 1.4, 2.2, 1.8, 1.8, 1.8, 2.7])
body(doc, "两种语言的 logits 最大与平均绝对差均为 0（中文余弦偏差不超过 1×10⁻⁷），说明 eval 模式下前向完全确定，重复不改变输出分布。跨上下文 logits 余弦为 0.6402（同上下文为 1.0），输出随输入变化，没有退化为常数。")
body(doc, "由此得到三点读数：第一，重复前向不带来精度提升，单次前向已经收敛，转换与加速方案不应指望“多次前向取平均”；第二，时延抖动 26 至 34 毫秒（约 10% 至 13%）来自线程调度，速度基准必须取多次中位数，不能用单次计时；第三，中文困惑度 137.4 远高于英文 36.95，属小模型中文拟合偏弱，与稳定性无关。")
body(doc, "本项局限：9 次重复、两条短样本；仅 eval 模式（dropout 关闭）；未测训练态与梯度行为；未测长上下文。")

# ---------------- 5.7 实验七 ----------------
h2(doc, "5.7　实验七：矩阵对角置零消融")
body(doc, "目的是检验矩阵对角元素对模型输出的贡献，分“权重矩阵对角”与“注意力分数矩阵对角”两类。变体 A 对所有二维权重矩阵 W[out, in] 令 W[i, i]=0（非方阵取较短边长），共置零 201,728 / 595,984,384，占 0.034% 参数；变体 B 把每层每头 QK^T 分数矩阵的对角 i=j 置为 -inf，屏蔽自连接；基线为完整模型首次前向。")
table(doc, "表 12　对角置零消融结果（相对完整模型基线）",
      ["变体", "样本", "基线困惑度", "消融困惑度", "相对变化", "top1 一致", "top5 重叠", "余弦"],
      [
          ["A 权重对角", "英文", "36.9521", "39.4955", "+6.9%", "是", "100%", "0.9983"],
          ["A 权重对角", "中文", "137.4087", "138.7676", "+1.0%", "否", "100%", "0.9993"],
          ["B 注意力对角掩码", "英文", "36.9521", "31165.85", "+84241%", "否", "0%", "0.4263"],
          ["B 注意力对角掩码", "中文", "137.4087", "44638.13", "+32386%", "否", "0%", "0.5830"],
      ],
      aligns=["left", "center", "right", "right", "right", "center", "center", "center"],
      widths=[2.8, 1.4, 2.1, 2.1, 1.9, 1.5, 1.5, 1.5])
body(doc, "实现校验：掩码后注意力权重对角严格为 0，权重与 logits 全程无 NaN；首行（无合法历史位置）softmax 退化为均匀分布，未产生数值崩溃。")
body(doc, "读数有两条。其一，权重对角的冗余度高：通道间直接自映射占比极小，置零后 top5 候选完全保留，仅中文 top1 在“在”与“这”两个近义词元间翻转；对角权重可在后续剪枝与二值化中优先处理。其二，注意力自连接不可去除：屏蔽对角后输出分布崩塌，困惑度暴涨两个数量级以上，模型在注意力路径上依赖当前位置信息——这再次佐证 3.5 节的判断，混合方案中注意力必须保留在模拟域。")
body(doc, "本项局限：两条短样本；变体 B 是结构性压力测试，不是 SNN 转换中的实际操作；未测量置零后重训练能恢复多少精度；嵌入行的 1024 条对角与词表相关，解释时需单独看待。")

# ---------------- 5.8 实验八 ----------------
h2(doc, "5.8　实验八：X 型双对角带状剪枝")
body(doc, "目的是在实验七细主对角（冗余度高）的基础上，把对角带放粗，检验把参数量压到约 3/4 时模型能否保持精度。掩码在归一化坐标 u=i/(m-1)、v=j/(n-1) 上定义：主带 |u-v|≤b 与反对角带 |u+v-1|≤b 的并集内置零；二分求解带宽 b=0.0674，使置零条目凑到总量约 25%。不重训，采用保形置零，即置零权重不参与贡献，等价于未重训剪枝的前向行为。")
table(doc, "表 13　X 带状剪枝结果（移除 25.16%，剩余 74.84%）",
      ["样本", "基线困惑度", "消融困惑度", "相对变化", "top1 一致", "top5 重叠", "余弦", "最大绝对差"],
      [
          ["英文", "36.9521", "2,078,667", "+5,625,204%", "否", "0%", "0.3868", "22.13"],
          ["中文", "137.4087", "503,668", "+366,447%", "否", "0%", "0.4714", "18.26"],
      ],
      aligns=["center", "right", "right", "right", "center", "center", "center", "right"],
      widths=[1.6, 2.2, 2.4, 2.4, 1.5, 1.5, 1.5, 1.7])
body(doc, "规模核对：置零 149,929,692 / 595,984,384，占 25.16%，剩余 74.84%，约为原参数量的 3/4；嵌入置零 25.15%、各层 25.16%，比例均匀，无超删。核验方面，合成 8×8 掩码确认 X 条纹方向正确（带内置零、带外保留），权重与 logits 全程无 NaN，基线困惑度与实验七完全一致。")
body(doc, "读数有两条。第一，把对角带放粗到移除 25% 权重后模型崩塌：两种语言的 top5 候选全部换掉，logits 余弦跌到 0.39 至 0.47。与实验七 A（0.034% 置零、余弦 0.998）对照可见，对角位置的冗余度只在极薄带宽内成立，25% 量级的权重移除在未重训条件下不可接受。第二，这再次支持范围收缩决策：在 0.6B 上做结构压缩必须配合重训或量化感知训练，CPU 推理侧不应直接剪枝预训练权重。")
body(doc, "本项局限：保形置零，稠密布局下权重字节数未减少，物理内缩与稀疏存储的体积、矩阵乘收益未测；未做移除比例扫描，5%、10%、15% 的临界点未知；未隔离嵌入与各层的损伤贡献；未重训。")

# ---------------- 5.9 实验九 ----------------
h2(doc, "5.9　实验九：移除比例扫描定位崩塌台阶")
body(doc, "实验七 A（0.034% 置零、完好）与实验八（25.16% 置零、崩塌）之间跨了多个档位，无法判断是“加反对角线”这一步、还是“带宽放粗、移除比例上升”触发了崩塌。本项在 pristine 权重克隆上逐点恢复后施加掩码，不重训、保形置零，沿移除比例做细扫描，并设仅主带对照臂以分离反对角线的贡献。")
body(doc, "共设四个臂：main_exact 为仅主对角精确置零（复现实验七 A）；double_exact 为主加反对角精确置零（细双对角）；main_band 为仅主带 |u-v|≤b（对照臂，剔除反对角贡献）；x_band 为主带与反对角带的并集（复现实验八）。带宽在 1024 方形网格上二分求解，每点记录中英文的困惑度、top-1、top-5 重叠、余弦、最大与平均绝对差、时延及实际置零比例。")
table(doc, "表 14　移除比例扫描结果（各臂相对完整模型基线）",
      ["臂", "置零比例", "EN ppl", "EN 余弦", "EN top5", "ZH ppl", "ZH 余弦", "ZH top5"],
      [
          ["baseline", "0.00%", "36.95", "1.0000", "100%", "137.41", "1.0000", "100%"],
          ["main_exact", "0.034%", "39.50", "0.9983", "100%", "138.77", "0.9993", "100%"],
          ["double_exact", "0.068%", "40.98", "0.9970", "100%", "140.94", "0.9988", "100%"],
          ["x_band", "0.41%", "41.71", "0.9708", "80%", "144.25", "0.9888", "100%"],
          ["main_band", "0.59%", "45.65", "0.9080", "40%", "168.61", "0.9797", "100%"],
          ["x_band", "0.80%", "49.20", "0.9692", "60%", "179.86", "0.9761", "80%"],
          ["main_band", "1.18%", "63.41", "0.8948", "20%", "282.87", "0.9562", "60%"],
          ["x_band", "1.19%", "54.67", "0.8544", "40%", "223.87", "0.9685", "80%"],
          ["main_band", "1.95%", "118.46", "0.8695", "20%", "1,987.99", "0.9005", "40%"],
          ["x_band", "1.96%", "74.13", "0.7787", "20%", "301.82", "0.9511", "60%"],
          ["main_band", "5.02%", "78,607", "0.6600", "0%", "42,162", "0.6254", "0%"],
          ["x_band", "5.03%", "2,755.77", "0.5824", "0%", "1,980.10", "0.8122", "20%"],
          ["x_band", "9.92%", "920,219", "−0.3065", "0%", "2,890,408", "−0.1313", "0%"],
          ["main_band", "10.09%", "1,656,522", "0.5072", "0%", "2,152,957", "0.7041", "0%"],
          ["x_band", "15.03%", "12,471,860", "0.4061", "0%", "7,639,091", "0.6354", "0%"],
          ["x_band", "20.00%", "57,344,298", "0.4438", "0%", "640,652", "0.4366", "0%"],
          ["main_band", "24.98%", "10,985,761", "0.3427", "0%", "5,817,509", "0.6036", "0%"],
          ["x_band", "25.16%", "2,078,667", "0.3868", "0%", "503,668", "0.4714", "0%"],
      ],
      aligns=["left", "center", "right", "center", "center", "right", "center", "center"],
      widths=[2.1, 1.7, 2.0, 1.6, 1.5, 2.1, 1.6, 1.5], size=9.5)
figure(doc, "fig6_xband_sweep.png",
       "图 6　移除比例扫描曲线（左：困惑度对数坐标；右：logits 余弦，分臂对照）")
body(doc, "归因读数有四条。第一，加反对角线本身不是崩塌步骤：main_exact 到 double_exact（0.034% 到 0.068%）代价极小，余弦不低于 0.997、top5 全保留，困惑度仅由 39.5 升至 41.0（英文）、138.8 升至 140.9（中文）。")
body(doc, "第二，崩塌由移除比例（带宽）驱动，而非“有两条对角”：仅主带在 5.02% 已 top5 全失、英文困惑度 7.86 万，与 X 带 5.03% 同量级，反对角不是元凶。")
body(doc, "第三，台阶位置可分四段：不超过 0.07% 完好（余弦不低于 0.997，top5 100%）；0.4% 至 0.8% 轻度损伤（余弦 0.97 至 0.98，top5 60% 至 100%）；1.2% 至 2% 中度损伤（余弦 0.87 至 0.96，top5 20% 至 60%）；约 5% top5 基本清零、困惑度陡增（英文 2.8 千至 7.9 万）；不低于 10% 输出破坏，余弦逼近或跌破 0。困惑度陡增区间在 2% 至 5%；任意指标开始松动的起点约在 0.4%。")
body(doc, "第四，崩塌后余弦非单调（10% 附近出现负值与噪声），此时余弦不可再作为解释性指标。")
body(doc, "本项局限：两条短样本；保形置零、未重训、未做恢复实验；比例轴把带宽与模块分布混在一起，未隔离嵌入与各层的损伤贡献；未做结构化剪枝与随机剪枝的对照；0.4% 以下、2% 至 5% 之间分辨率仍有限。")

# ---------------- 5.10 实验十 ----------------
h2(doc, "5.10　实验十：单层小层拟合大层")
body(doc, "目的是取模型一个代表层的前馈网络（1024 维输入、1024 维输出），用更小中间维的同构门控多层感知机作小层，在随机生成、线性无关的数据上拟合冻结大层的行为，预期充分拟合甚至过拟合；随后把小层替换进模型，在真实中英文样本上评测效果。")
body(doc, "配置为：冻结第 13 层前馈网络；小层由门控、升维、降维三个线性层组成，中间维取 256、512、768 三档，激活为 SiLU；随机输入服从标准正态分布，样本数 4096、列满秩；AdamW 优化（学习率 1e-3，权重衰减 1e-4），30 轮，批大小 512，按 90% 训练、10% 验证划分。拟合指标为逐样本余弦、相对 L2 与均方误差。")
table(doc, "表 15　随机数据拟合质量（三档中间维）",
      ["中间维 h", "参数量", "占原 FFN", "训练余弦", "训练 rel L2", "训练 MSE", "验证余弦", "验证 rel L2", "验证 MSE"],
      [
          ["256", "786,432", "8.3%", "0.694", "0.716", "0.229", "0.0987", "1.252", "0.694"],
          ["512", "1,572,864", "16.7%", "0.823", "0.563", "0.140", "0.0946", "1.290", "0.735"],
          ["768", "2,359,296", "25.0%", "0.892", "0.449", "0.089", "0.0941", "1.290", "0.734"],
      ],
      aligns=["center", "right", "center", "center", "center", "right", "center", "center", "right"],
      widths=[1.7, 2.0, 1.5, 1.6, 1.7, 1.6, 1.6, 1.7, 1.6], size=9.5)
body(doc, "平凡基线诊断：随机输入下目标输出的标准差 0.674、方差 0.455；零预测的验证均方误差 0.447，均值预测 0.412。小层验证均方误差 0.69 至 0.73，差于直接预测均值，说明在验证集上没有学到可泛化的映射。")
body(doc, "真实样本拟合方面，中英文上小层输出与冻结层输出的余弦接近 0（−0.020 至 0.012），相对 L2 为 1.76 至 2.12。真实输入标准差约 1.0，接近高斯，但真实输出标准差 0.335 至 0.353，明显小于随机输入下的 0.674，两种分布并不一致。")
table(doc, "表 16　单层替换后困惑度对照（小层 h=512）",
      ["样本", "基线 ppl", "训练小层 ppl", "相对变化", "top5 重叠", "余弦", "未训练对照 ppl", "对照相对", "对照余弦"],
      [
          ["英文", "36.95", "43.09", "+16.6%", "80%", "0.9857", "42.36", "+14.6%", "0.9956"],
          ["中文", "137.41", "140.17", "+2.0%", "80%", "0.9919", "137.71", "+0.2%", "0.9972"],
      ],
      aligns=["center", "right", "right", "center", "center", "center", "right", "center", "center"],
      widths=[1.5, 1.8, 2.0, 1.6, 1.5, 1.6, 2.0, 1.6, 1.6], size=9.5)
figure(doc, "fig7_layer_fit.png",
       "图 7　小层拟合质量随中间维变化与单层替换后困惑度对照")
body(doc, "读数有三条。第一，随机数据上训练集随中间维增大拟合改善（余弦 0.69 升至 0.89），但验证集崩塌到 0.09，且均方误差差于平凡均值预测，属于严重过拟合，没有学到可泛化映射；“训练集过拟合”与设想部分吻合，但泛化失败。")
body(doc, "第二，随机高斯训练不迁移到真实激活：真实样本余弦接近 0。真实流形与高斯分布不一致，随机线性无关数据不能代表目标层的真实输入域。")
body(doc, "第三，单层替换的扰动被 28 层残差流稀释：训练小层困惑度仅英文 +16.6%、中文 +2.0%，余弦不低于 0.986；未训练对照退化更轻（英文 +14.6%、中文 +0.2%）。随机数据拟合未带来迁移收益，训练小层相对随机对照在两种语言上均未占优。")
body(doc, "本项局限：仅第 13 层一层、两条短样本；随机数据非真实分布；优化轮次与超参未调；未在真实校准激活上拟合；小层与大层同构、仅压缩中间维；未做整网重训或量化感知训练；未测量替换后的速度与体积收益。")

# ---------------- 5.11 实验十一 ----------------
h2(doc, "5.11　实验十一：低秩删参与跟随拟合")
body(doc, "本项换第 6 层前馈网络（区别于实验十的第 13 层），不从随机初始化训练小层，而是先把冻结大层的三个权重矩阵做 SVD 低秩截断、删到指定秩，得到输入输出不变的低秩小层；再在随机线性无关数据上微调保留下来的因子，让小层跟随大层行为，与实验十的随机初始化路线对照。")
body(doc, "配置为：低秩分解 W≈B·A，A 为 r×输入维、B 为输出维×r，三个矩阵各自截断到秩 r；随机输入服从标准正态分布，样本数 4096、列满秩；AdamW 优化（学习率 1e-3，权重衰减 1e-4），30 轮，批大小 512，90% 训练、10% 验证。记录截断保留的奇异值能量占比，并分别统计“仅 SVD 截断”与“SVD 加微调”两套拟合指标。")
table(doc, "表 17　低秩秩扫描：保留能量与拟合质量",
      ["秩 r", "参数量", "占原 FFN", "保留能量均值", "截断验证余弦", "截断验证 MSE", "微调训练余弦", "微调验证余弦", "微调验证 MSE"],
      [
          ["32", "393,216", "4.17%", "0.105", "0.0191", "0.683", "0.350", "0.0840", "0.723"],
          ["64", "786,432", "8.33%", "0.179", "0.0446", "0.681", "0.496", "0.0798", "0.779"],
          ["128", "1,572,864", "16.67%", "0.309", "0.1177", "0.673", "0.640", "0.1325", "0.774"],
      ],
      aligns=["center", "right", "center", "center", "center", "right", "center", "center", "right"],
      widths=[1.5, 2.0, 1.5, 1.7, 1.7, 1.6, 1.7, 1.7, 1.6], size=9.5)
body(doc, "真实样本拟合方面，三个秩上小层输出与冻结层输出的余弦均接近 0（0.002 至 0.038），相对 L2 为 1.51 至 1.75，随机高斯训练同样未迁移到真实激活。")
table(doc, "表 18　单层替换后困惑度对照（低秩小层 r=64）",
      ["样本", "基线 ppl", "微调小层 ppl", "相对变化", "top5 重叠", "余弦", "未微调 SVD 对照 ppl", "对照相对", "对照余弦"],
      [
          ["英文", "36.95", "73.16", "+98.0%", "60%", "0.9006", "53.57", "+45.0%", "0.9913"],
          ["中文", "137.41", "243.28", "+77.0%", "60%", "0.9461", "147.55", "+7.4%", "0.9940"],
      ],
      aligns=["center", "right", "right", "center", "center", "center", "right", "center", "center"],
      widths=[1.5, 1.8, 2.0, 1.6, 1.5, 1.6, 2.0, 1.6, 1.6], size=9.5)
figure(doc, "fig8_layer_prune.png",
       "图 8　低秩拟合质量、保留能量与单层替换后困惑度对照")
body(doc, "读数有四条。第一，前馈网络权重的低秩占比低：秩 128 仅保留 28% 至 33% 方差，激进低秩删参本身损失很大；要保留大部分能量需要高秩，压缩空间有限。")
body(doc, "第二，随机跟随拟合过拟合训练集、不泛化：微调后训练集余弦升至 0.64，验证集仅 0.13，真实样本余弦接近 0；微调后验证均方误差反而高于 SVD 原始近似，随机数据上的跟随训练没有带来可迁移的改善。")
body(doc, "第三，替换后微调小层退化最重：英文 +98.0%、中文 +77.0%；未微调 SVD 对照退化更轻（英文 +45.0%、中文 +7.4%）。与实验十一致，随机蒸馏没有迁移收益，微调相对 SVD 原始近似在两种语言上都未占优。")
body(doc, "第四，跨实验看，无论随机初始化还是 SVD 初始化，随机高斯数据上的跟随训练都不迁移到真实激活；单层替换的温和退化主要靠 28 层残差流稀释，不代表小层拟合成功。")
body(doc, "本项局限：仅第 6 层一层、两条短样本；随机数据非真实分布；秩扫描 32、64、128，超参与轮次未调；未在真实校准激活上拟合；未做整网重训或量化感知训练；SVD 为单层独立分解，未计层间补偿；未测量替换后的速度与体积收益。")

# ---------------- 5.12 实验十二 ----------------
h2(doc, "5.12　实验十二：真实分布校准下的小层拟合")
body(doc, "实验十、实验十一都用标准高斯 N(0,1) 作训练集，与真实层输入分布差距较大。本项先用少量真实样本把原模型前向跑一遍，抓取目标层（第 13 层前馈网络）真实输入的统计量，据此改造训练集生成逻辑，对照三种数据配方在两条架构上的拟合与替换效果，检验此前“不迁移”的结论是否由分布失配造成。")
body(doc, "真实输入分布（61 个词元，中英文合计）：整体均值 −0.0032、标准差 1.025、有效值 1.025、负值占比 50.2%；逐维标准差最小 1.18×10⁻⁵、最大 5.21；逐维均值绝对值最大 16.46。输入接近零均值单位方差，但维间方差差异很大，且存在维间相关结构。")
body(doc, "三种数据配方为：G 标准高斯 N(0,1)，复现实验十、十一口径；C 逐维校准高斯 x=μ+σ⊙z，仅匹配真实输入的逐维均值与标准差；R 真实训练样本加高斯增广 x=x_real+α·σ⊙z（α=0.3），真实留出样本不增广。两条架构为 MLP-512（从头随机初始化，对应实验十）与低秩 r=64（SVD 初始化，对应实验十一）。优化用 AdamW（学习率 1e-3，权重衰减 1e-4），30 轮，批大小 512；G、C 取 4096 合成样本，按 90% 训练、10% 验证划分。")
table(doc, "表 19　不同数据配方在真实激活上的拟合质量",
      ["架构", "配方", "训练余弦", "合成验证余弦", "真实留出余弦", "真实 rel L2", "真实 MSE"],
      [
          ["MLP-512", "G 标准高斯", "0.823", "0.823", "0.024", "1.900", "0.413"],
          ["MLP-512", "C 校准高斯", "0.881", "0.882", "0.521", "1.210", "0.279"],
          ["MLP-512", "R 真实增广", "0.944", "—", "0.624", "0.763", "0.058"],
          ["低秩-64", "G 标准高斯", "0.574", "0.574", "0.048", "1.628", "0.279"],
          ["低秩-64", "C 校准高斯", "0.685", "0.687", "0.329", "1.342", "0.297"],
          ["低秩-64", "R 真实增广", "0.820", "—", "0.585", "0.795", "0.063"],
      ],
      aligns=["center", "center", "center", "center", "center", "center", "right"],
      widths=[1.8, 1.9, 1.6, 1.7, 1.7, 1.7, 1.6], size=9.5)
table(doc, "表 20　小层替换进模型后的困惑度对照",
      ["架构", "配方", "英文 ppl", "英文相对", "英文余弦", "中文 ppl", "中文相对", "中文余弦"],
      [
          ["MLP-512", "C 校准", "46.50", "+25.8%", "0.9946", "124.39", "−9.5%", "0.9971"],
          ["MLP-512", "R 真实", "37.24", "+0.8%", "0.9997", "136.94", "−0.3%", "0.9998"],
          ["低秩-64", "C 校准", "46.12", "+24.8%", "0.9953", "128.91", "−6.2%", "0.9972"],
          ["低秩-64", "R 真实", "38.29", "+3.6%", "0.9991", "136.60", "−0.6%", "0.9990"],
          ["MLP-512", "未训练对照", "42.36", "+14.6%", "0.9956", "137.71", "+0.2%", "0.9972"],
          ["低秩-64", "SVD 对照", "42.44", "+14.8%", "0.9959", "135.50", "−1.4%", "0.9973"],
      ],
      aligns=["center", "center", "right", "center", "center", "right", "center", "center"],
      widths=[1.7, 1.7, 1.7, 1.5, 1.6, 1.7, 1.5, 1.6], size=9.5)
figure(doc, "fig9_layer_calib.png",
       "图 9　真实留出样本拟合余弦与小层替换后困惑度相对变化对照")
body(doc, "读数有四条。第一，分布失配是此前不迁移的主因之一：仅把合成输入的逐维均值、方差对齐真实分布（G 到 C），两条路线的真实留出余弦就从 0.02、0.05 升到 0.52、0.33；用真实样本增广（R）进一步到 0.62、0.59。实验十、十一在 N(0,1) 上的失败不能直接归因于小层容量或初始化路线。")
body(doc, "第二，合成验证余弦高不等于可迁移：G、C 在各自合成集上验证余弦 0.57 至 0.88，到真实域仍明显偏低；逐维边际匹配没有恢复激活流形的维间相关结构，泛化缺口依然存在。")
body(doc, "第三，真实增广路线替换后接近基线：R 路线英文仅 +0.8%（MLP）、+3.6%（低秩），中文基本持平甚至略降，余弦不低于 0.999；明显优于未训练与 SVD 对照（英文 +14.6%、+14.8%）。仅匹配边际的 C 路线英文退化 +25%，反而不如随机对照，说明只对齐均值方差不足以替代真实域。")
body(doc, "第四，两条路线的可迁移条件：在随机高斯数据下实验十、十一均不迁移；改用真实增广后，从头 MLP 与低秩 SVD 两条路线在单层替换上都能取得接近基线的结果。但 R 仅用约 49 个真实词元训练，跨文本、跨领域的泛化未验证；C 只建模边际、未建模相关，两条路线的结论强度都受限。")
body(doc, "本项局限：仅 61 个词元、两条短样本；R 训练样本极少，增广系数 α=0.3 固定未扫描；未扩充更多文本、代码与长上下文；未做整网重训或量化感知训练；低秩固定 r=64；未测量替换后的速度与体积收益；真实输入统计来自同一批评测文本，存在分布偏置。")

# ---------------- 5.13 实验十三 ----------------
h2(doc, "5.13　实验十三：真实场景速度对比 demo")
body(doc, "数据拟合好不代表可用。本项搭建可运行的对比 demo，在真实自回归续写场景下分别测量基线模型与替换实验十二小层后的改后模型，记录解码速度、吞吐、困惑度与输出偏移，并把层级微基准与端到端结果分开，定位速度变化来自哪里。")
body(doc, "配置为 CPU fp32、batch 1、8 线程；英文技术段（34 词元）与中文段（40 词元）各续写 24 个贪心解码词元；预热 2 轮后记录逐词元时延，取中位数与均值。小层为实验十二 R 配方训练结果（MLP-512 从头、低秩 r=64 SVD），权重缓存于 sub_weights 目录，重复运行不再重训。层级微基准在 8 条真实输入上重复 200 次（预热 20 次），统计单次调用时延、参数量与每词元 MAC 数。")
table(doc, "表 21　端到端自回归续写测速与质量对照",
      ["模型", "样本", "基线 ppl", "改后 ppl", "ppl 相对", "中位时延/ms", "吞吐/(tok·s⁻¹)", "相对加速", "logits 余弦", "top5 重叠"],
      [
          ["MLP-512", "英文", "84.01", "85.98", "+2.3%", "138.0", "7.24", "1.018×", "0.696", "0.125"],
          ["MLP-512", "中文", "107.51", "102.05", "−5.1%", "137.3", "7.31", "0.969×", "0.992", "0.892"],
          ["低秩-64", "英文", "84.01", "83.46", "−0.7%", "136.3", "7.29", "1.030×", "0.723", "0.125"],
          ["低秩-64", "中文", "107.51", "101.38", "−5.7%", "137.9", "7.25", "0.965×", "0.642", "0.225"],
      ],
      aligns=["center", "center", "right", "right", "center", "center", "center", "center", "center", "center"],
      widths=[1.6, 1.2, 1.5, 1.5, 1.3, 1.5, 1.6, 1.3, 1.5, 1.4], size=9)
table(doc, "表 22　替换层级微基准（原始 FFN vs 小层）",
      ["对象", "单次调用/ms", "参数量", "每词元 MAC", "MAC 占原始比例"],
      [
          ["原始 FFN", "2.400", "9,437,184", "9,437,184", "1.00"],
          ["MLP-512", "0.235", "1,572,864", "1,572,864", "0.17（1/6）"],
          ["低秩-64", "0.216", "786,432", "196,608", "0.021（1/48）"],
      ],
      aligns=["center", "center", "right", "right", "center"],
      widths=[2.2, 2.2, 2.4, 2.4, 2.6], size=9.5)
figure(doc, "fig10_speed_demo.png",
       "图 10　端到端解码时延与 FFN 层级微基准对照")
body(doc, "读数有四条。第一，层级缩减显著：替换后的 FFN 单次调用快约 10.2 倍（MLP-512）与 11.1 倍（低秩-64），MAC 分别降到原始的 1/6 与 1/48；低秩路线参数与计算量都更小。")
body(doc, "第二，端到端无可分辨收益：英文快 1.8% 至 3.0%，中文反而慢 3.1% 至 3.5%，落在实验六测得的 10% 至 13% 线程调度抖动范围内；单层替换没有产生可测的整网加速。")
body(doc, "第三，收益上限可由成本占比解释：被替换的 FFN 层级成本约 2.4 ms / 134 ms ≈ 1.8%，即使该层降到零成本，端到端上限也只省约 1.8%，与实测一致；注意力、词嵌入与其余 27 层均未压缩。")
body(doc, "第四，输出已有偏移：英文 logits 余弦 0.70 至 0.72、top5 重叠仅 0.125，单步预测已偏离基线；中文余弦分化明显（0.992 / 0.642）。困惑度变化在 ±6% 内，但 demo 提示词与校准集同批，不能代表跨文本泛化。")
body(doc, "结论：单层小层替换在当前 0.6B 规模上不产生可测的端到端速度收益；层级 MAC 缩减要转化为整网加速，必须配合多层或整网压缩，并在扣除调度噪声的基准上复测。速度 demo 本身可复现：加载基线、缓存小层权重、分别跑自回归续写、输出时延吞吐困惑度与余弦对照。")
body(doc, "本项局限：单次测量、batch 1、8 线程 CPU；仅两条提示词、贪心解码；小层在 demo 提示词上重训（74 词元校准），跨领域泛化未验；未测显存占用与权重体积；未与 int8、二值等压缩后端同台；端到端抖动未做多次重复取稳健统计。")

# ---------------- 5.14 实验十四 ----------------
h2(doc, "5.14　实验十四：多层替换的端到端收益实测")
body(doc, "单层替换看不出端到端收益，本项把小层推广到多层，扫描替换层数与替换位置，检验能否测出端到端速度收益，以及误差在多层串联下如何累加。真实前向成本高，训练集不直接用真实样本：先用少量真实提示词前向一遍，抓取每个目标层 FFN 输入的逐维均值与标准差，再生成逐维校准的合成数据 x=μ+σ⊙z。小层为 MLP-512，2048 合成样本、20 轮、batch 512，逐层独立拟合，不做层间补偿。")
body(doc, "替换臂为后 4 层（24 至 27）、后 8 层（20 至 27）、后 14 层（14 至 27）、前 8 层（0 至 7，位置对照）。")
table(doc, "表 23　多层替换后端到端测速与质量对照",
      ["臂", "样本", "基线 ppl", "改后 ppl", "ppl 相对", "中位时延/ms", "吞吐/(tok·s⁻¹)", "相对加速", "logits 余弦", "top5 重叠"],
      [
          ["后 4 层", "英文", "84.01", "314.03", "+273.8%", "136.8", "7.09", "1.001×", "0.420", "0.033"],
          ["后 4 层", "中文", "107.51", "394.63", "+267.0%", "133.3", "7.52", "1.029×", "0.316", "0.017"],
          ["后 8 层", "英文", "84.01", "671.41", "+699.2%", "125.7", "7.97", "1.089×", "0.393", "0.025"],
          ["后 8 层", "中文", "107.51", "336.14", "+212.7%", "131.8", "7.55", "1.041×", "0.315", "0.017"],
          ["后 14 层", "英文", "84.01", "1,775.48", "+2013.3%", "117.4", "8.49", "1.166×", "0.208", "0.008"],
          ["后 14 层", "中文", "107.51", "812.81", "+656.0%", "120.3", "8.29", "1.140×", "0.287", "0.025"],
          ["前 8 层", "英文", "84.01", "13,642,174", "崩溃", "135.6", "7.28", "1.010×", "0.167", "0.008"],
          ["前 8 层", "中文", "107.51", "4,561,997", "崩溃", "133.9", "7.28", "1.025×", "0.268", "0.000"],
      ],
      aligns=["center", "center", "right", "right", "center", "center", "center", "center", "center", "center"],
      widths=[1.5, 1.1, 1.5, 1.7, 1.4, 1.5, 1.6, 1.3, 1.5, 1.3], size=9)
table(doc, "表 24　各臂理论 FFN MAC 与逐层拟合余弦",
      ["臂", "替换层数", "FFN MAC（相对基线）", "逐层真实拟合余弦范围"],
      [
          ["基线", "0", "1.000", "—"],
          ["后 4 层", "4", "0.881", "0.633～0.858"],
          ["后 8 层", "8", "0.762", "0.597～0.858"],
          ["后 14 层", "14", "0.583", "0.466～0.858"],
          ["前 8 层", "8", "0.762", "0.348～0.523"],
      ],
      aligns=["center", "center", "center", "center"],
      widths=[2.4, 2.0, 3.2, 3.6], size=9.5)
figure(doc, "fig11_multilayer.png",
       "图 11　各替换臂解码时延与困惑度（对数坐标）对照")
body(doc, "读数有四条。第一，端到端速度只在多层替换后显现：后 14 层快 14.0% 至 16.6%，后 8 层 4.1% 至 8.9%，后 4 层与前 8 层落在调度噪声内；速度随替换层数上升，与 FFN MAC 缩减方向一致。")
body(doc, "第二，质量随替换层数单调恶化：后 4 层困惑度已 +267% 至 274%，后 14 层英文 +2013%；合成校准的逐层拟合不足（余弦仅 0.35 至 0.86），单层误差在多层串联下累加。")
body(doc, "第三，位置对照支持从后往前替换：同样 8 层，后 8 层困惑度 671/336，前 8 层直接崩溃到数百万级；早期层替换的扰动被后续所有层放大，靠后层替换对残差流的影响更局部。")
body(doc, "第四，速度收益尚不能在保精度前提下兑现：各臂都没有层间补偿与整网重训；可测的加速（后 14 层约 1.14 至 1.17 倍）伴随严重退化，当前口径下不存在可用的速度-精度折中。")
body(doc, "结论：多层替换在本环境下能测出端到端速度收益，但代价是困惑度严重退化；要拿到可用折中，需要更好的层拟合（更多真实校准数据、层间补偿、整网重训或量化感知训练），并在扣除线程调度噪声的稳健基准上复测。")
body(doc, "本项局限：2048 合成样本、20 轮；逐层独立拟合无补偿；两条提示词、单次测量；中间维 512 固定；未重训或量化感知训练；CPU 线程抖动未做重复统计；未测权重体积；合成数据仅匹配逐维边际，未建模维间相关。")

# ---------------- 5.15 实验十五 ----------------
h2(doc, "5.15　实验十五：隔一层换一层与连续替换对照")
body(doc, "本项检验被替换层的排布方式（连续成片与隔层打散）对误差传播和端到端收益的影响。数据口径、小层结构（MLP-512）与训练设置（2048 合成样本、20 轮、batch 512、逐层独立拟合、无层间补偿）与实验十四一致。")
body(doc, "对照按被替换层数分组：8 层为连续 last8（20 至 27，实验十四已测）与隔层 alt8（12,14,16,18,20,22,24,26）；14 层为连续 last14（14 至 27）与隔层 alt14_even（0,2,…,26）、alt14_odd（1,3,…,27）。加速比为各臂相对本次运行内自身基线；两次运行基线时延存在调度抖动，跨臂比较以各自基线归一。")
table(doc, "表 25　隔层与连续替换的端到端测速和质量对照",
      ["臂", "样本", "基线 ppl", "改后 ppl", "ppl 相对", "中位时延/ms", "相对加速", "logits 余弦", "top5 重叠"],
      [
          ["连续·8 层", "英文", "84.01", "671.41", "+699.2%", "125.7", "1.089×", "0.393", "0.025"],
          ["连续·8 层", "中文", "107.51", "336.14", "+212.7%", "131.8", "1.041×", "0.315", "0.017"],
          ["隔层·8 层", "英文", "84.01", "367.80", "+337.8%", "131.6", "1.088×", "0.440", "0.075"],
          ["隔层·8 层", "中文", "107.51", "218.87", "+103.6%", "147.2", "0.961×", "0.253", "0.042"],
          ["连续·14 层", "英文", "84.01", "1,775.48", "+2013.3%", "117.4", "1.166×", "0.208", "0.008"],
          ["连续·14 层", "中文", "107.51", "812.81", "+656.0%", "120.3", "1.140×", "0.287", "0.025"],
          ["隔层·14(奇)", "英文", "84.01", "14,893.68", "+17627.5%", "135.8", "1.054×", "0.216", "0.025"],
          ["隔层·14(奇)", "中文", "107.51", "2,680.72", "+2393.4%", "126.4", "1.119×", "0.432", "0.083"],
          ["隔层·14(偶)", "英文", "84.01", "16,272,019", "崩溃", "127.6", "1.122×", "0.118", "0.000"],
          ["隔层·14(偶)", "中文", "107.51", "35,648,627", "崩溃", "120.3", "1.176×", "0.276", "0.000"],
      ],
      aligns=["center", "center", "right", "right", "center", "center", "center", "center", "center"],
      widths=[1.7, 1.1, 1.5, 1.7, 1.5, 1.5, 1.3, 1.5, 1.3], size=9)
figure(doc, "fig12_interleave.png",
       "图 12　隔层与连续替换的困惑度（对数坐标）和端到端加速对照")
body(doc, "读数有四条。第一，同等 8 层时隔层排布误差更小：英文困惑度 368 对 671、中文 219 对 336，余弦与 top5 重叠也更好；两臂 MAC 相同（0.762），端到端加速基本一致。完好层夹在被替换层之间，局部误差不沿连续残差段累加。")
body(doc, "第二，同等 14 层时隔层反而更差：隔偶崩溃到千万级，隔奇 1.5 万 / 2.7 千，均差于连续的 1.8 千 / 813。隔层必然覆盖早期层，早期层拟合弱（余弦 0.35 至 0.52），扰动贯穿全链；连续只动后段、早期保持完好。排布优劣取决于位置，隔层并不天然更好。")
body(doc, "第三，偶臂与奇臂的差异和最后一层有关：奇臂优于偶臂，部分因拟合最好的第 27 层（余弦 0.858）落在奇集；早期层替换风险高于后段，与实验十四从后往前的次序结论一致。")
body(doc, "第四，所有 14 层臂仍严重退化：无层间补偿、无整网重训的口径下，仍不存在可用的速度-精度折中。")
body(doc, "结论：只替换后段、层数较少时，隔层打散可缓解误差沿连续残差段累加；一旦隔层覆盖早期层，弱拟合扰动被全链放大，效果反不如连续后段替换。排布选择应优先保护早期层，而不是单纯追求均匀打散。")
body(doc, "本项局限：2048 合成样本、20 轮；逐层独立拟合无补偿；两条提示词、单次测量；中间维 512 固定；未重训或量化感知训练；隔层臂新训层集中在 8 至 13 层，跨位置泛化未验；CPU 线程抖动未做重复统计；合成数据仅匹配逐维边际。")
body(doc, "配套演示脚本 demo_chat.py 把上述基线、两条单层臂、实验十四三条连续臂与前 8 层对照、实验十五三条隔层臂共 10 条臂注册到同一进程：模型只加载一次，可用命令在臂之间切换，对同一提示词做基线与当前臂的同台对照（困惑度、解码时延、吞吐、logits 余弦、top5 重叠与续写文本），也可一键输出全臂对照表，便于讲解时直观比较排布与层数的影响。脚本复用 sub_weights 缓存，不重训；命令行支持 list、demo、use <臂>、chat <文本>、compare <文本> 与交互循环。")

# ---------------- 5.16 实验十七 ----------------
h2(doc, "5.16　实验十七：低成本局部重训对照（冻结主干）")
body(doc, "实验十四、十五的多层臂用校准高斯逐层独立拟合，无层间补偿，多层替换后困惑度严重退化。本项在不做整网完全解冻的前提下，先跑开销最小的一档：冻结主干全部原始权重，只训练被替换小层，用真实增广（R 配方：真实抓取样本加 0.3σ 高斯噪声）对冻结教师做蒸馏，观察质量能否向基线恢复。选择后 4 层臂（层 24 至 27），它是多层臂中退化最轻的一档；单层臂在实验十三已用 R 配方训练过。")
body(doc, "训练设置：74 个真实 token（训练 59、验证 15），增广噪声 0.3σ，20 轮、batch 256、AdamW 学习率 1e-3；主干冻结，可训参数 6,291,456（仅 4 个替换 FFN），CPU 重训墙钟 3.82 秒。重训后权重存于 sub_weights/retrain_last4，不覆盖实验十四缓存。")
table(doc, "表 26　冻结主干重训前后对照",
      ["阶段", "样本", "基线 ppl", "改后 ppl", "ppl 相对基线", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["重训前（E14 缓存）", "英文", "84.01", "314.03", "+273.8%", "0.420", "0.033", "1.116×"],
          ["重训前（E14 缓存）", "中文", "107.51", "394.63", "+267.0%", "0.316", "0.017", "1.018×"],
          ["重训后（冻结主干）", "英文", "84.01", "161.70", "+92.5%", "0.534", "0.100", "1.114×"],
          ["重训后（冻结主干）", "中文", "107.51", "233.03", "+116.7%", "0.573", "0.083", "0.933×"],
      ],
      aligns=["center", "center", "right", "right", "center", "center", "center", "center"],
      widths=[2.3, 1.1, 1.5, 1.7, 1.5, 1.5, 1.3, 1.3], size=9)
body(doc, "逐层验证集余弦（前到后）：层 24 为 0.623 至 0.681，层 25 为 0.595 至 0.641，层 26 为 0.711 至 0.809，层 27 为 0.876 至 0.878。")
figure(doc, "fig13_retrain.png",
       "图 13　重训前后困惑度（对数坐标）与余弦、top5 重叠对照")
body(doc, "读数有四条。第一，低成本重训回收了一截质量：英文困惑度 314 降到 162（较重训前降 48.5%），中文 395 降到 233（降 40.9%）；余弦与 top5 重叠普遍上升。层 26 改善最大（0.711 至 0.809），层 27 本已拟合最好，基本持平。")
body(doc, "第二，仍未回到基线：英文仍 +92.5%、中文 +116.7%。冻结主干不提供层间补偿，74 个 token 的校准集过小，单靠小层再拟合不足以消除整网偏移。")
body(doc, "第三，速度基本不变：MAC 未变，英文加速 1.116 到 1.114；中文 0.933 落在调度抖动内。速度由小层容量决定，重训不改变计算量。")
body(doc, "第四，本档不构成整网联合微调：周边层权重未放开，层间补偿、整网重训或量化感知训练的恢复幅度列入未验证项；完全解冻开销大，本轮未做。")
body(doc, "结论：只训替换小层、用真实增广蒸馏，能把后 4 层臂的困惑度大致压低四成到一半，余弦与 top5 回升，但距基线仍有明显差距；要进一步恢复精度，需要放开周边层做局部或整网联合微调，并在更大真实数据上验证。")
body(doc, "本项局限：74 token（训练 59）；两条提示词、单次测量；主干冻结、周边层未训；R 增广幅度 0.3；未做量化感知训练；跨文本与跨领域泛化未验；CPU 线程抖动未做重复统计。")

# ---------------- 5.17 实验十八 ----------------
h2(doc, "5.17　实验十八：隔层替换臂的低成本局部重训（冻结主干）")
body(doc, "实验十五三条隔层臂（隔 8 层、隔 14 层奇、隔 14 层偶）与实验十四连续臂一样逐层独立拟合、无层间补偿，端到端退化明显。本项沿用实验十七口径：冻结主干全部原始权重，只训练被替换小层，用真实增广（R 配方：真实抓取样本加 0.3σ 高斯噪声）对冻结教师蒸馏，比较各隔层臂重训前后的可恢复性；完全解冻与周边层联合微调本轮不做。")
body(doc, "训练设置：74 个真实 token（训练 59、验证 15），增广噪声 0.3σ，20 轮、batch 256、AdamW 学习率 1e-3；主干冻结。隔 8 层臂（层 12,14,…,26）可训 12,582,912 参数、墙钟 4.18 秒；隔 14 层奇臂（层 1,3,…,27）与偶臂（层 0,2,…,26）各 22,020,096 参数、墙钟 8.22 与 8.49 秒。重训后权重存于 sub_weights/retrain_alt8、retrain_alt14_odd、retrain_alt14_even，不覆盖实验十四、十五缓存。")
table(doc, "表 27　隔层臂冻结主干重训前后对照",
      ["臂", "阶段", "样本", "基线 ppl", "改后 ppl", "ppl 相对基线", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["隔 8 层", "重训前", "英文", "84.01", "367.80", "+337.8%", "0.440", "0.075", "1.295×"],
          ["隔 8 层", "重训前", "中文", "107.51", "218.87", "+103.6%", "0.253", "0.042", "1.044×"],
          ["隔 8 层", "重训后", "英文", "84.01", "115.38", "+37.3%", "0.278", "0.042", "1.265×"],
          ["隔 8 层", "重训后", "中文", "107.51", "100.11", "−6.9%", "0.308", "0.042", "1.099×"],
          ["隔 14 层(奇)", "重训前", "英文", "84.01", "14,893.68", "+17,627.5%", "0.216", "0.025", "1.288×"],
          ["隔 14 层(奇)", "重训前", "中文", "107.51", "2,680.72", "+2,393.4%", "0.432", "0.083", "1.045×"],
          ["隔 14 层(奇)", "重训后", "英文", "84.01", "148.60", "+76.9%", "0.238", "0.025", "1.158×"],
          ["隔 14 层(奇)", "重训后", "中文", "107.51", "106.70", "−0.8%", "0.369", "0.058", "1.095×"],
          ["隔 14 层(偶)", "重训前", "英文", "84.01", "16,272,019", "崩溃", "0.118", "0.000", "1.239×"],
          ["隔 14 层(偶)", "重训前", "中文", "107.51", "35,648,627", "崩溃", "0.276", "0.000", "0.966×"],
          ["隔 14 层(偶)", "重训后", "英文", "84.01", "1,312,610", "仍崩溃", "0.051", "0.000", "1.140×"],
          ["隔 14 层(偶)", "重训后", "中文", "107.51", "700,650", "仍崩溃", "0.179", "0.000", "1.099×"],
      ],
      aligns=["center", "center", "center", "right", "right", "center", "center", "center", "center"],
      widths=[1.6, 1.2, 1.0, 1.4, 1.6, 1.5, 1.4, 1.2, 1.2], size=9)
body(doc, "逐层验证集余弦（前到后摘记）：隔 8 层各层由 0.457～0.742 升到 0.632～0.819，普遍回升；隔 14 层奇臂早期层 1/3/5/7 由 0.277～0.495 升到 0.591～0.623，但仍低于后期层，层 27 为 0.868 至 0.879、基本持平；隔 14 层偶臂层 0、层 2 重训后仅 0.441、0.384，早期层拟合仍然卡住。")
figure(doc, "fig14_retrain_interleave.png",
       "图 14　三条隔层臂重训前后困惑度（对数坐标）与余弦、top5 重叠对照")
body(doc, "读数有四条。第一，退化较轻的隔层臂重训回收明显：隔 8 层英文困惑度 367.8 降到 115.4（降 68.6%），中文 218.9 降到 100.1（降 54.3%，中文落到基线以下，在噪声范围内）；隔 14 层奇臂英文 14,893.7 降到 148.6（降 99.0%），中文 2,680.7 降到 106.7（降 96.0%），从近崩溃拉回轻损区间。")
body(doc, "第二，已崩溃的偶臂救不回：隔 14 层偶臂困惑度虽降一到两个数量级，但 top5 重叠仍为 0、余弦进一步走低（英文 0.118 到 0.051），输出仍是乱码；早期弱拟合层被整条残差链放大，冻结主干只训小层无法补偿。")
body(doc, "第三，困惑度与余弦并不同向：隔 8 层英文、奇臂中文困惑度大降，但 logits 余弦反而略降；低成本蒸馏改善边缘分布拟合，不等于全词表分布对齐。")
body(doc, "第四，速度基本不变：MAC 未变，各臂加速比落在实验十三至十五的调度抖动区间内；重训不改变计算量，端到端收益仍需多层或整网压缩配合。")
body(doc, "结论：隔层臂里退化尚轻、且未压到早期崩溃层的一档（隔 8 层、奇臂），冻结主干只训小层可显著回收困惑度；一旦隔层覆盖早期弱拟合层并已崩溃（偶臂），本档重训不能挽回。周边层联合微调、整网重训与量化感知训练的恢复幅度仍未验。")
body(doc, "本项局限：74 token（训练 59）；两条提示词、单次测量；主干冻结、周边层未训；R 增广幅度 0.3；未做量化感知训练；跨文本与跨领域泛化未验；CPU 线程抖动未做重复统计；偶臂仅作对照，未尝试解冻早期层。")

# ---------------- 5.18 实验十九 ----------------
h2(doc, "5.18　实验十九：共享词嵌入的行为模仿式压缩")
body(doc, "输入嵌入与 lm_head 共享同一张表（151,936 × 1024，155.58M 参数，约占全模型 26%）。本项沿用 FFN 替换思路：不动查表的原理对应，建一个小瓶颈模块在行为上模仿教师嵌入向量，并对照低秩裁剪（SVD 截断）与新鲜小层蒸馏两条路线，以实测为准。两条短提示词共 68 个唯一 token（训练 54、验证 14）；SVD 秩取 64、128、256，不重训；新鲜小层为 code 表 V×h 加投影 h→d（h 取 128、256），随机初始化，MSE 蒸馏 30 轮、batch 256、AdamW 1e-3，另留 h128 未训练随机对照。输出侧 lm_head 仍用教师原表，本项只压缩输入嵌入一侧。")
table(doc, "表 28　嵌入压缩各路线拟合与体积",
      ["路线", "秩/瓶颈", "保留能量", "验证余弦", "参数(M)", "体积占比", "fp32 体积"],
      [
          ["SVD r64", "64", "0.226", "0.329", "9.79", "0.063", "39.16 MB"],
          ["SVD r128", "128", "0.308", "0.392", "19.58", "0.126", "78.32 MB"],
          ["SVD r256", "256", "0.444", "0.503", "39.16", "0.252", "156.63 MB"],
          ["小层 h128 蒸馏", "128", "—", "−0.010", "19.58", "0.126", "78.32 MB"],
          ["小层 h256 蒸馏", "256", "—", "0.001", "39.16", "0.252", "156.63 MB"],
          ["小层 h128 随机对照", "128", "—", "−0.001", "19.58", "0.126", "78.32 MB"],
      ],
      aligns=["center", "center", "center", "center", "right", "center", "right"],
      widths=[2.4, 1.2, 1.4, 1.4, 1.4, 1.4, 1.6], size=9)
table(doc, "表 29　嵌入压缩后端到端对照",
      ["路线", "样本", "改后 ppl", "ppl 相对基线", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["SVD r64", "英文", "7,590.07", "+8,934.2%", "0.262", "0.050", "1.319×"],
          ["SVD r64", "中文", "2,862.61", "+2,562.6%", "0.334", "0.042", "1.044×"],
          ["SVD r128", "英文", "2,696.69", "+3,109.8%", "0.168", "0.050", "1.324×"],
          ["SVD r128", "中文", "1,307.19", "+1,115.8%", "0.300", "0.008", "1.100×"],
          ["SVD r256", "英文", "749.15", "+791.7%", "0.356", "0.100", "1.238×"],
          ["SVD r256", "中文", "520.29", "+383.9%", "0.325", "0.083", "1.102×"],
          ["小层 h128 蒸馏", "英文", "681,416", "崩溃", "0.165", "0.017", "1.225×"],
          ["小层 h128 蒸馏", "中文", "54,746,706", "崩溃", "0.124", "0.000", "0.989×"],
          ["小层 h256 蒸馏", "英文", "46,949.16", "崩溃", "0.254", "0.050", "1.252×"],
          ["小层 h256 蒸馏", "中文", "16,614.47", "崩溃", "0.290", "0.025", "0.998×"],
          ["小层 h128 随机", "英文", "33,380,247", "崩溃", "0.216", "0.008", "1.221×"],
          ["小层 h128 随机", "中文", "58,682,237", "崩溃", "0.281", "0.033", "1.004×"],
      ],
      aligns=["center", "center", "right", "center", "center", "center", "center"],
      widths=[2.4, 1.0, 1.8, 1.6, 1.4, 1.2, 1.2], size=9)
figure(doc, "fig15_embed_compress.png",
       "图 15　嵌入压缩各路线困惑度（对数坐标）、验证余弦与体积占比对照")
body(doc, "读数有四条。第一，嵌入表低秩冗余比 FFN 更低：秩 256 只保留 44.4% 能量，压到约四分之一参数时困惑度仍 +383.9%～791.7%；再降秩退化陡增，r128、r64 进入数千倍困惑度区间。")
body(doc, "第二，新鲜小层行为模仿不迁移：仅 54 个训练行，小层记住训练 token、验证余弦约为 0（−0.010、0.001），未见 token 落到随机向量；端到端崩溃，幅度与未训练随机对照同档。嵌入向量是逐 token 专属表示，不像 FFN 有可共享的输入-输出映射可供蒸馏。")
body(doc, "第三，SVD 裁剪优于新鲜蒸馏：分解覆盖全词表所有行，验证余弦 0.33～0.50；但即便最好的 r256 仍严重退化，未达可用折中。")
body(doc, "第四，嵌入压缩只省权重体积、不减解码算力：嵌入是查表而非 GEMM，各路线加速比落在调度抖动内（0.99～1.32×），没有可分辨的端到端提速。")
body(doc, "结论：在本口径下，共享嵌入不能像 FFN 那样用小层行为模仿替代；低秩裁剪是相对更好的路线，但精度代价高昂，新鲜瓶颈小层在小样本下不具迁移性。嵌入两端同时压缩、整网重训与量化感知训练、更大校准集以及词表聚类/桶编码等路线均未验。")
body(doc, "本项局限：68 唯一 token（训练 54）；两条提示词、单次测量；只压输入侧、lm_head 仍为教师表；未做整网重训/QAT；未见 token 泛化未验；未做二值/三值打包；CPU 线程抖动未做重复统计。")

# ---------------- 5.19 实验二十 ----------------
h2(doc, "5.19　实验二十：小网络代理蒸馏共享嵌入（哈希桶 MLP / IF-SNN）")
body(doc, "实验十九的新鲜路线仍是逐 token 查表结构。本项换成真正的共享编码小网络：token 经双哈希桶取码，再由小网络映射到教师嵌入向量，在全词表合成目标上蒸馏（教师表所有行均可作目标，不只 68 个真实 token），验证“换小 iNN/MLP/DNN/SNN 行为模仿”是否可行。合成目标为教师原表随机词元，每轮 8192 个；留出 4096 随机词元加 68 真实 token 评估。路线：SVD r256（实验十九基线，不重训）；HashMLP（双哈希桶 K=2048、桶码 64 维，两层 MLP 256 隐层，DNN）；HashSNN（同桶码加 IF 神经元 T=8 率编码小网络）；HashMLP 未训练随机对照。蒸馏 30 轮、batch 512、AdamW 1e-3；输出侧 lm_head 仍用教师表，只压输入嵌入一侧。")
table(doc, "表 30　小网络代理各路线拟合与体积",
      ["路线", "参数(M)", "体积占比", "随机留出余弦", "真实 token 余弦", "fp32 体积"],
      [
          ["SVD r256", "39.16", "0.252", "0.673", "0.552", "156.63 MB"],
          ["HashMLP 蒸馏", "0.558", "0.0036", "0.301", "0.063", "2.23 MB"],
          ["HashSNN 蒸馏", "0.558", "0.0036", "0.261", "0.054", "2.23 MB"],
          ["HashMLP 随机", "0.558", "0.0036", "0.003", "−0.002", "2.23 MB"],
      ],
      aligns=["center", "right", "center", "center", "center", "right"],
      widths=[2.6, 1.4, 1.4, 1.6, 1.6, 1.8], size=9)
table(doc, "表 31　小网络代理后端到端对照",
      ["路线", "样本", "改后 ppl", "ppl 相对基线", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["SVD r256", "英文", "749.15", "+791.7%", "0.356", "0.100", "0.976×"],
          ["SVD r256", "中文", "520.29", "+383.9%", "0.325", "0.083", "1.018×"],
          ["HashMLP 蒸馏", "英文", "3,322,749", "崩溃", "0.239", "0.008", "0.975×"],
          ["HashMLP 蒸馏", "中文", "92,992,564", "崩溃", "0.292", "0.025", "1.082×"],
          ["HashSNN 蒸馏", "英文", "37,073,586", "崩溃", "−0.076", "0.058", "0.910×"],
          ["HashSNN 蒸馏", "中文", "220,566,119", "崩溃", "−0.090", "0.017", "0.843×"],
          ["HashMLP 随机", "英文", "114,256", "崩溃", "0.296", "0.050", "0.843×"],
          ["HashMLP 随机", "中文", "164,851,101", "崩溃", "0.337", "0.042", "0.895×"],
      ],
      aligns=["center", "center", "right", "center", "center", "center", "center"],
      widths=[2.4, 1.0, 1.8, 1.4, 1.4, 1.2, 1.2], size=9)
figure(doc, "fig16_embed_surrogate.png",
       "图 16　小网络代理各路线困惑度（对数坐标）、验证余弦与体积占比对照")
body(doc, "读数有四条。第一，真正的小网络代理仍拟合不动嵌入：全词表合成目标上训练后，随机留出余弦 HashMLP 0.301、HashSNN 0.261，真实 token 仅 0.063、0.054，远低于 SVD 的 0.673、0.552；端到端全部崩溃。哈希桶碰撞抹去了逐 token 身份，小网络无法从共享桶码还原专属向量。")
body(doc, "第二，蒸馏只在随机留出上略高于随机对照：HashMLP 随机对照余弦 0.003 升到蒸馏 0.301，但真实 token 仍贴近 0；未见文本与真实分布上不具迁移性。")
body(doc, "第三，SVD 分解仍是相对最好路线：分解覆盖全词表行、保留主方向；但实验十九已证其压到四分之一参数 ppl 仍 +383.9%～791.7%，无可用折中。")
body(doc, "第四，SNN 率编码不优于 MLP：HashSNN 拟合余弦更低、端到端余弦转负，率编码小网络在本任务没有表现优势；嵌入压缩同样只省体积、不减查表算力。")
body(doc, "结论：把结构从“查表小层”换成“哈希 MLP/DNN/IF-SNN 小网络”并不能挽救嵌入压缩；瓶颈不在网络外形，而在嵌入向量是逐 token 专属表示、缺乏可共享的输入-输出映射，且表本身低秩冗余有限。词表聚类/桶编码细化、嵌入两端同压、整网重训/QAT、更大校准集等路线未验。")
body(doc, "本项局限：单桶配置（K=2048、双哈希、隐层 256）；合成目标取自教师表而非外部文本；68 真实 token 抽查；两条提示词、单次测量；只压输入侧；未做整网重训/QAT；未见 token 泛化未验；未做二值/三值打包；CPU 线程抖动未做重复统计。")

# ---------------- 5.20 实验二十一 ----------------
h2(doc, "5.20　实验二十一：同维可逆耦合层代理嵌入与输出层旁路诊断")
body(doc, "本项检验实验二十的崩溃是否来自代理结构的不可逆性。搭 RealNVP 式加性耦合层（两层交替掩码，1024 维同维可逆，前向 f、逆向 f⁻¹，不降维、不压参数），并在头级旁路口径下去掉输出层变换：不经 28 层主干前向、不挂代理输出头，直接用教师 lm_head 矩阵比对代理向量与教师向量的 logits/top5，隔离嵌入侧问题。合成目标为教师表随机词元，每轮 8192；留出 4096 随机词元加 68 真实 token。路线：SVD r256（不重训基线）；INN 耦合（哈希码→投影→两层可逆耦合）；HashMLP（实验二十同口径 DNN 对照，同轮次）；INN 未训练随机对照。蒸馏 30 轮、batch 512、AdamW 1e-3。可逆性数值校验：前向再逆向相对误差 1.13×10⁻⁷，双射数值成立。")
table(doc, "表 32　可逆 iNN 各路线拟合与头级旁路",
      ["路线", "参数(M)", "体积占比", "拟合·随机", "拟合·真实", "旁路 top5·随机", "旁路 top5·真实", "旁路 CE·随机/真实"],
      [
          ["SVD r256", "39.16", "0.252", "0.673", "0.552", "0.614", "0.594", "11.63 / 11.69"],
          ["INN 耦合", "0.92", "0.0059", "0.174", "0.026", "0.008", "0.000", "11.93 / 12.01"],
          ["HashMLP", "0.558", "0.0036", "0.302", "0.056", "0.016", "0.000", "11.93 / 12.00"],
          ["INN 随机", "0.92", "0.0059", "−0.001", "0.001", "0.000", "0.000", "12.09 / 12.14"],
      ],
      aligns=["center", "right", "center", "center", "center", "center", "center", "center"],
      widths=[1.9, 1.1, 1.1, 1.2, 1.2, 1.3, 1.3, 1.7], size=8.5)
table(doc, "表 33　可逆 iNN 后端到端对照",
      ["路线", "样本", "改后 ppl", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["SVD r256", "英文", "749.15", "0.356", "0.100", "1.045×"],
          ["SVD r256", "中文", "520.29", "0.325", "0.083", "1.010×"],
          ["INN 耦合", "英文", "670,613", "0.234", "0.058", "0.947×"],
          ["INN 耦合", "中文", "741,425", "0.255", "0.067", "0.879×"],
          ["HashMLP", "英文", "33,840,526", "−0.115", "0.042", "0.987×"],
          ["HashMLP", "中文", "5,441,739", "−0.130", "0.042", "0.899×"],
          ["INN 随机", "英文", "4,061,581", "0.169", "0.000", "0.946×"],
          ["INN 随机", "中文", "47,048,650", "0.272", "0.008", "0.879×"],
      ],
      aligns=["center", "center", "right", "center", "center", "center"],
      widths=[2.2, 1.0, 1.8, 1.4, 1.2, 1.2], size=9)
figure(doc, "fig17_embed_inn.png",
       "图 17　可逆 iNN 各路线困惑度（对数坐标）、拟合余弦与头级旁路 top5 对照")
body(doc, "读数有三条。第一，崩溃在嵌入/头级已经成立，与输出层变换无关：旁路口径下训练代理对真实 token 的 top5 重叠仍为 0（INN、MLP 皆然），SVD 为 0.594；向量还没进主干、没经任何代理输出头，token 身份已不可辨。logits 余弦在随机留出上偏高（0.93 量级）但不代表排序正确，top5 才是头级有效指标。")
body(doc, "第二，可逆性没有挽救拟合：INN 随机留出余弦 0.174，反低于 HashMLP 0.302；真实 token 0.026 对 0.056。耦合段双射数值成立，但入口哈希码与 128→1024 投影仍是不可逆瓶颈，信息在进入可逆段之前已丢失，可逆层无法还原。")
body(doc, "第三，端到端依旧崩溃：INN 臂 ppl 数十万级，余弦 0.23～0.26、top5 0.06 上下；HashMLP 余弦转负。各臂加速比仍落在调度抖动内（0.88～1.05×），嵌入路径只省体积、不减解码算力。")
body(doc, "结论：把代理换成同维可逆耦合层并不能保住嵌入几何；瓶颈不在网络是否可逆，而在哈希/投影入口的逐 token 信息损失。要真正检验可逆性，双射须覆盖 token→latent 全程（去掉哈希入口或用可逆编码），并在输出侧用 f⁻¹ 对齐；本项可逆段只在 1024 维耦合部分，入口不可逆，两端同压与全程可逆编码未验。")
body(doc, "本项局限：可逆部分仅限耦合段，哈希码与投影入口不可逆；单桶配置；合成目标取自教师表；68 真实 token 抽查；两条提示词、单次测量；只压输入侧；未做整网重训/QAT；未见 token 泛化未验；未做二值/三值打包；CPU 线程抖动未做重复统计。")

# ---------------- 5.21 实验二十二 ----------------
h2(doc, "5.21　实验二十二：纯可逆线性双向层代理嵌入（去掉哈希与投影）")
body(doc, "按实验二十一结论去掉哈希桶码与蒸馏投影头这两个不可逆入口，整个代理只保留一个正交可逆线性层 W：反对称 A 经 Cayley 变换生成正交 W=(I+A)⁻¹(I−A)，W⁻¹=Wᵀ；输入侧 e'=W·c，输出侧用 Wᵀ 双向共享。入口两种对照：可学习低维码表 C（V×128）加线性桥接；固定随机种子基准向量（不可学、不留码表）加正交层。合成目标为教师表随机词元，每轮 8192；留出 4096 随机词元加 68 真实 token。路线：SVD r256（不重训基线）；inn_latent（可学习码表+桥接）；inn_seed（固定种子+正交层）；inn_seed 未训练随机对照。蒸馏 20 轮、batch 512、AdamW 1e-3。")
table(doc, "表 34　纯可逆线性层各路线拟合与头级旁路",
      ["路线", "参数(M)", "体积占比", "拟合·随机", "拟合·真实", "旁路 top5·随机", "旁路 top5·真实", "旁路 CE·随机/真实"],
      [
          ["SVD r256", "39.16", "0.252", "0.673", "0.552", "0.614", "0.594", "11.63 / 11.69"],
          ["inn_latent", "19.58", "0.126", "0.320", "0.065", "0.016", "0.000", "11.93 / 12.00"],
          ["inn_seed", "1.05", "0.0067", "0.038", "0.032", "0.012", "0.006", "11.16 / 11.42"],
          ["种子随机", "1.05", "0.0067", "0.000", "−0.003", "0.000", "0.000", "12.32 / 12.44"],
      ],
      aligns=["center", "right", "center", "center", "center", "center", "center", "center"],
      widths=[1.9, 1.1, 1.1, 1.2, 1.2, 1.3, 1.3, 1.7], size=8.5)
table(doc, "表 35　纯可逆线性层后端到端对照",
      ["路线", "样本", "改后 ppl", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["SVD r256", "英文", "749.15", "0.356", "0.100", "1.004×"],
          ["SVD r256", "中文", "520.29", "0.325", "0.083", "0.907×"],
          ["inn_latent", "英文", "7,939,483", "0.230", "0.025", "0.947×"],
          ["inn_latent", "中文", "24,494,845", "0.286", "0.017", "0.907×"],
          ["inn_seed", "英文", "13,857,668", "0.171", "0.008", "0.604×"],
          ["inn_seed", "中文", "205,987,844", "0.318", "0.017", "0.746×"],
          ["种子随机", "英文", "19,947,165", "0.173", "0.000", "0.823×"],
          ["种子随机", "中文", "30,928,203", "0.234", "0.000", "0.777×"],
      ],
      aligns=["center", "center", "right", "center", "center", "center"],
      widths=[2.2, 1.0, 1.8, 1.4, 1.2, 1.2], size=9)
figure(doc, "fig18_embed_inn2.png",
       "图 18　纯可逆线性层各路线困惑度（对数坐标）、拟合余弦与头级旁路 top5 对照")
body(doc, "读数有四条。第一，固定种子加正交层学不动：train MSE 卡在 15.98（约等于教师行方差），拟合余弦 0.038、0.032，与未训练对照同档。正交变换保距保范数，无法把近正交的随机种子重排成教师嵌入的聚类几何；纯可逆线性层没有可承载逐 token 身份的参数。")
body(doc, "第二，可学习码表臂略好但仍崩溃：拟合随机 0.320、真实 0.065，旁路对真实 token top5 为 0；端到端 ppl 数百万至数千万级。身份信息只能来自可学习码表，桥接后的向量仍不保留 token 排序。")
body(doc, "第三，SVD 仍最优：旁路 top5 0.614、0.594，端到端 749、520；可逆线性与种子路线均未逼近。")
body(doc, "第四，种子臂反而更慢：正交层每步 Cayley 求解（1024 维）带来额外开销，加速比 0.60～0.75×；嵌入路径只省体积、不减解码算力的结论不变。")
body(doc, "结论：去掉哈希与投影后，纯正交可逆线性层无法充当嵌入代理；逐 token 身份必须由可学习码表承载，而低维码表加桥接仍不能保住嵌入几何。可逆性本身既无压缩收益、也未修复拟合。两端同压、可学习码表维度扫描、全程可逆编码与整网重训/QAT 未验。")
body(doc, "本项局限：inn_latent 仍保留线性桥接这一残留非可逆入口；固定种子臂码表不可学；低维 h=128、20 轮；合成目标取自教师表；68 真实 token 抽查；两条提示词、单次测量；只压输入侧；未做整网重训/QAT；未见 token 泛化未验；未做二值/三值打包；CPU 线程抖动未做重复统计。")

# ---------------- 5.22 实验二十三 ----------------
h2(doc, "5.22　实验二十三：同参数量下单层与多层小层蒸馏替换对照")
body(doc, "本项对比总参数大致相同（≈1.57M，对齐实验十三 MLP-512）时，小层做成单层、两层还是三层，蒸馏拟合与替换进模型后的端到端效果有何不同。目标为第 13 层 FFN，R 配方（真实输入加 0.3σ 高斯增广），30 轮、batch 512、AdamW 1e-3。宽度按参数预算配平：single [768] 一层隐藏；two [595,595] 两层隐藏；three [512,512,512] 三层隐藏；另设未训练单层随机对照。")
table(doc, "表 36　同参各臂拟合余弦与层级微基准",
      ["臂", "参数", "MAC", "训练余弦", "验证余弦", "真实留出余弦", "层级耗时(ms)", "层级提速"],
      [
          ["single", "1,572,864", "1,572,864", "0.965", "0.509", "0.509", "0.232", "10.16×"],
          ["two", "1,572,585", "1,572,585", "0.944", "0.529", "0.529", "0.234", "10.10×"],
          ["three", "1,572,864", "1,572,864", "0.894", "0.515", "0.515", "0.285", "8.31×"],
          ["ctrl", "1,572,864", "1,572,864", "—", "—", "−0.012", "0.274", "8.61×"],
      ],
      aligns=["center", "right", "right", "center", "center", "center", "center", "center"],
      widths=[1.6, 1.5, 1.5, 1.3, 1.3, 1.4, 1.5, 1.3], size=8.5)
table(doc, "表 37　同参各臂端到端对照",
      ["臂", "样本", "改后 ppl", "ppl 相对基线", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["single", "英文", "86.83", "+3.3%", "0.767", "0.233", "0.962×"],
          ["single", "中文", "101.42", "−5.7%", "0.596", "0.192", "0.921×"],
          ["two", "英文", "84.93", "+1.1%", "0.727", "0.150", "0.983×"],
          ["two", "中文", "103.62", "−3.6%", "0.649", "0.225", "0.967×"],
          ["three", "英文", "84.19", "+0.2%", "0.728", "0.150", "0.967×"],
          ["three", "中文", "99.17", "−7.8%", "0.640", "0.208", "0.970×"],
          ["ctrl", "英文", "82.54", "−1.8%", "0.695", "0.133", "0.948×"],
          ["ctrl", "中文", "99.47", "−7.5%", "0.988", "0.908", "0.954×"],
      ],
      aligns=["center", "center", "right", "center", "center", "center", "center"],
      widths=[1.8, 1.0, 1.6, 1.4, 1.4, 1.2, 1.2], size=9)
figure(doc, "fig19_layer_depth.png",
       "图 19　同参单层/两层/三层各臂困惑度、拟合余弦与层级提速对照")
body(doc, "读数有四条。第一，同参下深度对拟合影响很小：真实留出余弦 two 0.529 ≥ three 0.515 ≥ single 0.509，相差约 0.02；两层泛化略优，三层训练收敛更慢（训练余弦 0.894 对单层 0.965）但验证余弦未明显落后。")
body(doc, "第二，端到端三层退化最轻：英文 ppl three +0.2%、two +1.1%、single +3.3%；中文三臂均低于基线（−3.6%～−7.8%），但落在调度与样本噪声内。单层英文余弦最高（0.767），中文偏弱。")
body(doc, "第三，层级提速随深度略降：single/two 约 10.1×，three 8.31×；MAC 基本相同，慢在多层算子调度开销，而非乘加量。")
body(doc, "第四，训练臂相对随机对照的增益有限：single 英文余弦 0.767 高于对照 0.695；中文对照指标异常（余弦 0.988、top5 0.908），与小样本抖动一致，不能据此判定随机层更优。")
body(doc, "结论：在千万参数级、小校准集口径下，把 FFN 小层加深到两层/三层，相比单层既未显著提升拟合、也未在端到端保精度上形成明确优势；深度不是当前瓶颈下的有效杠杆。层级速度主要由 MAC 与算子数决定，更深只带来额外调度开销。宽度/深度联合扫描、跨文本泛化与整网重训/QAT 未验。")
body(doc, "本项局限：74 真实 token（训练约 59）、同批评测文本；单一层位；未整网重训/QAT；两条提示词、单次测量；未做二值/三值打包；CPU 线程抖动未做重复统计。")

# ---------------- 5.23 实验二十四 ----------------
h2(doc, "5.23　实验二十四：OffsetLayer 可变形偏移结构蒸馏替换对照")
body(doc, "本项复刻来源脚本（D:\\2679AIlab\\_archive\\lm\\chat.py）中 OffsetLayer 的结构：可学习均值 L 作残差基线，I_raw/J_raw 经 tanh 产生位置偏移，量级受 max_offset 与 |scale| 控制，再用双线性 grid_sample 在轴上重采样。原结构在二维特征图上沿空间轴偏移；本实验按 FFN 的位置wise 性质改为逐 token 沿通道轴重采样（N,D）→（N,1,1,D），后部接 bottleneck MLP：d→h→d（h=768，SiLU 隐层、线性末层）。口径同实验二十三：第 13 层、R 配方（+0.3σ 增广）、30 轮、BS 512、AdamW 1e-3；plain MLP 对照引用实验二十三结果，不重训。")
table(doc, "表 38　偏移层与 plain MLP 拟合余弦及层级微基准",
      ["臂", "参数", "MAC", "训练余弦", "真实留出余弦", "层级耗时(ms)", "层级提速"],
      [
          ["单层 MLP", "1,572,864", "1,572,864", "0.965", "0.509", "0.232", "10.16×"],
          ["两层 MLP", "1,572,585", "1,572,585", "0.944", "0.529", "0.234", "10.10×"],
          ["三层 MLP", "1,572,864", "1,572,864", "0.894", "0.515", "0.285", "8.31×"],
          ["偏移层 off", "1,574,145", "1,572,864", "0.964", "0.505", "0.511", "4.43×"],
          ["随机对照 ctrl", "1,572,864", "1,572,864", "—", "−0.012", "0.274", "8.61×"],
          ["偏移对照 off_ctrl", "1,574,145", "1,572,864", "—", "0.008", "0.567", "3.99×"],
      ],
      aligns=["center", "right", "right", "center", "center", "center", "center"],
      widths=[1.9, 1.5, 1.5, 1.3, 1.4, 1.5, 1.3], size=8.5)
table(doc, "表 39　偏移层后端到端对照",
      ["臂", "样本", "改后 ppl", "ppl 相对基线", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["off", "英文", "86.66", "+3.1%", "0.696", "0.125", "0.957×"],
          ["off", "中文", "100.74", "−6.3%", "0.565", "0.267", "0.983×"],
          ["off_ctrl", "英文", "79.89", "−4.9%", "0.692", "0.125", "0.973×"],
          ["off_ctrl", "中文", "102.92", "−4.3%", "0.989", "0.883", "0.989×"],
      ],
      aligns=["center", "center", "right", "center", "center", "center", "center"],
      widths=[1.8, 1.0, 1.6, 1.4, 1.4, 1.2, 1.2], size=9)
figure(doc, "fig20_offset_layer.png",
       "图 20　偏移层与 E23 plain MLP 各臂困惑度、拟合余弦与层级提速对照")
body(doc, "读数有五条。第一，拟合与 plain MLP 同档：偏移层真实留出余弦 0.505，介于单层 0.509 与三层 0.515 之间，低于两层 0.529；可变形偏移未带来拟合增益。")
body(doc, "第二，端到端退化与单层 MLP 接近：英文 +3.1%（单层 +3.3%），中文 −6.3%；英文余弦 0.696 低于单层 0.767。")
body(doc, "第三，层级速度明显更慢：偏移层 4.43×，而 plain MLP 单层/两层约 10×；MAC 相同，慢在 grid_sample 可变形采样的算子开销，而非乘加量。")
body(doc, "第四，偏移量级收敛在低位：末轮偏移幅度约 0.70（归一化坐标），训练中基本稳定，说明模型主要靠后部 MLP 拟合，偏移层只做了轻微通道重排。")
body(doc, "第五，偏移对照中文指标异常（余弦 0.989、top5 0.883），与实验二十三随机对照同属小样本抖动，不能据此判定未训练偏移层更优。")
body(doc, "结论：在本口径下，把 OffsetLayer 式可变形偏移用作 FFN 替换小层，相比同参 plain MLP 既未改善拟合、也未改善端到端保精度，反而因采样算子拉低层级速度；偏移结构不是当前瓶颈下的有效杠杆。序列轴偏移（需保留序列分组）、偏移幅度/网格扫描与整网重训/QAT 未验。")
body(doc, "本项局限：74 真实 token（训练约 59）、同批评测文本；单一层位；只做通道轴适配，未复刻原序列空间偏移；未整网重训/QAT；两条提示词、单次测量；未做二值/三值打包；CPU 线程抖动未做重复统计。")

# ---------------- 5.24 实验二十五 ----------------
h2(doc, "5.24　实验二十五：收缩比（小层参数 : 大层 FFN 参数）扫描")
body(doc, "本项沿用之前有效的 R 配方：真实层输入加 0.3σ 高斯增广，冻结主干只训单层 plain MLP（d→h→d，SiLU 隐层、线性末层），蒸馏第 13 层 FFN。大层参数 P_T = 3·d·inter = 9,437,184；小层参数 P_s = 2·d·h，收缩比 r = P_s/P_T。扫描 r 约 5% / 10% / 17% / 25% / 33%，另设未训练单层随机对照（h=461）。30 轮、BS 512、AdamW 1e-3。")
table(doc, "表 40　各收缩比拟合余弦与层级微基准",
      ["臂", "收缩比", "瓶颈 h", "小层参数", "MAC", "训练余弦", "真实留出余弦", "层级耗时(ms)", "层级提速"],
      [
          ["r5", "5.0%", "230", "471,040", "0.471M", "0.839", "0.459", "0.091", "24.83×"],
          ["r10", "10.0%", "461", "944,128", "0.944M", "0.935", "0.496", "0.166", "13.58×"],
          ["r17", "17.0%", "784", "1,605,632", "1.606M", "0.965", "0.513", "0.186", "12.12×"],
          ["r25", "25.0%", "1,152", "2,359,296", "2.359M", "0.975", "0.512", "0.288", "7.83×"],
          ["r33", "33.0%", "1,522", "3,117,056", "3.117M", "0.978", "0.519", "0.409", "5.52×"],
          ["ctrl", "10.0%", "461", "944,128", "0.944M", "—", "−0.004", "0.130", "17.37×"],
      ],
      aligns=["center", "center", "center", "right", "center", "center", "center", "center", "center"],
      widths=[1.2, 1.1, 1.0, 1.4, 1.1, 1.1, 1.3, 1.3, 1.2], size=8)
table(doc, "表 41　各收缩比端到端对照",
      ["臂", "样本", "改后 ppl", "ppl 相对基线", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["r5", "英文", "86.59", "+3.1%", "0.578", "0.167", "0.987×"],
          ["r5", "中文", "101.72", "−5.4%", "0.991*", "0.892*", "0.979×"],
          ["r10", "英文", "86.46", "+2.9%", "0.616", "0.158", "0.998×"],
          ["r10", "中文", "103.03", "−4.2%", "0.647", "0.225", "0.992×"],
          ["r17", "英文", "86.76", "+3.3%", "0.582", "0.167", "0.976×"],
          ["r17", "中文", "101.62", "−5.5%", "0.991*", "0.883*", "0.979×"],
          ["r25", "英文", "87.34", "+4.0%", "0.614", "0.150", "0.908×"],
          ["r25", "中文", "104.16", "−3.1%", "0.992*", "0.883*", "0.896×"],
          ["r33", "英文", "84.55", "+0.6%", "0.623", "0.158", "0.986×"],
          ["r33", "中文", "104.16", "−3.1%", "0.598", "0.192", "0.973×"],
          ["ctrl", "英文", "85.63", "+1.9%", "0.658", "0.117", "0.991×"],
          ["ctrl", "中文", "107.60", "+0.1%", "0.517", "0.175", "0.991×"],
      ],
      aligns=["center", "center", "right", "center", "center", "center", "center"],
      widths=[1.5, 1.0, 1.6, 1.4, 1.4, 1.2, 1.2], size=8.5)
figure(doc, "fig21_contraction.png",
       "图 21　拟合余弦、端到端困惑度、层级提速与 MAC 随收缩比对照")
body(doc, "读数有五条。第一，拟合在低收缩比即接近饱和：r5 余弦 0.459，r10 0.496，r17 0.513；此后 r25 0.512、r33 0.519，17% 到 33% 只再提升约 0.006，边际收益很小。")
body(doc, "第二，端到端 ppl 未随收缩比单调改善：英文退化在 r33 最轻（+0.6%），但 r5/r10/r17 都在 +2.9%～+3.3%，r25 反而 +4.0%；中文各臂 −3.1%～−5.5%，落在样本与调度噪声内。")
body(doc, "第三，层级速度随宽度近似线性下降：r5 24.83×、r10 13.58×、r17 12.12×、r25 7.83×、r33 5.52×；提速主要由 MAC 决定，小层越宽越慢。")
body(doc, "第四，训练集拟合随宽度上升但验证不跟随：训练余弦从 r5 0.839 升到 r33 0.978，验证/真实留出在 17% 后平台，说明更宽小层主要是记住训练 59 个 token，未转化为留出泛化。")
body(doc, "第五，标 * 的中文余弦/top5（0.991/0.892、0.991/0.883、0.992/0.883）与既往随机对照异常同属小样本抖动，不能据此判定对应臂更优；引用须带此限定。")
body(doc, "结论：本口径下收缩比存在明显收益拐点——约 10%～17% 参数即可拿到绝大部分拟合质量，继续放大到 25%～33% 几乎不增加留出余弦，却显著牺牲层级速度；端到端 ppl 在小校准集内对收缩比不敏感、以噪声为主。更宽小层的跨文本泛化、整网重训/QAT 后的速度-精度折中未验。")
body(doc, "本项局限：74 真实 token（训练约 59）、同批评测文本；单一层位；单层 plain MLP 结构；未整网重训/QAT；两条提示词、单次测量；未做二值/三值打包；CPU 线程抖动未做重复统计。")

# ---------------- 5.25 实验二十六 ----------------
h2(doc, "5.25　实验二十六：跨层普适性与拐点收缩比加密扫描")
body(doc, "本项承接实验二十五两点补充：一是在第二个层位（第 20 层）重复同一 R 配方单层 MLP 蒸馏，验证收缩比趋势是否跨层普适；二是在拐点（约 10%～17%）附近补 7%/13%/15% 档，配合 5%/10%/17%/25%/33%，使曲线平滑、排除单点偶然。大层 FFN P_T = 3·d·inter = 9,437,184；小层 d→h→d，P_s = 2·d·h，r = P_s/P_T。两层位各扫 8 档加未训练随机对照；30 轮、BS 512、AdamW 1e-3。")
table(doc, "表 42　第 13 层各收缩比拟合余弦与层级微基准",
      ["臂", "收缩比", "h", "小层参数", "训练余弦", "真实留出余弦", "层级耗时(ms)", "层级提速"],
      [
          ["r5", "5.0%", "230", "471,040", "0.839", "0.459", "0.084", "29.46×"],
          ["r7", "7.0%", "323", "661,504", "0.895", "0.489", "0.103", "24.09×"],
          ["r10", "10.0%", "461", "944,128", "0.935", "0.496", "0.133", "18.65×"],
          ["r13", "13.0%", "599", "1,226,752", "0.953", "0.503", "0.169", "14.64×"],
          ["r15", "15.0%", "691", "1,415,168", "0.960", "0.506", "0.200", "12.39×"],
          ["r17", "17.0%", "783", "1,603,584", "0.965", "0.507", "0.229", "10.82×"],
          ["r25", "25.0%", "1,152", "2,359,296", "0.975", "0.512", "0.306", "8.09×"],
          ["r33", "33.0%", "1,521", "3,115,008", "0.978", "0.511", "0.539", "4.60×"],
          ["ctrl", "10.0%", "461", "944,128", "—", "−0.004", "0.230", "10.76×"],
      ],
      aligns=["center", "center", "center", "right", "center", "center", "center", "center"],
      widths=[1.2, 1.1, 1.0, 1.4, 1.1, 1.3, 1.3, 1.2], size=8)
table(doc, "表 43　第 13 层各收缩比端到端对照",
      ["臂", "样本", "改后 ppl", "ppl 相对基线", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["r5", "英文", "86.59", "+3.1%", "0.578", "0.167", "0.952×"],
          ["r5", "中文", "101.72", "−5.4%", "0.991*", "0.892*", "1.029×"],
          ["r7", "英文", "87.42", "+4.1%", "0.625", "0.175", "0.960×"],
          ["r7", "中文", "99.30", "−7.6%", "0.992*", "0.892*", "1.012×"],
          ["r10", "英文", "86.46", "+2.9%", "0.616", "0.158", "0.966×"],
          ["r10", "中文", "103.03", "−4.2%", "0.647", "0.225", "1.022×"],
          ["r13", "英文", "84.49", "+0.6%", "0.744", "0.192", "0.968×"],
          ["r13", "中文", "102.16", "−5.0%", "0.992*", "0.883*", "1.003×"],
          ["r15", "英文", "86.91", "+3.4%", "0.767", "0.233", "0.971×"],
          ["r15", "中文", "101.96", "−5.2%", "0.992*", "0.900*", "1.002×"],
          ["r17", "英文", "86.00", "+2.4%", "0.823", "0.450", "0.979×"],
          ["r17", "中文", "102.77", "−4.4%", "0.992*", "0.908*", "1.006×"],
          ["r25", "英文", "87.34", "+4.0%", "0.614", "0.150", "0.818×"],
          ["r25", "中文", "104.16", "−3.1%", "0.992*", "0.883*", "0.767×"],
          ["r33", "英文", "86.57", "+3.0%", "0.643", "0.192", "0.815×"],
          ["r33", "中文", "101.81", "−5.3%", "0.991*", "0.875*", "0.872×"],
          ["ctrl", "英文", "85.63", "+1.9%", "0.658", "0.117", "0.846×"],
          ["ctrl", "中文", "107.60", "+0.1%", "0.517", "0.175", "0.885×"],
      ],
      aligns=["center", "center", "right", "center", "center", "center", "center"],
      widths=[1.5, 1.0, 1.6, 1.4, 1.4, 1.2, 1.2], size=8)
table(doc, "表 44　第 20 层各收缩比拟合余弦与层级微基准",
      ["臂", "收缩比", "h", "小层参数", "训练余弦", "真实留出余弦", "层级耗时(ms)", "层级提速"],
      [
          ["r5", "5.0%", "230", "471,040", "0.821", "0.611", "0.094", "25.15×"],
          ["r7", "7.0%", "323", "661,504", "0.864", "0.636", "0.099", "24.03×"],
          ["r10", "10.0%", "461", "944,128", "0.897", "0.647", "0.119", "19.98×"],
          ["r13", "13.0%", "599", "1,226,752", "0.915", "0.650", "0.185", "12.86×"],
          ["r15", "15.0%", "691", "1,415,168", "0.923", "0.660", "0.319", "7.45×"],
          ["r17", "17.0%", "783", "1,603,584", "0.928", "0.660", "0.184", "12.90×"],
          ["r25", "25.0%", "1,152", "2,359,296", "0.938", "0.664", "0.309", "7.67×"],
          ["r33", "33.0%", "1,521", "3,115,008", "0.944", "0.671", "0.445", "5.34×"],
          ["ctrl", "10.0%", "461", "944,128", "—", "−0.011", "0.133", "17.79×"],
      ],
      aligns=["center", "center", "center", "right", "center", "center", "center", "center"],
      widths=[1.2, 1.1, 1.0, 1.4, 1.1, 1.3, 1.3, 1.2], size=8)
table(doc, "表 45　第 20 层各收缩比端到端对照",
      ["臂", "样本", "改后 ppl", "ppl 相对基线", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["r5", "英文", "100.59", "+19.7%", "0.702", "0.117", "1.109×"],
          ["r5", "中文", "102.85", "−4.3%", "0.633", "0.233", "1.006×"],
          ["r7", "英文", "95.81", "+14.0%", "0.637", "0.075", "1.051×"],
          ["r7", "中文", "94.57", "−12.0%", "0.567", "0.233", "1.111×"],
          ["r10", "英文", "94.66", "+12.7%", "0.682", "0.150", "1.048×"],
          ["r10", "中文", "97.40", "−9.4%", "0.633", "0.242", "1.124×"],
          ["r13", "英文", "93.89", "+11.8%", "0.672", "0.133", "1.147×"],
          ["r13", "中文", "101.66", "−5.4%", "0.630", "0.225", "1.111×"],
          ["r15", "英文", "94.84", "+12.9%", "0.672", "0.133", "1.135×"],
          ["r15", "中文", "102.58", "−4.6%", "0.630", "0.233", "1.096×"],
          ["r17", "英文", "92.71", "+10.4%", "0.702", "0.117", "1.126×"],
          ["r17", "中文", "104.69", "−2.6%", "0.635", "0.225", "1.097×"],
          ["r25", "英文", "94.82", "+12.9%", "0.701", "0.117", "1.137×"],
          ["r25", "中文", "104.64", "−2.7%", "0.637", "0.233", "1.120×"],
          ["r33", "英文", "96.58", "+15.0%", "0.700", "0.117", "1.139×"],
          ["r33", "中文", "104.09", "−3.2%", "0.640", "0.242", "1.098×"],
          ["ctrl", "英文", "139.61", "+66.2%", "0.473", "0.108", "1.141×"],
          ["ctrl", "中文", "127.23", "+18.3%", "0.630", "0.242", "1.115×"],
      ],
      aligns=["center", "center", "right", "center", "center", "center", "center"],
      widths=[1.5, 1.0, 1.6, 1.4, 1.4, 1.2, 1.2], size=8)
figure(doc, "fig22_contraction2.png",
       "图 22　两层位拟合余弦、端到端困惑度与层级提速随收缩比对照")
body(doc, "读数有六条。第一，趋势跨层一致：两层位拟合余弦都随收缩比上升、10% 后边际递减；第 13 层在 13%～17% 进入平台（约 0.51），第 20 层整体更高（0.61 到 0.67），仍缓慢抬升但 10% 后增益明显变小。加密的 7%/13%/15% 落在相邻档之间、无跳变，拐点约 10%～17% 得到复核。")
body(doc, "第二，端到端 ppl 两层位均噪声主导、不随收缩比单调改善；第 20 层替换英文退化更重（+10.4%～+19.7%），第 13 层多在 +0.6%～+4.1%。")
body(doc, "第三，层位决定训练-对照差距：第 20 层未训练对照直接崩溃（英文 139.61、中文 127.23），训练臂相对对照增益明确；第 13 层对照未崩（英文 85.63、中文 107.60），训练臂优势不显著。")
body(doc, "第四，层级速度随 MAC 近似线性下降，两层位一致：第 13 层 29.46×→4.60×，第 20 层 25.15×→5.34×；小层越宽越慢。")
body(doc, "第五，层级拟合高不等于端到端保精度：第 20 层输入 std 1.90（第 13 层 1.02）、拟合余弦更高，但端到端英文退化反而更重，与既往“拟合不直接迁移”一致。")
body(doc, "第六，标 * 的第 13 层中文余弦/top5 高位异常（0.99/0.88 以上），与既往随机对照异常同属小样本抖动，不能据此判定对应臂更优。")
body(doc, "结论：收缩比-拟合/速度的趋势跨层普适，收益拐点约 10%～17%，更宽小层边际拟合增益小且牺牲速度；层位会改变拟合基线与端到端退化幅度，第 20 类层位替换代价高于第 13 类。更多层位扫描、跨文本泛化与整网重训/QAT 折中未验。")
body(doc, "本项局限：74 真实 token（训练约 59）、单条校准集；仅 13、20 两层位；单层 plain MLP 结构；未整网重训/QAT；两条提示词、单次测量；未做二值/三值打包；CPU 线程抖动未做重复统计。")

# ---------------- 5.26 实验二十七 ----------------
h2(doc, "5.26　实验二十七：隔层（非相邻）蒸馏的收缩比扫描")
body(doc, "本项承接 E26 单/两层位结论，把蒸馏小层布置到一组隔层位置（alt8 = 12,14,16,18,20,22,24,26，互不相邻，与 E15 隔层臂一致），在同一批收缩比下扫描，考察误差沿残差流传播后，端到端 ppl / 余弦 / top5 / 提速随收缩比的变化。大层 FFN P_T = 3·d·inter = 9,437,184；小层 d→h→d，P_s = 2·d·h，r = P_s/P_T。8 个隔层位各扫 8 档加未训练随机对照；30 轮、BS 512、AdamW 1e-3，R 配方（+0.3σ 增广）；逐层独立拟合、无层间补偿。")
table(doc, "表 46　隔层各收缩比拟合余弦与理论 FFN MAC",
      ["臂", "收缩比", "h", "单臂参数", "平均留出余弦", "FFN MAC 占基线比"],
      [
          ["r5", "5.0%", "230", "471,040", "0.584", "0.729"],
          ["r7", "7.0%", "323", "661,504", "0.604", "0.734"],
          ["r10", "10.0%", "461", "944,128", "0.619", "0.743"],
          ["r13", "13.0%", "599", "1,226,752", "0.626", "0.751"],
          ["r15", "15.0%", "691", "1,415,168", "0.631", "0.757"],
          ["r17", "17.0%", "783", "1,603,584", "0.632", "0.763"],
          ["r25", "25.0%", "1,152", "2,359,296", "0.640", "0.786"],
          ["r33", "33.0%", "1,521", "3,115,008", "0.643", "0.809"],
          ["ctrl", "10.0%", "461", "944,128", "−0.002", "0.743"],
      ],
      aligns=["center", "center", "center", "right", "center", "center"],
      widths=[1.2, 1.1, 1.0, 1.4, 1.3, 1.5], size=8)
table(doc, "表 47　隔层各收缩比端到端对照",
      ["臂", "样本", "改后 ppl", "ppl 相对基线", "logits 余弦", "top5 重叠", "相对加速"],
      [
          ["r5", "英文", "121.59", "+44.7%", "0.423", "0.042", "1.12×"],
          ["r5", "中文", "86.22", "−19.8%", "0.375", "0.150", "1.10×"],
          ["r7", "英文", "117.53", "+39.9%", "0.179", "0.033", "1.10×"],
          ["r7", "中文", "78.60", "−26.9%", "0.139", "0.042", "1.14×"],
          ["r10", "英文", "105.56", "+25.6%", "0.257", "0.033", "1.07×"],
          ["r10", "中文", "93.91", "−12.6%", "0.239", "0.025", "0.83×"],
          ["r13", "英文", "105.39", "+25.4%", "0.236", "0.042", "0.92×"],
          ["r13", "中文", "87.65", "−18.5%", "0.216", "0.033", "0.95×"],
          ["r15", "英文", "98.79", "+17.6%", "0.267", "0.075", "0.94×"],
          ["r15", "中文", "84.30", "−21.6%", "0.258", "0.033", "1.02×"],
          ["r17", "英文", "99.25", "+18.1%", "0.322", "0.067", "1.07×"],
          ["r17", "中文", "82.46", "−23.3%", "0.209", "0.042", "1.07×"],
          ["r25", "英文", "97.57", "+16.1%", "0.410", "0.075", "0.71×"],
          ["r25", "中文", "87.14", "−18.9%", "0.053", "0.033", "0.71×"],
          ["r33", "英文", "93.13", "+10.9%", "0.504", "0.158", "0.94×"],
          ["r33", "中文", "92.34", "−14.1%", "0.238", "0.025", "1.08×"],
          ["ctrl", "英文", "1,520.83", "+1710.2%", "0.150", "0.042", "1.06×"],
          ["ctrl", "中文", "983.08", "+814.4%", "0.073", "0.058", "1.05×"],
      ],
      aligns=["center", "center", "right", "center", "center", "center", "center"],
      widths=[1.5, 1.0, 1.6, 1.4, 1.4, 1.2, 1.2], size=8)
figure(doc, "fig23_interleave_contraction.png",
       "图 23　隔层平均拟合余弦、端到端困惑度与理论 FFN MAC 占比随收缩比对照")
body(doc, "读数有五条。第一，层级拟合随收缩比上升、边际递减：8 层平均留出余弦从 r5 0.584 升到 r33 0.643，10% 后增益明显变小，与 E26 单层趋势一致；靠后的层（20/22/24）拟合高于靠前层（12/14）。")
body(doc, "第二，隔层同时替换 8 层后英文退化显著：各训练臂 EN ppl 相对基线 +10.9%～+44.7%，仅在最宽 r33 才降到 +10.9%；层级拟合的小幅提升没有转化为端到端保精度，与 E26“拟合高不等于端到端优”一致。")
body(doc, "第三，中文 ppl 数值多低于基线，但余弦/top5 偏差大，属小样本噪声，不能据此判定中文被保住；ctrl 两端均崩溃（EN 1520.83、ZH 983.08），训练臂相对未训练对照增益明确。")
body(doc, "第四，理论 FFN MAC 仅降到基线 0.729～0.809：8 层被替换、每层小层 MAC 为教师的 r 倍；实测解码提速在 0.71×～1.14× 间抖动，未呈稳定加速，CPU 算子开销掩盖了理论 MAC 收益。")
body(doc, "第五，误差沿残差流叠加：单层替换（E26）英文多在 ±5% 内，隔层 8 层同时替换退化明显放大，说明逐层独立拟合的误差会在多层间累积，需要层间补偿或整网重训。")
body(doc, "结论：隔层蒸馏的层级拟合拐点仍在 10%～17%，但在本口径下 8 层同时替换无法保端到端精度，收缩比放大到 33% 也只部分回收英文退化；层间补偿、排布（连续/隔层/层数）与整网重训/QAT 后的速度-精度折中未验。")
body(doc, "本项局限：74 真实 token（训练约 59）、单条校准集；仅 alt8 一组隔层排布；单层 plain MLP 结构；逐层独立拟合、未整网重训/QAT；两条提示词、单次测量；未做二值/三值打包；CPU 线程抖动未做重复统计。")

# ---------------- 5.27 实验二十八至三十二 ----------------
h2(doc, "5.27　实验二十八至三十二：1.7B 蒸馏配方迭代")
body(doc, "本节在 1.7B GPU 路线上承接 E29 首轮顺序蒸馏，连续做了四轮配方迭代：E29 逐层 FFN 顺序扫描定位问题层；E30 扩容扩样并对问题层做局部耦合重训；E31 对欠拟合层做小参数预算扫描定位崩塌台阶；E32 反过来对健康层做激进压缩反向验证。口径统一为仅蒸馏 FFN，嵌入 / lm_head、注意力、RMSNorm 与残差保持原样；模型 28 层、hidden 2048、intermediate 6144、词表 151936，bf16、cuda:0、eager；基线 EN ppl 45.59、ZH 75.66（见 4.4 表 53）。")

h2(doc, "5.27.1　实验二十九：1.7B 逐层 FFN 顺序蒸馏（首轮扫描）")
body(doc, "配置：瓶颈比 r=0.17，h=1567，学生 6.42M 参数 / 教师 FFN 37.75M；30 轮、BS 512、AdamW 1e-3；校准 74 token（两条原始提示词）；R 增广为真实输入 +0.3σ 逐维噪声；学生栈逐层前传，第 1 层用教师真实抓取 I/O，后续层输入由已蒸馏学生栈前传产生。28 层平均重建余弦 0.867，中段到后段 L3–L25 累计前缀替换后英文 ppl 多在基线 −16%～+24%、余弦约 0.90；层级微基准提速 0.68×～1.80× 抖动，无稳定端到端加速。全部行 finite、无 NaN。")
table(doc, "表 54　E29 问题层端到端对照",
      ["层", "重建余弦", "EN ppl", "EN 相对基线", "EN 余弦", "ZH ppl", "ZH 相对基线", "ZH 余弦"],
      [
          ["L0", "0.891", "101.71", "+123%", "−0.668", "81.31", "+7%", "−0.500"],
          ["L2", "0.504", "2300.59", "+4946%", "0.164", "696.36", "+820%", "−0.414"],
          ["L27", "0.914", "51.78", "+14%", "0.510", "136.97", "+81%", "0.191"],
      ],
      aligns=["center", "center", "right", "center", "center", "right", "center", "center"],
      widths=[1.2, 1.4, 1.6, 1.5, 1.4, 1.6, 1.5, 1.4], size=9)
body(doc, "单点偏弱层：L9 英文余弦 0.378，L14 中文余弦 0.482，L24 中文余弦 0.758。健康层（ppl ≤+20%、EN/ZH 余弦 >0.8）共 18 个：L3、4、6、7、8、11、12、13、15、16、17、18、19、20、21、22、23、25。局限：74 token 单两条提示词校准、单次测量；学生栈前传口径；未整网重训/QAT；bf16；未测长文本、多语言与代码。")

h2(doc, "5.27.2　实验三十：扩容扩样 + 问题层局部耦合重训")
body(doc, "配置：瓶颈比 r=0.25，h=2304，学生 ≈9.42M 参数；校准集换为 10 段通用中英文本（科普 / 日常 / 叙事 / 历史，共 336 token），原始两条提示词留作 held-out 评测。两阶段：A 问题层独立单蒸（R 增广 0.3σ，30 轮）；B 局部窗口 {0,1}、{1,2,3}、{26,27} 联合优化器联训，主干冻结，损失为窗口 FFN 输出 MSE 加校准文本 logit KL（温度 T=2，KL 权重 1.0），20 轮。")
table(doc, "表 55　E30 阶段 A 单蒸结果",
      ["层", "校准集余弦", "rel_l2", "评测重建余弦", "EN ppl / 余弦", "ZH ppl / 余弦"],
      [
          ["L0", "0.570", "0.789", "0.299", "478.6 / −0.707", "66981.8 / −0.359"],
          ["L2", "0.184", "1.445", "0.111", "1716.0 / 0.400", "454.5 / 0.357"],
          ["L27", "0.914", "0.365", "0.832", "73.1 / 0.573", "183.4 / 0.865"],
      ],
      aligns=["center", "center", "center", "center", "center", "center"],
      widths=[1.2, 1.6, 1.4, 1.8, 2.6, 2.6], size=9)
table(doc, "表 56　E30 阶段 B 耦合重训结果",
      ["窗口", "层", "EN ppl / 余弦", "ZH ppl / 余弦"],
      [
          ["w_L0", "{0,1}", "25822.8 / 0.524", "52020.6 / 0.543"],
          ["w_L2", "{1,2,3}", "50716.0 / 0.894", "33750.2 / 0.920"],
          ["w_L27", "{26,27}", "153.6 / 0.683", "514.9 / 0.519"],
      ],
      aligns=["center", "center", "center", "center"],
      widths=[1.6, 1.8, 3.0, 3.0], size=9)
body(doc, "诊断分四类。第一，L2 为欠拟合：训练集余弦仅 0.297、train MSE 2784，连训练语料都拟合不上，加宽到 r=0.25 仍拟合不动。第二，L0 为小样本过拟合：train 余弦 0.957 但 val 掉到 0.570、held-out 重建 0.299，加宽只在背训练集，held-out 不改善，受语料规模与分布限制更对症。第三，L27 本身可压缩：单蒸校准余弦 0.914、重建 0.832，端到端退化在一个量级内，与 L26 联训后略退但未崩。第四，联训失稳：w_L0 的 MSE 由 0.61 反弹到 13.9，w_L2 隐藏 MSE 下降但 KL 始终约 166；邻层小层随机初始化加 LR 1e-3 加 bf16 下残差流被带偏，教师 FFN 目标按 pristine 输入取、学生前缀已有分布偏移，MSE 口径不匹配。")
body(doc, "局限：336 token 仍属小样本、单次测量；邻层小层随机初始化联训；未整网重训/QAT；bf16；未测长文本、多语言、代码；极端 ppl 单次测量不稳定，趋势以余弦与 rel_l2 为准。")

h2(doc, "5.27.3　实验三十一：欠拟合层的小参数预算扫描")
body(doc, "对 E30 判定的欠拟合 / 偏弱层 L2（对照 L0）压到极小瓶颈档 r=0.025 / 0.05 / 0.10 / 0.17 / 0.25，校准集 336 token，单蒸 30 轮、BS 512、AdamW 1e-3、R 增广 0.3σ，单层替换后端到端评测。")
table(doc, "表 57　E31 L2 预算扫描",
      ["r", "h", "train 余弦", "val 余弦", "rel_l2", "重建余弦", "EN ppl", "ZH ppl"],
      [
          ["0.025", "230", "0.229", "0.193", "1.047", "0.127", "9.95M", "2.91M"],
          ["0.05", "461", "0.299", "0.238", "1.047", "0.157", "19.7M", "1.34M"],
          ["0.10", "922", "0.334", "0.249", "1.102", "0.157", "7.91M", "2.40M"],
          ["0.17", "1567", "0.330", "0.234", "1.211", "0.133", "2930", "919"],
          ["0.25", "2304", "0.314", "0.216", "1.375", "0.119", "1430", "648"],
      ],
      aligns=["center", "center", "center", "center", "center", "center", "right", "right"],
      widths=[1.2, 1.2, 1.4, 1.4, 1.3, 1.4, 1.6, 1.6], size=9)
table(doc, "表 58　E31 L0 预算扫描",
      ["r", "h", "train 余弦", "val 余弦", "rel_l2", "重建余弦", "EN ppl", "ZH ppl"],
      [
          ["0.025", "230", "0.688", "0.498", "0.836", "0.268", "211.5", "104.4k"],
          ["0.05", "461", "0.809", "0.539", "0.805", "0.287", "152.0", "29.3k"],
          ["0.10", "922", "0.895", "0.562", "0.785", "0.291", "166.9", "260.8k"],
          ["0.17", "1567", "0.938", "0.570", "0.785", "0.299", "181.1", "129.3k"],
          ["0.25", "2304", "0.957", "0.574", "0.785", "0.301", "199.3", "53.8k"],
      ],
      aligns=["center", "center", "center", "center", "center", "center", "right", "right"],
      widths=[1.2, 1.2, 1.4, 1.4, 1.3, 1.4, 1.6, 1.6], size=9)
body(doc, "读数有三条。第一，L2 不是再给点宽度就行：r 从 0.05 加到 0.25，训练余弦一直卡在约 0.33，加宽救不动；崩塌台阶在 r=0.10～0.17，r≤0.10 端到端 ppl 百万级，r=0.17 以上才回到千级，仍比基线差 1～2 个量级；rel_l2 ≥1.05 且随加宽变大，输出尺度整体偏了。第二，L0 是小样本过拟合：train 随宽度升到 0.957 但 val 卡在约 0.57，加宽只背训练集。第三，压到 2.5%/5% 无收益：L2 这两档直接散架，L0 缩小到 5% 也没把 held-out 余弦提上去。可压性是分层位的，不能用健康层比例外推问题层。")

h2(doc, "5.27.4　实验三十二：健康层的激进比值蒸馏（反向验证）")
body(doc, "反过来把 E29 中蒸馏稳定的 18 个健康层压到激进预算 r=0.05 / 0.10，校准集 336 token，单蒸 30 轮、BS 512、AdamW 1e-3、R 增广 0.3σ，单层替换后端到端评测，对照 E29 的 r=0.17。健康层：L3、4、6、7、8、11、12、13、15、16、17、18、19、20、21、22、23、25。")
table(doc, "表 59　E32 健康层激进压缩汇总（基线 EN 45.59 / ZH 75.66）",
      ["档位", "达标层数", "EN ppl 均值 / 中位", "ZH ppl 均值 / 中位"],
      [
          ["r=0.05", "10 / 18", "58.0 / 57.5", "80.1 / 77.3"],
          ["r=0.10", "10 / 18", "56.1 / 56.4", "80.2 / 77.4"],
      ],
      aligns=["center", "center", "center", "center"],
      widths=[1.8, 1.8, 2.8, 2.8], size=9)
body(doc, "读数：健康层压到激进档未出现崩溃，EN ppl 多在 39～83、ZH 68～107，无百万级发散；r=0.05 与 0.10 表现接近，再激进一档没有明显更差。严格达标（EN/ZH 余弦 >0.8 且 ppl 相对基线 ≤+30%）各档 10 层，其余为轻度退化，主要表现为英文 ppl 上浮 30%～80% 或个别中文余弦下探（L8 在 r=0.05 中文余弦 0.574，L19 在 r=0.10 中文余弦 0.644），方向未散。与 E31 对照：健康层在 5%～10% 预算下退化平缓，问题层同预算直接发散；可压性分层位，不能互相外推。")
body(doc, "局限：336 token、单次测量；单层替换口径，未做 E29 式累计前缀前传；未整网重训/QAT；bf16；未测长文本、多语言、代码；个别中文余弦下探是否为小样本噪声需复测。")

h2(doc, "5.27.5　实验三十三：自由斜率两直线裁剪与裁后蒸馏（试点）")
body(doc, "反向复用早年被摒弃的裁剪再蒸馏路线，在健康层上用不固定斜率与位置的两条自由直线做几何裁剪。裁剪对象为教师 FFN 原始权重（gate/up/down），先裁教师、再在裁剪结构上蒸馏；保留几何为删行删列缩矩形，物理内缩、被裁行列真删、小层维度同步改，down 输出维 d 属残差流不删。归一化 u（中间维）、v（输入维）：R 线跨上下水平边 u=a·v+b，C 线跨左右垂直边 v=c·u+d0，斜率、截距与半平面侧别在网格内自由搜索（斜率 −0.5/0/0.5，截距 0.3/0.7，两侧别，半宽 0.05），半平面切边，不同于 E8 固定 ±1 斜带保形置零。每轮扫描候选线，近层代理（FFN 输出余弦 / rel_l2 / MSE）评估，余弦低于 0.85 即放弃换线；接受需代理通过且参数占比再降 ≥3%，取降幅最大者；扫无可接受线即到天花板，再蒸馏 d→h=|R|→d 小层。试点 L3/7/11/15/22，校准 261 token 通用中英 10 段，端到端两条提示词抽验；基线 EN 45.59、ZH 75.66。")
table(doc, "表 60　E33 裁剪与裁后蒸馏代理对照",
      ["层", "保留 R", "保留 C", "裁后参数占比", "裁后余弦", "裁后 rel_l2", "蒸后余弦", "蒸后参数"],
      [
          ["L3", "4608", "2048", "0.75", "0.891", "0.436", "0.832", "18.87M"],
          ["L7", "4608", "2048", "0.75", "0.891", "0.441", "0.859", "18.87M"],
          ["L11", "4608", "2048", "0.75", "0.887", "0.453", "0.855", "18.87M"],
          ["L15", "4608", "2048", "0.75", "0.879", "0.475", "0.855", "18.87M"],
          ["L22", "3687", "2048", "0.60", "0.852", "0.516", "0.855", "15.10M"],
      ],
      aligns=["center", "center", "center", "center", "center", "center", "center", "right"],
      widths=[1.1, 1.3, 1.3, 1.5, 1.3, 1.4, 1.3, 1.5], size=9)
table(doc, "表 61　E33 单层替换端到端抽验（基线 EN 45.59 / ZH 75.66）",
      ["层", "裁后 EN ppl / 相对 / 余弦", "裁后 ZH ppl / 相对 / 余弦", "蒸后 EN ppl / 相对 / 余弦", "蒸后 ZH ppl / 相对 / 余弦"],
      [
          ["L3", "39.2 / −14% / 0.999", "79.2 / +5% / 0.992", "55.8 / +23% / 0.997", "84.5 / +12% / 0.996"],
          ["L7", "50.7 / +11% / 1.000", "69.8 / −8% / 1.000", "56.9 / +25% / 0.998", "72.0 / −5% / 0.703"],
          ["L11", "46.7 / +3% / 1.000", "68.6 / −9% / 1.000", "42.3 / −7% / 0.999", "66.6 / −12% / 0.999"],
          ["L15", "45.5 / ≈0 / 1.000", "74.1 / −2% / 1.000", "45.9 / +1% / 0.998", "72.8 / −4% / 1.000"],
          ["L22", "44.7 / −2% / 0.999", "83.9 / +11% / 1.000", "46.9 / +3% / 0.999", "73.6 / −3% / 0.998"],
      ],
      aligns=["center", "center", "center", "center", "center"],
      widths=[1.1, 2.7, 2.7, 2.7, 2.7], size=9)
body(doc, "读数有三条。第一，只能删中间维，输入列切不动：所有被接受方案 C 保持 2048；列方向候选最好余弦 0.797～0.906，深楔块裁剪普遍跌破 0.85，稠密 FFN 输入特征维冗余性差，几何直线砍不到有效子集。第二，裁剪天花板低、一轮即止：第一轮后第二轮无候选能在代理 ≥0.85 下再降参 3%，可删中间单位 25%（四层）～40%（L22）；裁后代理余弦 0.85～0.89，端到端困惑度大体 ±15% 内波动（单次测量含抖动）。第三，裁后蒸馏无稳定追加收益：小层 d→|R|→d 蒸后代理 0.83～0.86，L3 学生欠拟合（0.891→0.832），L11/L15/L22 持平略升；裁下的教师权重已承载主要函数，再压小层不额外找回精度，个别层付出代理代价。")
body(doc, "局限：261 token 校准、两条提示词单次测量；单层单臂，18 层同时替换的误差累积未测；端到端无稳定提速，当前收益仅权重体积与理论 MAC；候选网格覆盖有限，未做连续优化；bf16；未测长文本、多语言、代码。")

h2(doc, "5.27.6　实验三十四：删问题层 + 健康层激进蒸馏组合臂")
body(doc, "在 E29 层位归类基础上做组合静态压缩。删除对象为整层跳过（注意力与 FFN 一并恒等透传，不加可学习耦合参数；残差流维 d=2048 不变，本身无维数不匹配）：问题层 L0、L2、L27 加单点偏弱层 L9、L14、L24，共 6 层。18 个健康层沿用 E32 最激进档 r=0.05（h=461）蒸馏 FFN；未归类的 L1、L5、L10、L26 保留教师原样。对照臂为 baseline、del6（仅删 6 层）、distill18（仅蒸 18 层）、combo（删 6 加蒸 18）。校准 336 token 通用中英 10 段，30 轮、BS 512、AdamW 1e-3、R 增广 0.3σ；端到端两条提示词抽验。")
table(doc, "表 62　E34 四臂资源对照（基线 1720.6M，bf16，每 token 前向）",
      ["臂", "保留参数", "参数缩减", "权重体积", "MAC/token", "算力缩减"],
      [
          ["baseline", "1720.6 M", "—", "≈3.44 GB", "1409 M", "—"],
          ["del6", "1418.6 M", "−17.6%", "≈2.84 GB", "1107 M", "−21.4%"],
          ["distill18", "1075.1 M", "−37.5%", "≈2.15 GB", "764 M", "−45.8%"],
          ["combo", "773.1 M", "−55.1%", "≈1.55 GB", "462 M", "−67.2%"],
      ],
      aligns=["center", "center", "center", "center", "center", "center"],
      widths=[1.6, 1.8, 1.6, 1.8, 1.8, 1.6], size=9)
table(doc, "表 63　E34 四臂端到端抽验（基线 EN 45.59 / ZH 75.66）",
      ["臂", "EN ppl / 相对 / 余弦 / top5", "ZH ppl / 相对 / 余弦 / top5"],
      [
          ["baseline", "45.6 / ≈0 / 1.000 / 1.000", "75.7 / ≈0 / 1.000 / 1.000"],
          ["del6", "1.68×10⁷ / +368955% / −0.669 / 0.017", "2.50×10⁷ / +330749% / −0.573 / 0.000"],
          ["distill18", "17679 / +387% / 0.903 / 0.125", "8784 / +115% / 0.949 / 0.167"],
          ["combo", "2.08×10⁶ / +45674% / −0.791 / 0.250", "4.02×10⁶ / +53189% / −0.685 / 0.025"],
      ],
      aligns=["center", "center", "center"],
      widths=[1.6, 5.4, 5.4], size=9)
body(doc, "读数有三条。第一，整层删除无补偿直接崩：只删 6 层、拿掉 17.6% 参数，logits 余弦即转负、ppl 冲到千万级；残差流上一层同时承担变换、归一化与信息衔接，恒等跳过等于断链路，贴嵌入的 L0 与贴 LM head 的 L27 删掉后首尾衔接被破坏。第二，纯激进蒸馏保住表征方向但压偏生成峰值：18 层堆叠后端到端余弦仍有 0.90/0.95，top5 重叠只剩 0.13/0.17；低秩拟合在向量方向接近教师，却把少数关键 token 的 logit 峰值挤偏，单层可拟合、18 层误差沿残差流累积放大。第三，组合臂负作用叠加而非互补：combo 缩到 44.9% 参数，余弦比纯删层更负，删层造成的链路断裂无法由冻结主干下的蒸馏层补偿。")
body(doc, "局限：336 token、两条提示词单次测量，极端 ppl 不稳定，趋势以余弦与 top5 为准；主干冻结、仅训蒸馏小层，未整网重训/QAT；bf16；未测长文本、多语言、代码；KV cache 未压缩；实测解码时延单次抖动大，未下提速结论。")

h2(doc, "5.27.7　实验三十五：叠加注意力低秩蒸馏的最终组合臂")
body(doc, "在 E34 combo 基础上继续压注意力：保留 16 query 头 / 8 KV 头 / head_dim=128 不变，对保留的 22 层把 Q、K、V、O 四个投影换成低秩学生（in→h=256→out，无偏置、无内部激活），共 88 个低秩模块。删层判定沿用 E29/E34 归类，不重设阈值；对照臂为 baseline、e34combo（删 6 加蒸 FFN）、e35combo（再蒸注意力）。训练口径同 E34：336 token、30 轮、BS 512、AdamW 1e-3、R 增广 0.3σ，主干冻结仅训小层。")
table(doc, "表 64　E35 三臂资源对照（基线 1720.6M，bf16，每 token 前向）",
      ["臂", "保留参数", "参数缩减", "权重体积", "MAC/token", "算力缩减"],
      [
          ["baseline", "1720.6 M", "—", "≈3.44 GB", "1409 M", "—"],
          ["e34combo", "773.1 M", "−55.1%", "≈1.55 GB", "462 M", "−67.2%"],
          ["e35combo", "577.0 M", "−66.5%", "≈1.15 GB", "266 M", "−81.1%"],
      ],
      aligns=["center", "center", "center", "center", "center", "center"],
      widths=[1.8, 1.8, 1.6, 1.8, 1.8, 1.6], size=9)
table(doc, "表 65　E35 注意力投影单层重建余弦区间（22 层）",
      ["投影", "余弦区间", "最弱项", "说明"],
      [
          ["q_proj", "0.879 ～ 0.918", "—", "最稳"],
          ["k_proj", "0.812 ～ 0.922", "—", "—"],
          ["v_proj", "0.691 ～ 0.820", "L12 0.691", "价值向量压缩损失最大"],
          ["o_proj", "0.730 ～ 0.871", "L11 0.730", "—"],
      ],
      aligns=["center", "center", "center", "left"],
      widths=[1.6, 2.2, 1.8, 4.0], size=9)
body(doc, "训练开销：可训练学生参数 FFN 合计 34.0M、注意力合计 80.7M，共 114.7M（占全模型约 6.7%），其余主干全程冻结；FFN 学生训练 4.37 秒，注意力学生 13.53 秒，合计 17.9 秒（RTX 4050，小样本单次）。反向只穿过各小层学生，优化器状态对应 114.7M 参数，显存占用很低；这属于冻结主干加局部小层拟合，不是整网重训或 QAT。端到端上叠加注意力低秩后参数再降 11.4 个百分点、MAC 再降 13.9 个百分点，但未挽回精度：e35combo 英文余弦 −0.610、中文余弦 −0.776，top5 接近 0；v 投影是注意力侧主要短板。")
body(doc, "局限：336 token、两条提示词单次测量，极端 ppl 不稳定，趋势以余弦与 top5 为准；注意力学生与 FFN 学生未联合训练；主干冻结、未整网重训/QAT；bf16；KV cache 未压缩；未测长文本、多语言、代码。")

h2(doc, "5.27.8　实验三十六：0 训练随机基线对照（判断残废模型是否死透）")
body(doc, "为区分“蒸馏留下的信号”与“同尺寸随机小层本身的破坏”，设四条同台臂：teacher 为预训练教师基线；crippled 为 E35 残废结构、学生取包内蒸馏权重；random_students 与 crippled 结构、层位完全相同，仅学生随机初始化、未做任何蒸馏；random_full 为按 Qwen3-1.7B 配置随机初始化的整网，不加载预训练权重、不训练。两条固定 held-out 提示词抽验 ppl、CE、logits 相对基线余弦、top5 重叠与时延，并算各臂 logits 相对 crippled 的余弦。")
table(doc, "表 66　E36 四臂端到端对照（基线 EN 45.59 / ZH 75.66）",
      ["臂", "EN ppl / 余弦 / top5", "ZH ppl / 余弦 / top5"],
      [
          ["teacher", "45.6 / 1.000 / 1.000", "75.7 / 1.000 / 1.000"],
          ["crippled（蒸馏学生）", "157968 / −0.373 / 0.000", "121058 / −0.792 / 0.067"],
          ["random_students（同结构随机）", "1.74×10⁷ / −0.322 / 0.000", "9.47×10⁷ / −0.309 / 0.000"],
          ["random_full（随机整网）", "2.35×10⁵ / −0.002 / 0.000", "1.81×10⁵ / 0.001 / 0.000"],
      ],
      aligns=["center", "center", "center"],
      widths=[2.6, 4.6, 4.6], size=9)
table(doc, "表 67　各臂 logits 相对 crippled 的余弦",
      ["对照臂", "EN 余弦", "ZH 余弦", "解读"],
      [
          ["random_students", "0.199", "0.317", "弱正重叠，蒸馏学生保留了一点共享方向"],
          ["random_full", "0.001", "−0.002", "近似不相关，随机整网与残废臂无方向重叠"],
      ],
      aligns=["center", "center", "center", "left"],
      widths=[2.4, 1.6, 1.6, 4.6], size=9)
body(doc, "读数分三层。第一，生成层面已死：除教师外三条臂 top5 全为 0，残废模型抓不到教师候选 token，实际输出不可用。第二，蒸馏留下薄信号但远不够：同结构随机学生 ppl 比残废高 2～3 个数量级（千万级对十万级），两者有弱正方向重叠（余弦 0.20/0.32），说明低秩蒸馏不是纯噪声、学生里压着一点教师方向；但余弦仍为负、top5 归零，这点信号不足以找回教师。第三，残留主干可恢复余地很小：随机整网 ppl 与残废同量级（十几万级），其 logits 与残废、与教师都近似不相关（余弦≈0）；在当前删层加低秩损伤程度下，剩下的预训练主干在这两条提示词上几乎不提供可被小层拟合救回的信号。")
body(doc, "局限：两条提示词单次测量，极端 ppl 不稳定，趋势以余弦与 top5 为准；crippled 本次用包内导出权重，与 E35 属不同单次抽样，绝对 ppl 不跨轮次硬比；random_full 为随机权重参照、不代表训练后模型；random_students/crippled 为主干冻结口径；bf16；未测长文本、多语言、代码。")

h2(doc, "5.27.9　实验三十七：嵌入/词表侧离线画像（低秩冗余与近重复潜力）")
body(doc, "E19–E22 已证替换式嵌入压缩走死；本项在 1.7B 上从嵌入/词表侧做免语料离线画像，找尚未验证的压缩杠杆。模型词表 151,936、隐藏 2048，输入嵌入与 lm_head 逐元素同权（tied，最大差 0.0），嵌入表 311.16M 参数、bf16 约 622.3MB，占全模型约 18.1%。脚本只从 safetensors 读取嵌入矩阵，不加载整网、不训练。")
table(doc, "表 68　嵌入表 SVD 秩扫描（重建余弦在两条提示词 68 个真实 token 上）",
      ["秩 r", "保留能量", "重建余弦", "因子参数", "占嵌入比", "头 MAC 缩减"],
      [
          ["32", "0.102", "0.250", "4.93M", "1.6%", "98.4%"],
          ["64", "0.135", "0.289", "9.85M", "3.2%", "96.8%"],
          ["128", "0.191", "0.345", "19.71M", "6.3%", "93.7%"],
          ["192", "0.238", "0.398", "29.56M", "9.5%", "90.5%"],
          ["256", "0.280", "0.446", "39.42M", "12.7%", "87.3%"],
          ["384", "0.356", "0.519", "59.13M", "19.0%", "81.0%"],
          ["512", "0.424", "0.576", "78.84M", "25.3%", "74.7%"],
          ["768", "0.549", "0.668", "118.26M", "38.0%", "62.0%"],
          ["1024", "0.660", "0.744", "157.68M", "50.7%", "49.3%"],
      ],
      aligns=["center", "center", "center", "center", "center", "center"],
      widths=[1.4, 1.7, 1.7, 1.8, 1.7, 1.8], size=9)
table(doc, "表 69　全词表近邻余弦分布（每 token 取非自身最近邻）",
      ["近邻余弦阈值", "token 数", "占词表比例", "解读"],
      [
          [">0.90", "2,826", "1.9%", "高余弦近邻占比很低"],
          [">0.95", "2,425", "1.6%", "严格阈值下近重复稀少"],
          [">0.97", "2,314", "1.5%", "合并候选有限"],
          [">0.99", "2,254", "1.5%", "近乎重复的 token 约 1.5%"],
      ],
      aligns=["center", "center", "center", "left"],
      widths=[2.0, 1.8, 1.8, 4.6], size=9)
body(doc, "读数：第一，嵌入表低秩冗余有限——r=256 只保留 28.0% 能量、重建余弦 0.446；要到余弦 0.744 需 r=1024，因子参数仍占嵌入表 50.7%，低秩裁剪在嵌入侧省不下多少参数且精度代价高，与 E19 结论一致。第二，词表近重复很少——>0.99 阈值下仅约 1.5% token 有近邻，靠合并近重复词表减负的空间有限，不是有效杠杆。第三，嵌入是查表而非 GEMM，低秩只减输出头算力与权重体积，查表本身不耗 MAC，端到端提速没有来源。")
body(doc, "待验：SVD 热启动的低秩因子在导入语料后微调，能否把重建余弦拉回（CPU 脚手架 E37b 已留接口）；嵌入两端同压、词表聚类/桶编码细化、整网重训/QAT 的恢复幅度，以及跨文本、多语言、长文本泛化均未验。局限：重建余弦仅 68 个真实 token 单次测量；近邻高余弦不等于可安全合并；本项不训练、不整网前向。")

# ---------------- 5.28 实验局限汇总 ----------------
h2(doc, "5.15　实验局限汇总")
body(doc, "二十七项实验的局限分布不均，其中三项对结论幅度有实质影响。集中列出，便于引用时逐条核对。")
table(doc, "表 48　实验局限与影响",
      ["实验", "主要局限", "对结论的影响"],
      [
          ["激活统计", "单样本、单语言、单精度；按批与序列聚合", "负值占比与动态范围为量级判断，非精确常数"],
          ["量化分辨率", "最坏情形估算；未做逐通道标定", "实际级数应高于表中值，但幅度未知"],
          ["推理速度", "缓存复用不严格；单次测量", "应写作量级估计，不可作两位有效数字引用"],
          ["稀疏矩阵乘", "随机索引；numpy 实现；单次测量", "稀疏数字为实现下界，理论上限未测"],
          ["位打包", "随机权重未经训练；未跳零", "只证明机制，不证明精度"],
          ["重复前向", "两条短样本；仅 eval 模式", "稳定性结论未外推到训练态与长上下文"],
          ["对角消融", "短样本；B 为压力测试；无恢复实验", "权重对角冗余度可定性，恢复能力未测"],
          ["X 带状剪枝", "短样本；未隔离损伤贡献；未重训", "崩塌结论成立，比例临界点见实验九"],
          ["比例扫描", "短样本；未重训；模块归因与剪枝方式对照缺失", "台阶位置可定性，模块级归因与恢复幅度未测"],
          ["单层拟合", "单层、短样本；随机数据；未调参；未真实校准；未重训", "过拟合与不迁移结论成立，真实校准下的拟合能力未测"],
          ["低秩删参", "单层、短样本；随机数据；未调参；未真实校准；未计层间补偿", "低秩占比与不迁移结论成立，可恢复秩未测"],
          ["真实校准拟合", "单层、61 词元；增广样本极少；同批评测文本；未重训", "真实增广可近基线替换成立，跨文本泛化与整网恢复未测"],
          ["速度对比 demo", "单次测量、batch 1、两条提示词；小层同批重训；未复测稳健统计", "单层端到端无可分辨收益成立，多层/整网压缩加速未测"],
          ["多层替换", "逐层独立拟合无补偿；合成边际校准；短样本；未重训", "多层可测加速与位置次序结论成立，保精度折中未测"],
          ["隔层对照", "逐层独立拟合无补偿；合成边际校准；短样本；新训层集中 8–13；未重训", "8 层隔层略优、14 层隔层更差的方向成立，重训后排布表现未测"],
          ["局部重训", "主干冻结、周边层未训；74 token；短样本；未做 QAT", "只训小层可回收约四成 ppl，但距基线明显；周边层联合微调收益未测"],
          ["隔层臂重训", "主干冻结、周边层未训；74 token；短样本；偶臂未解冻早期层；未做 QAT", "轻损隔层臂可回收 ppl、崩溃偶臂救不回；周边层联合微调与崩溃恢复未测"],
          ["嵌入压缩", "68 唯一 token；只压输入侧；短样本；未见 token 泛化未验；未做 QAT 与打包", "SVD 裁剪精度代价高、新鲜小层不迁移；嵌入两端同压与整网恢复未测"],
          ["嵌入代理蒸馏", "单桶配置；合成目标取自教师表；68 token 抽查；只压输入侧；短样本；未做 QAT 与打包", "哈希 MLP/DNN 与 IF-SNN 代理仍拟合不动嵌入；桶编码细化、两端同压与整网恢复未测"],
          ["可逆耦合代理", "可逆仅限耦合段、入口哈希/投影不可逆；单桶配置；68 token 抽查；只压输入侧；短样本；未做 QAT", "可逆性未保住嵌入几何；全程可逆编码、输出侧 f⁻¹ 对齐与两端同压未测"],
          ["纯可逆线性层", "latent 臂残留线性桥接；固定种子臂码表不可学；h=128、20 轮；68 token 抽查；只压输入侧；短样本", "纯正交可逆层学不动嵌入，身份只能由可学习码表承载；码表维度扫描与全程可逆编码未测"],
          ["单层/多层对照", "74 token、单一层位、同批评测；未整网重训；短样本；未做 QAT", "加深小层未带来明确精度优势；宽度/深度联合扫描与跨文本泛化未测"],
          ["可变形偏移层", "74 token、单一层位、仅通道轴适配；未整网重训；短样本；采样算子开销", "偏移层拟合与 plain MLP 同档且层级更慢；序列轴偏移与网格/幅度扫描未测"],
          ["收缩比扫描", "74 token、单一层位、单层结构；未整网重训；短样本；噪声主导端到端 ppl", "拟合 10%～17% 后饱和，更宽未转化为泛化；跨文本泛化与整网重训/QAT 折中未测"],
          ["跨层拐点加密", "74 token、仅 13/20 两层位、单层结构；未整网重训；短样本", "趋势跨层复核一致、拐点 10%～17%；更多层位与跨文本泛化未测"],
          ["隔层蒸馏收缩比", "74 token、仅 alt8 一组隔层排布、单层结构；逐层独立拟合；未整网重训；短样本", "8 层同时替换英文退化放大、未靠收缩比回收；排布/层数与整网重训折中未测"],
      ],
      aligns=["left", "left", "left"],
      widths=[3.4, 6.3, 6.3])

# ============================= 6 事实清单 =============================
h1(doc, "6　由实验确认的事实")

h2(doc, "6.1　事实清单与强度")
body(doc, "本节把实验结果转成可引用的事实，并标注强度。强度分三档：强指由实测直接支持；中指由实测推导或测量方法存在偏差；弱指推断，不进结论。")
table(doc, "表 49　已证实事实与强度",
      ["编号", "事实", "证明方式", "强度"],
      [
          ["P1", "前馈激活有 33.6%（均值）落在负区，第 1 层达 90.8%", "实验一实测", "强（样本单薄）"],
          ["P2", "层内动态范围达 21 至 55 倍，远超卷积网络常见的 3 至 10 倍", "实验一实测", "强"],
          ["P3", "T=16 且按最大绝对值定阈值时，典型激活不足 1 个量化级", "实验二推导", "中（最坏情形）"],
          ["P4", "单词元 CPU 推理约 0.16 秒，T=16 时折算约 2.6 秒", "实验三实测", "中（计时粗糙）"],
          ["P5", "朴素稀疏实现在 T=8 下全面慢于稠密，95% 稀疏仍慢 1.64 倍", "实验四实测", "强"],
          ["P6", "稀疏收益在活跃行 204 至 307 之间出现缓存台阶", "实验四实测", "强"],
          ["P7", "位打包实现权重压缩 32 倍，但耗时与稀疏度无关", "实验五实测", "强"],
          ["P8", "int8 动态量化在单词元场景不优于 fp32", "实验五实测", "中（未测静态量化）"],
          ["P9", "eval 模式下重复前向输出确定（英文位级一致，中文误差不超过 1×10⁻⁷），重复前向不提升精度；跨上下文 logits 余弦 0.6402", "实验六实测", "中（两条短样本、仅 eval）"],
          ["P10", "权重对角置零仅占 0.034% 参数，困惑度英文 +6.9%、中文 +1.0%，top5 全保留；注意力对角掩码使困惑度暴涨 324 至 842 倍、top5 重叠为 0", "实验七实测", "中（短样本；B 为压力测试）"],
          ["P11", "X 带状移除 25.16% 权重（剩 74.84%）后未重训崩塌：困惑度暴涨 3.7×10⁵ 至 5.6×10⁶ 倍，top5 重叠为 0，余弦 0.39 至 0.47；对角冗余只在极薄带宽内成立", "实验八实测", "中（短样本；临界点见 P12）"],
          ["P12", "崩塌由移除比例与带宽驱动，反对角线本身近乎免费：≤0.07% 完好，0.4%～0.8% 轻损，1.2%～2% 中损，约 5% top5 清零，≥10% 输出破坏；仅主带与 X 带在同比例下同量级崩塌", "实验九实测", "中（短样本；未重训；比例分辨率有限）"],
          ["P13", "随机线性无关数据上小层训练集余弦随中间维升至 0.89，但验证集仅 0.09、MSE 差于均值预测；真实样本余弦≈0，随机拟合不迁移；单层替换后 ppl 英文 +16.6%、中文 +2.0%，扰动被 28 层残差流稀释，未训练对照退化更轻", "实验十实测", "中（单层次、短样本；未调参；未真实校准）"],
          ["P14", "FFN 权重低秩占比低，秩 128 仅保留 28%～33% 方差；随机跟随拟合过训练集（余弦 0.64）但验证集仅 0.13、真实样本≈0；微调低秩小层替换后 ppl 英文 +98.0%、中文 +77.0%，未微调 SVD 对照退化更轻（+45.0%/+7.4%），随机蒸馏不迁移", "实验十一实测", "中（单层、短样本；未调参；未真实校准）"],
          ["P15", "真实层输入近零均值单位方差（负值 50.2%）但维间方差差异大；仅对齐逐维边际即可把真实留出余弦从 0.02/0.05 提到 0.52/0.33，真实样本增广进一步到 0.62/0.59；增广路线替换后英文 +0.8%/+3.6%、中文持平，优于随机对照（英文 +14.6%/+14.8%）；仅边际匹配的校准路线英文退化 +25%，合成集拟合好不代表可迁移", "实验十二实测", "中（单层、61 词元；增广样本极少；跨文本泛化未测）"],
          ["P16", "单层 FFN 替换后层级单次调用快约 10~11 倍、MAC 降到 1/6~1/48，但端到端解码无可分辨收益（英文 +1.8%~3.0%、中文 −3.1%~−3.5%，落在 10%~13% 调度抖动内）；被替换层成本仅占解码约 1.8%，整网加速需多层/整网压缩配合；英文单步 logits 余弦 0.70~0.72、top5 重叠 0.125，输出已有偏移", "实验十三实测", "中（单次测量、batch1、两条提示词；未复测稳健统计）"],
          ["P17", "多层替换后端到端速度随替换层数显现：后 14 层快 14.0%~16.6%（FFN MAC 降至 0.583），后 8 层 4.1%~8.9%；但质量单调恶化，后 4 层困惑度已 +267%~274%，后 14 层英文 +2013%；同 8 层对照中前 8 层直接崩溃（困惑度数百万级），从后往前替换误差更局部；逐层合成拟合余弦仅 0.35~0.86，无层间补偿与整网重训时速度收益不能在保精度下兑现", "实验十四实测", "中（单次测量、两条提示词；合成校准；未重训）"],
          ["P18", "隔层与连续对照：同等 8 层隔层打散误差更小（英文 ppl 368 对 671、中文 219 对 336，余弦/top5 更好），MAC 与加速基本一致；同等 14 层隔层反而更差（隔偶崩溃千万级、隔奇 1.5 万/2.7 千，差于连续 1.8 千/813），因隔层必然覆盖早期弱拟合层、扰动贯穿全链；奇臂优于偶臂部分因拟合最好的第 27 层在奇集；排布应优先保护早期层，隔层不天然更好", "实验十五实测", "中（单次测量、两条提示词；合成校准；未重训；新训层集中 8–13）"],
          ["P19", "冻结主干、只训替换小层的低成本重训（R 增广蒸馏，6.29M 参数、3.82 秒）可回收一截质量：后 4 层臂英文 ppl 314 降到 162（降 48.5%）、中文 395 降到 233（降 40.9%），余弦 0.420/0.316 升到 0.534/0.573、top5 0.033/0.017 升到 0.100/0.083；但仍距基线明显（英文 +92.5%、中文 +116.7%），层 26 改善最大、层 27 持平；冻结主干无层间补偿，单靠小层再拟合不足以消除整网偏移，周边层联合微调与 QAT 恢复幅度未验", "实验十七实测", "中（74 token、两条提示词单次测量；主干冻结；未整网重训）"],
          ["P20", "隔层臂重训可恢复性分层：退化较轻的隔 8 层臂重训后英文 ppl 367.8 降到 115.4（+37.3%）、中文 218.9 降到 100.1（−6.9%）；隔 14 层奇臂从近崩溃拉回英文 14,893.7 降到 148.6（+76.9%）、中文 2,680.7 降到 106.7（−0.8%）；已崩溃的隔 14 层偶臂重训后 top5 仍为 0、余弦走低，救不回。冻结主干只训小层无法补偿早期弱拟合层被残差链放大的扰动；困惑度与 logits 余弦并不同向", "实验十八实测", "中（74 token、两条提示词单次测量；主干冻结；未整网重训）"],
          ["P21", "共享嵌入低秩冗余比 FFN 更低：秩 256 仅留 44.4% 能量，压到四分之一参数 ppl 仍 +383.9%～791.7%；SVD 裁剪覆盖全词表行、验证余弦 0.33～0.50，优于新鲜瓶颈小层（54 训练行记忆、验证余弦约为 0、端到端崩溃，与随机对照同档）。嵌入是逐 token 专属表示，无可共享映射供小层蒸馏；压缩只省权重体积、不减解码算力（查表非 GEMM）", "实验十九实测", "中（68 唯一 token、两条提示词单次测量；只压输入侧；未整网重训）"],
          ["P22", "换成哈希桶 MLP/DNN 与 IF-SNN 小网络、在全词表合成目标上蒸馏，仍拟合不动嵌入：随机留出余弦 0.26～0.30、真实 token 仅 0.05～0.06，端到端崩溃；SVD 分解仍最优。瓶颈不在网络外形，而在嵌入向量逐 token 专属、缺可共享映射，且表低秩冗余有限；SNN 率编码不优于 MLP，嵌入压缩只省体积不减查表算力", "实验二十实测", "中（单桶配置、合成目标取自教师表、68 token 抽查；两条提示词单次测量；只压输入侧）"],
          ["P23", "同维可逆耦合层（双射数值误差 1.13×10⁻⁷）代理嵌入仍不成立：拟合随机余弦 0.174、真实 0.026，头级旁路对真实 token top5 为 0（SVD 0.594），端到端 ppl 数十万级。崩溃在嵌入/头级已成立，与输出层变换和主干漂移无关；可逆段救不回哈希/投影入口已丢失的逐 token 信息。全程可逆编码、输出侧 f⁻¹ 对齐与两端同压未验", "实验二十一实测", "中（可逆仅限耦合段、入口不可逆；单桶配置、68 token 抽查；两条提示词单次测量；只压输入侧）"],
          ["P24", "去掉哈希与投影后，纯正交可逆线性层（Cayley 正交）仍学不动嵌入：固定种子臂 train MSE 卡在教师方差、拟合余弦 0.038/0.032，与随机对照同档；可学习低维码表臂拟合 0.320/0.065、旁路真实 top5 为 0，端到端数百万至数千万 ppl。逐 token 身份只能由可学习码表承载，可逆性本身无压缩收益、也未修复拟合；种子臂因每步 Cayley 求解反而更慢（0.60～0.75×）。可学习码表维度扫描、全程可逆编码与两端同压未验", "实验二十二实测", "中（latent 臂残留线性桥接；h=128、20 轮；68 token 抽查；两条提示词单次测量；只压输入侧）"],
          ["P25", "同参数量（≈1.57M）下，单层/两层/三层 FFN 小层蒸馏替换第 13 层：真实留出余弦 0.509/0.529/0.515，相差约 0.02；端到端 EN ppl +3.3%/+1.1%/+0.2%，三层退化最轻但无明确优势；层级提速单层/两层约 10.1×、三层 8.31×，MAC 相同、慢在多层调度开销。小校准集口径下加深不是有效杠杆，速度主要由 MAC 与算子数决定", "实验二十三实测", "中（74 token、单一层位、同批评测；未整网重训；两条提示词单次测量）"],
          ["P26", "复刻 chat.py OffsetLayer 可变形偏移结构作 FFN 替换小层（通道轴重采样 + d→768→d MLP，≈1.57M）：真实留出余弦 0.505，与 plain MLP 同档（单层 0.509/两层 0.529/三层 0.515）；端到端 EN +3.1%、ZH −6.3%，退化接近单层；层级提速仅 4.43×（plain 单层约 10×），MAC 相同、慢在 grid_sample 采样算子开销。偏移结构未改善拟合或保精度，反而更慢；序列轴偏移、网格/幅度扫描与整网重训/QAT 未验", "实验二十四实测", "中（74 token、单一层位、仅通道轴适配；未整网重训；两条提示词单次测量）"],
          ["P27", "收缩比扫描（单层 plain MLP 替换第 13 层，R 配方）：r=5%/10%/17%/25%/33%（471k/944k/1.61M/2.36M/3.12M，教师 FFN 9.44M）真实留出余弦 0.459/0.496/0.513/0.512/0.519；拟合在 10%～17% 即近饱和，放到 33% 只再提约 0.006；层级提速 24.8×/13.6×/12.1×/7.8×/5.5×，随 MAC 近似线性下降；端到端 ppl 对收缩比不敏感、以噪声为主。收益拐点约在 10%～17%，更宽小层主要记住训练 token、未转化为留出泛化；跨文本泛化与整网重训/QAT 折中未验", "实验二十五实测", "中（74 token、单一层位、单层结构；未整网重训；两条提示词单次测量）"],
          ["P28", "跨层普适性 + 拐点加密（第 13、20 层，8 档收缩比）：两层位拟合余弦均随收缩比上升、10% 后边际递减，第 13 层平台 ≈0.51、第 20 层 0.61→0.67；加密 7%/13%/15% 无跳变，拐点复核为 10%～17%。端到端 ppl 噪声主导、不单调；第 20 层英文退化更重（+10.4%～+19.7%），其未训练对照崩溃（EN 139.61/ZH 127.23），训练臂增益明确；层级提速随 MAC 下降（13 层 29.5×→4.6×，20 层 25.1×→5.3×）。层级拟合高不等于端到端保精度；更多层位、跨文本泛化与整网重训/QAT 折中未验", "实验二十六实测", "中（74 token、仅两层位、单层结构；未整网重训；两条提示词单次测量）"],
          ["P29", "隔层蒸馏收缩比扫描（alt8 = 12,14,16,18,20,22,24,26，8 档）：8 层平均留出余弦 r5 0.584→r33 0.643、10% 后边际递减；隔层同时替换 8 层后英文 ppl +10.9%～+44.7%，仅最宽档部分回收；中文 ppl 数值偏低但余弦/top5 偏差大、属小样本噪声；未训练对照两端崩溃（EN 1520.83/ZH 983.08），训练臂增益明确；理论 FFN MAC 降到基线 0.729～0.809，实测解码提速抖动 0.71×～1.14×、无稳定加速。逐层独立拟合误差在多层间累积，需层间补偿或整网重训；排布/层数与整网重训/QAT 折中未验", "实验二十七实测", "中（74 token、仅一组隔层排布、单层结构；未整网重训；两条提示词单次测量）"],
          ["P30", "1.7B 逐层 FFN 顺序蒸馏（r=0.17，h=1567，学生 6.42M/教师 37.75M，74 token）：28 层平均重建余弦 0.867，L3–L25 英文 ppl 多在基线 −16%～+24%；异常层 L0（端到端英文余弦 −0.668）、L2（重建余弦 0.504、英文 ppl 2300.59）、L27（中文余弦 0.191、ppl +81%）；单点偏弱 L9/L14/L24；18 层健康。层级提速 0.68×～1.80× 抖动、无稳定端到端加速；学生栈前传口径，未整网重训/QAT", "实验二十九实测", "中（74 token、两条提示词单次测量；bf16；未测长文本/多语言/代码）"],
          ["P31", "问题层扩容扩样 + ±1 窗口局部耦合（r=0.25，h=2304，336 token 10 段；MSE + logit KL，T=2）：L2 欠拟合（train 余弦 0.297，加宽仍拟合不上）；L0 小样本过拟合（train 0.957 / val 0.570）；L27 可压缩（校准余弦 0.914）。耦合联训失稳：w_L0/w_L2 端到端 ppl 两万～五万级，隐藏余弦不低但残差流被带偏；邻层随机初始化 + LR 1e-3 + bf16，教师目标按 pristine 输入取、学生前缀分布偏移，MSE 口径不匹配。降 LR、邻层单蒸初始化、输出范数校准与整网重训/QAT 未验", "实验三十实测", "中（336 token、单次测量；窗口联训；bf16；未测长文本/多语言/代码）"],
          ["P32", "欠拟合层预算扫描（L2/L0，r=0.025/0.05/0.10/0.17/0.25）：L2 训练余弦在 0.05→0.25 一直卡在约 0.33，加宽救不动，崩塌台阶在 r=0.10～0.17，r≤0.10 ppl 百万级；rel_l2 ≥1.05 且随加宽变大，输出尺度偏。L0 train 随宽度升到 0.957 但 val 卡在约 0.57，属小样本过拟合；压到 2.5%/5% 无收益。可压性分层位，不能用健康层比例外推问题层", "实验三十一实测", "中（336 token、单次测量；单层替换；bf16；未测长文本/多语言/代码）"],
          ["P33", "健康层激进压缩反向验证（18 层，r=0.05/0.10，336 token）：未出现崩溃，EN 平均 ppl 56～58、ZH 约 80（基线 45.59/75.66），r=0.05 与 0.10 接近；严格达标 10/18，其余轻度退化（英文 ppl 上浮或个别中文余弦下探，方向未散）。健康层在 5%～10% 预算下退化平缓，与 E31 问题层同预算直接发散形成对照；累计前缀前传、整网重训/QAT 与跨文本泛化未验", "实验三十二实测", "中（336 token、单次测量；单层替换；bf16；未测长文本/多语言/代码）"],
          ["P34", "自由两直线几何裁剪试点（5 健康层，半平面切边、物理内缩，261 token）：只删中间维、输入列 C 全部保留；一轮即到天花板，可删中间单位 25%～40%，裁后代理余弦 0.85～0.89，端到端 ppl 大体 ±15% 内波动。裁后蒸馏无稳定追加收益（蒸后代理 0.83～0.86，L3 欠拟合 0.891→0.832，其余持平略升）；稠密 FFN 输入特征维冗余性差，几何直线砍不到有效子集。单层单臂、多层累积未测，整网重训/QAT 与跨文本泛化未验", "实验三十三实测", "中（261 token、单次测量；单层替换；bf16；未测长文本/多语言/代码）"],
          ["P35", "删问题/偏弱层 + 健康层激进蒸馏组合臂（删 L0/2/9/14/24/27 共 6 层整层恒等跳过，18 健康层 r=0.05 蒸 FFN，L1/5/10/26 保留教师，336 token）：del6 仅删层即崩（EN 余弦 −0.669、ZH −0.573，ppl 千万级）；distill18 参数 −37.5%、MAC −45.8%，端到端余弦 0.903/0.949 但 top5 仅 0.125/0.167；combo 参数 −55.1%、MAC −67.2%，余弦 −0.791/−0.685，负作用叠加无补偿。整层删除无补偿在 1.7B 不可行；低秩逐层累积误差，冻结主干下邻层无法补偿；邻层联合微调与整网重训/QAT 恢复幅度未验", "实验三十四实测", "中（336 token、两条提示词单次测量；主干冻结；bf16；未测长文本/多语言/代码）"],
          ["P36", "叠加注意力低秩蒸馏最终组合臂（保留 22 层 Q/K/V/O 换 h=256 低秩学生，88 模块，336 token）：e35combo 参数 577.0M（−66.5%）、权重 ≈1.15GB、MAC/token 266M（−81.1%）；可训练学生 114.7M（占 6.7%，FFN 34.0M + 注意力 80.7M），训练合计 17.9 秒（FFN 4.37s + 注意力 13.53s）。注意力重建余弦 q 0.879～0.918、k 0.812～0.922、v 0.691～0.820、o 0.730～0.871，v 投影最弱；端到端仍崩（EN 余弦 −0.610、ZH −0.776，top5 近 0）。静态删层加冻结小层蒸馏救不回精度；注意力/FFN 学生未联训，邻层联合微调、整网重训/QAT 与大数据集小算力复活幅度未验", "实验三十五实测", "中（336 token、两条提示词单次测量；主干冻结；bf16；KV cache 未压；未测长文本/多语言/代码）"],
          ["P37", "0 训练随机基线对照（teacher / crippled 蒸馏学生 / random_students 同结构随机 / random_full 随机整网，两条 held-out 提示词）：除教师外 top5 全 0，生成层面已死；残废臂 ppl 十万级，比同结构随机学生（千万级）低 2～3 个数量级，与随机学生弱正重叠（余弦 0.20/0.32），说明蒸馏留下薄信号但远不足找回教师；随机整网 ppl 与残废同量级、logits 与两者近似不相关（余弦≈0），残留主干在当前损伤下可恢复余地很小。蒸馏信号厚度、邻层联合微调/整网 QAT 复活幅度、随机结构跨文本泛化未验", "实验三十六实测", "中（两条提示词单次测量；主干冻结口径仅适用 crippled/random_students；random_full 为随机权重参照；bf16；未测长文本/多语言/代码）"],
          ["P38", "1.7B 嵌入/词表离线画像（免语料，只读嵌入表）：嵌入表 311.16M 参数、bf16 622.3MB、占全模型 18.1%，embed_tokens 与 lm_head tied 同权。SVD 低秩冗余有限：r256 仅留 28.0% 能量、重建余弦 0.446，r1024 才到余弦 0.744 且因子仍占嵌入 50.7%；词表近重复稀少，>0.99 仅约 1.5% token 有近邻，合并减负空间小。嵌入为查表非 GEMM，低秩只减输出头算力与体积、不减查表 MAC。SVD 热启动因子语料微调能否拉回、两端同压、词表聚类细化、整网重训/QAT 与跨文本泛化未验", "实验三十七实测", "中（68 真实 token 单次测量；不训练、不整网前向；fp32 统计；近邻高余弦不等于可安全合并）"],
      ],
      aligns=["center", "left", "left", "left"],
      widths=[1.4, 8.6, 3.2, 2.8])

h2(doc, "6.2　两条可操作结论")
body(doc, "把 P5 与 P7 合起来看，CPU 上的效率上限由两件事共同决定：权重访存量，以及能否跳过零。脉冲稀疏单独不构成优势，因为它既不减少乘法开销，也不减少权重流量。这一结论与要求书“第三代模型更高”的隐含预期不同，需要在方案文本里明确写出，否则后续开发会沿错误目标推进。")
body(doc, "第二条结论关于架构：既然 softmax 不可转换、SiLU 非 ReLU 类，那么全脉冲方案在语言模型上没有转换路径，只有混合与重训两条路。混合方案的工程量可控，且能保留大部分预训练权重，是当前唯一可在一至两周内产出数据的路径。")

# ============================= 7 经验教训 =============================
h1(doc, "7　经验教训")
body(doc, "本章记录的是方法层面的得失，而非技术结论。这些条目在下一轮项目复用时价值高于数据本身。")

h2(doc, "7.1　先量化，再定性")
body(doc, "最初“转换会掉”只有直觉，真正让判断立住的是“T=16 时典型激活只有 0.76 个量化“这一个数字。能用一行数字表达的结论不要用一段话表达：数字可以被复核，直觉不能。")

h2(doc, "7.2　把能否计算与能否加速分开审")
body(doc, "发放率编码的恒等关系保“能”，而等效工作量判据才决“能”。这两件事在本项目中结论相反——能算，但难快。若混在一起讨论，很容易得“既然理论上等价，实现上自然更”的错误推论。")

h2(doc, "7.3　基线选错，结论必错")
body(doc, "曾默“比 fp32 快即算”，实测发现 int8 动态量化反而更慢，说明基线必须选同尺寸、同场景下的最优工程实现。否则即便赢了 fp32，也只是赢了对手没优化的版本。")

h2(doc, "7.4　框架抽象层会掩盖物理成本")
body(doc, "逐位计数算子在语义上完全正确，在物理上把九万八千个字全部算了一遍。凡“语义等”的替代实现，都必须重新测量，不能沿用理论复杂度。这条经验同样适用于所有声“稀疏可以加”的框架级结论。")

h2(doc, "7.5　范围收缩必须写成放弃清单")
body(doc, "缩小目标如果只写在脑子里，后续每一步都会滑回宏大叙事。本轮把放弃项显式列为五条，是为了让收缩可审计：任何人读到第 8 章都能看出哪些承诺已经撤回。")

h2(doc, "7.6　术语必须与物理量对齐")
body(doc, "要求书“这个时”实指时间步，却与膜时间常数同名。歧义在方案阶段只是措辞问题，到实现阶段会变成错误的设计选择。凡涉及时间量，一律写明是时间步还是时间常数。")

h2(doc, "7.7　测量方法本身要被审视")
body(doc, "推理计时的缓存复用不严格守恒，稀疏基准用随机索引忽略了通道聚集性。这两处都属“结论方向对、数字偏差可能”的情形，因此本报告在每项实验后都单列局限，并在引用处附加限定语。")

# ============================= 8 范围收缩 =============================
h1(doc, "8　范围收缩决策")

h2(doc, "8.1　放弃清单")
body(doc, "以下五项是本轮明确撤回的承诺，撤回依据分别对应前文的实测事实。")
numbered(doc, "不以 0.6B 规模作为主战场。依据：P4 与表 8，单次推理已达百毫秒量级，任何时间步扩展都不可接受。")
numbered(doc, "不做全脉冲架构。依据：3.5 节，softmax 无转换路径。")
numbered(doc, "不追求与原始模型困惑度对齐。依据：P3，量化分辨率不足以保证等价。")
numbered(doc, "不使“能效优”作为叙事。依据：3.6 节，通用处理器上不成立。")
numbered(doc, "不复现动作电位波形。依据：3.3 节，波形不参与运算。")

h2(doc, "8.2　保留规格")
body(doc, "收缩之后的目标是一个可运行、可扩展、在 CPU 上真实更快的基本框架。规格如下。")
table(doc, "表 50　基本框架规格",
      ["维度", "规格", "依据"],
      [
          ["模型规模", "隐藏维 256 至 512，4 至 8 层，词表 4 千至 8 千，参数量 500 万至 2000 万", "权重可驻留二级缓存，脱离访存主导区"],
          ["编码方式", "不用发放率编码，改单脉冲或时间编码，每神经元平均事件不超过 1", "绕开等效工作量判据的陷阱"],
          ["权重精度", "fp32 保精度版与二值或三值版双轨并行", "速度靠后者，正确性靠前者"],
          ["内核", "numpy 后端求正确，numba 或向量化 C 后端求速度，接口统一", "先对再快，可对比"],
          ["神经元", "积分放电与带泄漏两种，硬重置，支持在线阈值标定", "保留接回大模型的能力"],
          ["加速手段", "稀疏门控，低发放率时整层跳过", "通用处理器上唯一零成本的加速"],
          ["验收指标", "单核每秒 500 词元以上；相对同参数 fp32 网络不低于 2 倍", "可量化、可复现"],
      ],
      aligns=["left", "left", "left"],
      widths=[2.6, 8.0, 5.4])

h2(doc, "8.3　远期分支")
body(doc, "框架的分层接口“层替”设计，即把原始线性层替换为脉冲线性层，同时保持状态字典兼容。这样 0.6B 模型的转换不必重写代码即可重新接入。当前做小框架不等于放弃大目标，而是把大目标降级为接口兼容的远期分支，等效率与精度两条曲线都有数据后再决定是否回接。")

# ============================= 9 实施计划 =============================
h1(doc, "9　实施计划")
body(doc, "计划按四阶段推进，每阶段都有可验收的数字。其中第一阶段是当前唯一应立刻执行的动作，因为它的结果决定后续走二值路线还是稀疏路线。")
table(doc, "表 51　分阶段实施计划",
      ["阶段", "内容", "验收指标", "依赖"],
      [
          ["P0", "跳零字位打包内核，以及索引取行变体的基准", "单步耗时能否从 0.159 毫秒降至 0.03 毫秒级", "无"],
          ["P1", "numpy 运行时骨架：神经元、时间步扫描、事件驱动线性层、状态复位、权重加载", "合成任务上与手工实现逐位对齐", "P0"],
          ["P2", "训练 800 万参数小语言模型并转换；并行训练二值版本", "三个版本的困惑度对比", "P1 与显卡"],
          ["P3", "性能三图：时间步与吞吐、稀疏度与吞吐、参数量与内存，与 fp32 及 int8 同台", "相对同参数 fp32 不低于 2 倍", "P2"],
      ],
      aligns=["center", "left", "left", "center"],
      widths=[1.5, 7.9, 4.4, 2.2])
body(doc, "分工上，显卡用于训练与量化感知训练，CPU 只承担推理。这样同时避开 6 GB 显存与 CPU 训练慢两个约束，也符合脉冲网络在现实中的使用方式。")

# ============================= 10 未验证 =============================
h1(doc, "10　未验证事项")
body(doc, "以下十三项在本轮均未实测，列出以防被当作结论使用。")
numbered(doc, "混合方案的实际困惑度退化幅度，5% 至 15% 为推断值。")
numbered(doc, "逐通道标定配合分位裁剪能把量化级数改善到什么程度。")
numbered(doc, "spikingjelly 2.0.0 与 PyTorch 2.14.1+cu130 在训练路径上的实际接口兼容性（导入与 activation_based 已正常）。")
numbered(doc, "手写向量化逐位计数内核的真实吞吐，当前只有 2.5 倍量级的推算。")
numbered(doc, "真实脉冲的通道聚集性对缓存行为的影响。")
numbered(doc, "中文、代码与长文本分布下的激活统计。")
numbered(doc, "显卡路径的可行性，当前 PyTorch 为 CPU 版本。")
numbered(doc, "bf16 精度下激活的溢出与截断行为。")
numbered(doc, "transformers 5.23.0 对 Qwen3 推理接口的兼容细节。")
numbered(doc, "对角置零或掩码后经重训练能恢复多少精度，实验七未做恢复实验。")
numbered(doc, "训练态、长上下文与多轮场景下的前向稳定性，实验六仅覆盖 eval 模式与两条短样本。")
numbered(doc, "带状剪枝的模块归因（嵌入与各层损伤贡献）、结构化剪枝与随机剪枝对照，以及重训/QAT 后的恢复幅度；实验九已扫描比例台阶至 0.4%、5%、10%，其余未测。")
numbered(doc, "小层真实校准拟合的跨文本、跨领域泛化；多层或整网压缩后的精度恢复与速度-精度折中；层间补偿、整网重训/QAT 后的恢复幅度；权重体积与多后端同台对比；连续与隔层排布在重训后的表现；冻结主干只训小层之外的周边层联合微调收益；共享嵌入两端同压、词表聚类/桶编码与嵌入侧整网重训。实验十二单层近基线、实验十三单层端到端无收益、实验十四多层可测加速但困惑度严重退化、实验十五 8 层隔层略优而 14 层隔层更差、实验十七冻结主干重训回收约四成困惑度但仍距基线明显、实验十八轻损隔层臂回收困惑度而崩溃偶臂救不回、实验十九嵌入 SVD 裁剪精度代价高而新鲜小层不迁移、实验二十哈希 MLP/DNN 与 IF-SNN 代理仍拟合不动嵌入、实验二十一可逆耦合段救不回入口信息损失、实验二十二纯正交可逆线性层学不动嵌入、实验二十三加深小层未带来明确精度优势、实验二十四可变形偏移层未改善拟合且层级更慢、实验二十五拟合在 10%～17% 收缩比后饱和而更宽未转化为泛化、实验二十六趋势跨两层位复核一致但仅 13/20 两层位、实验二十七隔层 8 层同时替换英文退化放大且未靠收缩比回收，均未整网重训、未做稳健复测。")
numbered(doc, "低秩删参在真实校准数据上的可恢复秩；SVD 截断与层间补偿联合训练后的压缩比；实验十一、十二仅单层、固定秩 64、未重训。")
numbered(doc, "1.7B 蒸馏配方迭代（实验二十九至三十二）：问题层 L2 欠拟合、L0 小样本过拟合，局部耦合联训失稳；健康层在 5%～10% 预算下退化平缓。累计前缀前传、跨文本/多语言/长文本泛化、邻层单蒸初始化与降 LR 后的耦合重训、教师旁路/低秩残差改造、整网重训/QAT 恢复幅度均未验；336 token 单次测量，极端 ppl 不稳定，趋势以余弦与 rel_l2 为准。")
numbered(doc, "自由两直线几何裁剪（实验三十三）仅 5 个健康层试点：输入列裁剪不可行、一轮到天花板。全 18 层几何裁剪表现、更低代理门槛下的崩塌台阶、列方向冗余归因、裁后蒸馏在多层/整网重训/QAT 下的恢复幅度，以及跨文本/多语言/长文本泛化均未验；261 token 单次测量，趋势以余弦与 rel_l2 为准。")
numbered(doc, "组合删层加蒸馏（实验三十四）与注意力低秩叠加（实验三十五）：整层恒等跳过无补偿在 1.7B 直接崩，低秩逐层误差累积；最终静态压缩体参数 −66.5%、MAC −81.1%，端到端不可用。用大规模数据集加小算力（LoRA/QLoRA 或邻层联合微调）能否把残废模型拉回、恢复幅度多少，教师旁路/低秩残差改造、注意力 v 投影短板的补偿方式、整网重训/QAT 恢复幅度均未验；336 token 单次测量，趋势以余弦与 top5 为准。")
numbered(doc, "0 训练随机对照（实验三十六）：残废臂比同结构随机学生低 2～3 个数量级但 top5 仍全 0，蒸馏信号厚度有限；随机整网与残废臂 logits 近似不相关。蒸馏学生在更大/多语言/长文本数据上的可恢复性、邻层联合微调或整网 QAT 能否把残主干信号重新激发、随机结构对照的跨文本稳健性均未验；两条提示词单次测量，趋势以余弦与 top5 为准。")
numbered(doc, "嵌入/词表侧离线画像（实验三十七）：嵌入表低秩冗余有限、词表近重复仅约 1.5%，低秩裁剪与词表合并在嵌入侧都不是有效杠杆。SVD 热启动低秩因子在导入语料后微调能否拉回重建、嵌入两端同压、词表聚类/桶编码细化、整网重训/QAT 恢复幅度，以及跨文本、多语言、长文本泛化均未验；68 个真实 token 单次测量，近邻高余弦不等于可安全合并。")
numbered(doc, "对角或带状置零后经重训练/QAT 能恢复多少精度，实验七与实验八均未做恢复实验。")

# ============================= 11 模型选型 =============================
h1(doc, "11　下一阶段模型选型建议")
body(doc, "现有 Qwen3-0.6B 基线偏弱（EN ppl 84.01 / ZH 107.51）。本章按本机实测硬件，在“单训层能上 GPU、收缩后 CPU 可快推、后续可在 GPU 后训练、基线性能达标”四条约束下，给出更大模型的选型。显存/内存为按参数规模的估算，CPU 吞吐为未实测投影，落地前需复测。")
body(doc, "本机实测：i5-13500H 12 核 16 线程，内存 15.6 GB；RTX 4050 Laptop 6 GB（6141 MiB，sm_89，驱动 CUDA 13.1）；C 盘剩余约 18 GB、D 盘剩余约 71 GB；CUDA 版 torch 2.14.1+cu130 已装并通过前向/反向验证（见 4.3）。")
table(doc, "表 52　候选模型与本机承载对照",
      ["模型", "总参/非嵌入", "BF16 权重估算", "6 GB GPU 单训层", "15.6 GB RAM 推理", "代表基准（Base）", "结论"],
      [
          ["Qwen3-0.6B", "0.6B / ≈0.44B", "≈1.2 GB", "可跑（现状）", "宽松", "MMLU 52.81、GSM8K 59.59、EvalPlus 36.23", "基线偏弱，留作对照"],
          ["Qwen3-1.7B", "1.7B / ≈1.39B", "≈3.4 GB", "可干净放下，有余量", "宽松，占约 1/3 内存", "MMLU 62.63、GSM8K 75.44、MATH 43.50、EvalPlus 52.70", "主选"],
          ["Qwen3-4B", "4.0B / 3.6B", "≈8.0 GB", "BF16 超 6 GB，需 INT8 教师或 CPU 卸载", "偏紧，建议量化权重", "MMLU-Pro 50.58、GSM8K 87.79、MATH 54.10、EvalPlus 63.53", "质量优先次选"],
          ["Qwen3-8B", "8B", "≈16 GB", "权重超显存，训练加激活溢出", "BF16 超内存，只能重度量化", "基准更强但承载代价过高", "不建议"],
          ["14B/32B、30B-A3B", "14B 以上", "28 GB 级以上", "不可行", "不可行", "—", "排除"],
      ],
      aligns=["center", "center", "center", "center", "center", "left", "center"],
      widths=[1.5, 1.5, 1.3, 1.9, 1.7, 2.6, 1.3], size=8)
body(doc, "推荐主选 Qwen3-1.7B：BF16 权重 ≈3.4 GB，6 GB 卡可直接放下，无需量化教师或复杂卸载；CPU 内存余量充足；基准相对 0.6B 明显上一档（MMLU +9.8、GSM8K +15.9、EvalPlus +16.5）；架构与 0.6B 同构（dense、tied 嵌入、SiLU 门控 FFN、RMSNorm + RoPE），现有抓取、R 配方增广、拟合余弦与端到端评测脚本可直接复用。")
body(doc, "次选 Qwen3-4B，仅在接受代价时采用：训练侧用 INT8 冻结教师（≈4 GB）装 6 GB 或 CPU 分层卸载、小层上 GPU；推理侧 CPU 用 INT8/量化权重控内存；目标确需 4B 档推理/代码能力（GSM8K 87.8、EvalPlus 63.5）。8B BF16 ≈16 GB 已超内存，6 GB GPU 训练与重度量化推理均受限，14B/32B 与 MoE 总权重不在本机范围。")
body(doc, "落地前置：一是在 D 盘环境安装与驱动兼容的 CUDA 版 torch，先验证 `torch.cuda.is_available()` 并完成一次前向/反向（已完成，见 4.3）；二是 HF/ModelScope 缓存与权重落 D 盘，避免写满 C 盘；三是训练前关闭占用 GPU 的后台程序、释放显存；四是新基线已在相同两条提示词上复测 ppl/余弦/top5 与时延（见 4.4 表 53），后续对照不再引用 0.6B 基线；五是按新 config 适配 hidden/intermediate/层数/头数，先单层跑通再上隔层。")
body(doc, "后训练口径：6 GB 显存以 LoRA/QLoRA 为主；全网络全量微调的 Adam 状态（权重+梯度+一阶/二阶矩）在本机装不下，需更大显存或云端。风险与未验证：1.7B/4B 的 CPU 解码速度未实测，4B 卸载/INT8 可行性与量化精度未在本机跑过，RAM 余量随后台浮动；跨文本泛化、多层/整网收缩后的精度恢复、排布与整网重训/QAT 折中，换大模型后仍需重新验证。")

# ============================= 附录 =============================
p = doc.add_paragraph()
p.paragraph_format.line_spacing = 1.0
p.paragraph_format.space_after = Pt(0)
run = p.add_run()
run.add_break(WD_BREAK.PAGE)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(0)
p.paragraph_format.space_after = Pt(12)
p.paragraph_format.line_spacing = 1.0
run = p.add_run("附录 A　复现说明")
set_run(run, HEI, 16, bold=True)

body(doc, "环境为 D:\\conda\\envs\\SNN 下的 Python 3.12.16，PyTorch 2.14.1+cu130（CUDA 可用），spikingjelly 2.0.0。下列文件与脚本同置于 snn-feasibility 目录。")
table(doc, "表 A.1　复现材料清单",
      ["文件", "内容"],
      [
          ["模型选型建议.md", "第 11 章：本机硬件实测、候选模型承载对照与 1.7B/4B 选型建议、前置条件与风险"],
          ["probe_activation_stats.py", "实验一与实验三：全模型激活统计与速度"],
          ["activation_stats.json", "28 层 × 4 类张量的原始统计"],
          ["bench_cpu_sparse.py", "实验四：稠密与稀疏矩阵乘"],
          ["bench_int8_vs_popcount.py", "实验五：int8 量化与位打包"],
          ["exp_repeat_forward.py", "实验六：同上下文重复前向稳定性"],
          ["exp_repeat_results.json", "实验六全部原始指标（困惑度、top、余弦、时延）"],
          ["exp_diagonal.py", "实验七：权重对角置零与注意力对角掩码消融"],
          ["exp_diag_results.json", "实验七原始指标与逐层置零明细"],
          ["exp_xband.py", "实验八：X 双对角带状剪枝（带宽二分至 25%）"],
          ["exp_xband_results.json", "实验八原始指标与分模块置零比例"],
          ["exp_xband_sweep.py", "实验九：移除比例扫描（主带与 X 带对照臂，逐点恢复 pristine 权重）"],
          ["exp_xband_sweep.json", "实验九全部扫描原始指标（困惑度、top、余弦、时延、置零比例）"],
          ["exp_layer_fit.py", "实验十：单层小层拟合（瓶颈中间维扫描、替换评测与未训练对照）"],
          ["exp_layer_fit.json", "实验十拟合指标、真实样本拟合与替换后原始指标"],
          ["diag_layer_fit.py / exp_layer_fit_diag.json", "实验十目标输出统计量与平凡预测基线诊断"],
          ["exp_layer_prune.py", "实验十一：低秩删参与随机数据跟随拟合（秩扫描、微调与 SVD 对照）"],
          ["exp_layer_prune.json", "实验十一秩能量、拟合指标、真实样本拟合与替换后原始指标"],
          ["exp_layer_calib.py", "实验十二：真实分布校准（G/C/R 三配方 × MLP/低秩两路线拟合与替换评测）"],
          ["exp_layer_calib.json", "实验十二真实输入统计、拟合指标与替换后原始指标"],
          ["demo_speed_compare.py", "实验十三：基线与改后模型自回归续写测速 demo（端到端时延、吞吐、困惑度、层级微基准）"],
          ["demo_speed_results.json", "实验十三端到端时延/吞吐/困惑度/余弦与层级微基准原始指标"],
          ["exp_multilayer_fit.py", "实验十四：逐层校准合成拟合 + 后 4/8/14 层与前 8 层对照测速"],
          ["exp_multilayer.json", "实验十四各臂时延/吞吐/困惑度/余弦/top5、逐层拟合余弦与理论 MAC"],
          ["exp_interleave_fit.py", "实验十五：隔层 vs 连续对照，8/14 层隔层臂拟合与端到端测速，并入实验十四连续臂"],
          ["exp_interleave.json", "实验十五隔层臂时延/吞吐/困惑度/余弦/top5、逐层拟合余弦、理论 MAC 与连续臂对照"],
          ["demo_chat.py", "可演示 chat：注册基线/单层/E14 多层/E15 隔层共 10 条臂，交互切换、单轮对话、同台对照与全臂演示表"],
          ["demo_chat_results.json", "演示脚本全臂对照表（ppl、解码中位时延、吞吐、加速比、余弦、top5、续写文本）"],
          ["exp_retrain.py", "实验十七：冻结主干只训后 4 层替换小层（R 增广蒸馏），重训前后端到端对照"],
          ["exp_retrain.json", "实验十七重训前后 ppl/余弦/top5/速度、逐层验证余弦、训练历史与可训参数、墙钟"],
          ["sub_weights/retrain_last4/", "实验十七重训后 4 个小层权重（不覆盖 E14 缓存）"],
          ["exp_retrain_interleave.py", "实验十八：冻结主干只训三条隔层臂替换小层（R 增广蒸馏），重训前后端到端对照"],
          ["exp_retrain_interleave.json", "实验十八三臂重训前后 ppl/余弦/top5/速度、逐层验证余弦、训练历史与可训参数、墙钟"],
          ["sub_weights/retrain_alt8/、retrain_alt14_odd/、retrain_alt14_even/", "实验十八各臂重训后小层权重（不覆盖 E14/E15 缓存）"],
          ["exp_embed_compress.py", "实验十九：共享嵌入 SVD 秩裁剪与新鲜瓶颈小层蒸馏对照，拟合余弦/体积/端到端 ppl 与速度"],
          ["exp_embed_compress.json", "实验十九各路线保留能量、验证余弦、参数/体积、端到端 ppl/余弦/top5/加速与训练历史"],
          ["exp_embed_surrogate.py", "实验二十：哈希桶 MLP/DNN、IF-SNN 代理嵌入蒸馏与随机对照，全词表合成目标拟合与端到端评测"],
          ["exp_embed_surrogate.json", "实验二十各路线随机留出/真实 token 余弦、参数/体积、端到端 ppl/余弦/top5/加速与训练历史"],
          ["exp_embed_inn.py", "实验二十一：同维可逆耦合层（iNN）代理嵌入 + 头级旁路诊断，SVD/INN/HashMLP/随机对照"],
          ["exp_embed_inn.json", "实验二十一拟合余弦、头级旁路 logits 余弦/top5/CE、参数/体积、端到端 ppl/余弦/top5/加速与训练历史"],
          ["exp_embed_inn2.py", "实验二十二：纯正交可逆线性层代理嵌入，可学习码表/固定种子两入口 + 旁路诊断，SVD/inn_latent/inn_seed/随机对照"],
          ["exp_embed_inn2.json", "实验二十二拟合余弦、头级旁路 logits 余弦/top5/CE、参数/体积、端到端 ppl/余弦/top5/加速与训练历史"],
          ["exp_layer_depth.py", "实验二十三：同参数量单层/两层/三层小层蒸馏替换第 13 层，拟合余弦、端到端 ppl/余弦/top5/速度与层级微基准"],
          ["exp_layer_depth.json", "实验二十三各臂参数/MAC、训练/验证/真实留出余弦、层级耗时与提速、端到端 ppl/余弦/top5/加速与训练历史"],
          ["exp_offset_layer.py", "实验二十四：OffsetLayer 可变形偏移结构蒸馏替换第 13 层，通道轴重采样 + bottleneck MLP，拟合余弦、端到端 ppl/余弦/top5/速度与层级微基准"],
          ["exp_offset_layer.json", "实验二十四各臂参数/MAC、训练/真实留出余弦、偏移幅度、层级耗时与提速、端到端 ppl/余弦/top5/加速，并引用 E23 plain MLP 对照"],
          ["exp_contraction.py", "实验二十五：收缩比扫描，单层 plain MLP 替换第 13 层，5%/10%/17%/25%/33% 五档 + 随机对照，拟合余弦、端到端 ppl/余弦/top5/速度与层级微基准"],
          ["exp_contraction.json", "实验二十五各臂瓶颈维、参数/MAC、收缩比、训练/真实留出余弦、层级耗时与提速、端到端 ppl/余弦/top5/加速与训练历史"],
          ["exp_contraction2.py", "实验二十六：跨层普适性 + 拐点加密，第 13、20 层各 8 档收缩比 + 随机对照，拟合余弦、端到端 ppl/余弦/top5/速度与层级微基准"],
          ["exp_contraction2.json", "实验二十六两层位各臂瓶颈维、参数/MAC、收缩比、训练/真实留出余弦、层级耗时与提速、端到端 ppl/余弦/top5/加速与训练历史"],
          ["exp_interleave_contraction.py", "实验二十七：隔层蒸馏收缩比扫描，alt8 八层各 8 档 + 随机对照，逐层拟合余弦、端到端 ppl/余弦/top5/速度与理论 FFN MAC"],
          ["exp_interleave_contraction.json", "实验二十七各层各臂瓶颈维、参数/MAC/收缩比、训练/真实留出余弦、端到端 ppl/余弦/top5/加速与训练历史"],
          ["download_ms_qwen17b.py", "实验二十八：经 ModelScope 下载 Qwen3-1.7B 权重到 D:\\models\\Qwen3-1.7B（断点续传，限定 config/tokenizer/分片）"],
          ["eval_baseline_gpu.py", "实验二十八：1.7B GPU bf16 基线复测，两条提示词 ppl/CE/解码时延/吞吐，落盘基线 logits 供后续对照"],
          ["baseline_qwen17b_gpu.json", "实验二十八基线环境、config 与 EN/ZH ppl/CE/时延/吞吐原始指标"],
          ["baseline_qwen17b_gpu_logits.pt", "实验二十八 24 步生成 logits（EN/ZH 各 (24,151936)），候选臂 compare() 对照基准"],
          ["exp_e29_sequential.py", "实验二十九：1.7B 逐层 FFN 顺序蒸馏 harness，学生栈前传、R 增广、逐层重建余弦与累计前缀端到端评测"],
          ["exp_e29_sequential.json", "实验二十九逐层重建/学生栈余弦、微基准提速、累计前缀 after 端到端 ppl/相对/余弦/top5/时延/生成文本/训练历史"],
          ["analyze_e29.py", "实验二十九汇总表与健康层筛选（ppl ≤+20%、EN/ZH 余弦 >0.8）"],
          ["exp_e30_capacity_couple.py", "实验三十：扩容扩样 + 问题层局部耦合，10 段 336 token 校准集，问题层单蒸后 ±1 窗口 MSE+KL 联训"],
          ["exp_e30_capacity_couple.json", "实验三十阶段 A 单蒸 / 阶段 B 联训各层拟合余弦、rel_l2、重建余弦与端到端 ppl/余弦/top5/时延及训练历史"],
          ["exp_e31_param_sweep.py", "实验三十一：欠拟合层预算扫描，L2/L0 各 5 档收缩比，train/val/重建余弦、rel_l2 与单层替换端到端评测"],
          ["exp_e31_param_sweep.json", "实验三十一各层各档瓶颈维、参数/比、训练/验证/重建余弦、rel_l2/mse 与端到端 ppl/余弦/top5/时延及训练历史"],
          ["exp_e32_healthy_aggressive.py", "实验三十二：健康层激进压缩反向验证，18 健康层 r=0.05/0.10 单蒸，单层替换端到端评测并挂接 E29 r=0.17 对照"],
          ["exp_e32_healthy_aggressive.json", "实验三十二各健康层各档瓶颈维、参数/比、训练/验证/重建余弦与端到端 ppl/相对/余弦/top5/时延及训练历史"],
          ["exp_e33_freeline_prune.py", "实验三十三：自由斜率两直线裁剪 + 裁后蒸馏，半平面切边贪心搜索、近层代理把关，裁剪教师 FFN 后蒸馏 d→|R|→d 小层，单层替换端到端抽验"],
          ["exp_e33_freeline_prune.json", "实验三十三各试点层保留 R/C、参数占比、裁后/蒸后代理余弦与 rel_l2、端到端 ppl/相对/余弦/top5 及候选线网格记录"],
          ["sub_weights/", "实验十三至十五缓存的小层权重（单层 R 配方与逐层 mlp512）"],
          ["make_figures.py", "图 1 至图 5 的生成脚本"],
          ["make_fig7.py", "图 7 的生成脚本（实验十拟合质量与替换对照）"],
          ["make_fig8.py", "图 8 的生成脚本（实验十一低秩拟合与替换对照）"],
          ["make_fig9.py", "图 9 的生成脚本（实验十二真实校准拟合与替换对照）"],
          ["make_fig10.py", "图 10 的生成脚本（实验十三端到端时延与层级微基准对照）"],
          ["make_fig11.py", "图 11 的生成脚本（实验十四各替换臂时延与困惑度对照）"],
          ["make_fig12.py", "图 12 的生成脚本（实验十五隔层与连续对照困惑度和加速）"],
          ["make_fig13.py", "图 13 的生成脚本（实验十七重训前后困惑度与余弦/top5 对照）"],
          ["make_fig14.py", "图 14 的生成脚本（实验十八三隔层臂重训前后困惑度与余弦/top5 对照）"],
          ["make_fig15.py", "图 15 的生成脚本（实验十九嵌入压缩各路线困惑度、验证余弦与体积占比对照）"],
          ["make_fig16.py", "图 16 的生成脚本（实验二十小网络代理各路线困惑度、验证余弦与体积占比对照）"],
          ["make_fig17.py", "图 17 的生成脚本（实验二十一可逆 iNN 各路线困惑度、拟合余弦与旁路 top5 对照）"],
          ["make_fig18.py", "图 18 的生成脚本（实验二十二纯可逆线性层各路线困惑度、拟合余弦与旁路 top5 对照）"],
          ["fig19_layer_depth.png", "实验二十三同参单层/两层/三层各臂困惑度、拟合余弦与层级提速对照"],
          ["make_fig19.py", "图 19 的生成脚本（实验二十三各臂困惑度、拟合余弦与层级提速对照）"],
          ["fig20_offset_layer.png", "实验二十四偏移层与 E23 plain MLP 各臂困惑度、拟合余弦与层级提速对照"],
          ["make_fig20.py", "图 20 的生成脚本（实验二十四偏移层与 plain MLP 各臂困惑度、拟合余弦与层级提速对照）"],
          ["fig21_contraction.png", "实验二十五拟合余弦、端到端困惑度、层级提速与 MAC 随收缩比对照"],
          ["make_fig21.py", "图 21 的生成脚本（实验二十五各收缩比拟合余弦、困惑度、提速与 MAC 对照）"],
          ["make_fig22.py", "图 22 的生成脚本（实验二十六两层位拟合余弦、困惑度与提速对照）"],
          ["make_fig23.py", "图 23 的生成脚本（实验二十七隔层平均拟合余弦、困惑度与理论 MAC 占比对照）"],
          ["要求书正文.txt、figs\\image1～3.jpeg", "要求书正文抽取与三张原图"],
      ],
      aligns=["left", "left"],
      widths=[5.8, 10.2])

body(doc, "复现命令如下，逐条执行即可。", indent=True)
p = doc.add_paragraph()
p.paragraph_format.left_indent = Pt(24)
p.paragraph_format.space_before = Pt(4)
p.paragraph_format.space_after = Pt(4)
p.paragraph_format.line_spacing = 1.5
run = p.add_run('& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\probe_activation_stats.py"')
set_run(run, TNR, 10.5)
for cmd in ['& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\bench_cpu_sparse.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\bench_int8_vs_popcount.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_repeat_forward.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_diagonal.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_xband.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_xband_sweep.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_layer_fit.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\diag_layer_fit.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_layer_prune.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_layer_calib.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\demo_speed_compare.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_multilayer_fit.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_interleave_fit.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\demo_chat.py" demo',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_retrain.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_retrain_interleave.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_embed_compress.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_embed_surrogate.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_embed_inn.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_embed_inn2.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_layer_depth.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_offset_layer.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_contraction.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_contraction2.py"',
            '& "D:\\conda\\envs\\SNN\\python.exe" "snn-feasibility\\exp_interleave_contraction.py"']:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(24)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.5
    run = p.add_run(cmd)
    set_run(run, TNR, 10.5)

body(doc, "复现时须注意三点：全部基准为单次测量，无重复试验，数值在正负 10% 内应视为噪声；实验四与实验五使用随机数据构造，不代表真实模型分布；实验一依赖 1.50 GB 权重文件与 15.6 GB 内存，首次加载约需 30 秒。")

doc.save(str(OUTDOC))
print("saved", OUTDOC)
print("paragraphs", len(doc.paragraphs))
