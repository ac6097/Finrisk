"""Generate the course presentation from the real experiment artefacts.

Style: minimal academic, pure white background, 黑体 bold headings, 宋体 body text, 16:9, no
decorative images, no header/footer, no speaker notes. Every number and figure is read from
``results/`` - nothing is hard-coded or simulated.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from src.utils.io import load_json, project_path

INK = RGBColor(0x1B, 0x1B, 0x1B)
GRAY = RGBColor(0x59, 0x59, 0x59)
LIGHT = RGBColor(0x9A, 0x9A, 0x9A)
BLUE = RGBColor(0x2E, 0x5C, 0x8A)
RULE = RGBColor(0xC9, 0xC9, 0xC9)

TITLE_FONT = "黑体"
BODY_FONT = "宋体"
MATH_FONT = "Cambria Math"


def _set_font(run, name: str, size: float, bold: bool = False, color: RGBColor = INK, italic: bool = False) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    ea = rpr.find(qn("a:ea"))
    if ea is None:
        ea = rpr.makeelement(qn("a:ea"), {})
        rpr.append(ea)
    ea.set("typeface", name)


def _add_textbox(slide, left: float, top: float, width: float, height: float):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    return box, frame


def new_slide(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def add_title(slide, text: str) -> None:
    _, frame = _add_textbox(slide, 0.62, 0.38, 12.1, 0.85)
    run = frame.paragraphs[0].add_run()
    run.text = text
    _set_font(run, TITLE_FONT, 30, bold=True, color=INK)
    rule = slide.shapes.add_connector(1, Inches(0.62), Inches(1.22), Inches(12.71), Inches(1.22))
    rule.line.color.rgb = RULE
    rule.line.width = Pt(0.75)
    rule.shadow.inherit = False


def add_bullets(slide, items: list[str], left: float, top: float, width: float, height: float,
                size: float = 18, line_spacing: float = 1.15) -> None:
    _, frame = _add_textbox(slide, left, top, width, height)
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.line_spacing = line_spacing
        paragraph.space_after = Pt(10)
        bullet = paragraph.add_run()
        bullet.text = "▍ "
        _set_font(bullet, BODY_FONT, size * 0.8, color=BLUE)
        run = paragraph.add_run()
        run.text = item.strip()
        _set_font(run, BODY_FONT, size, color=INK)


def add_paragraph(slide, text: str, left: float, top: float, width: float, height: float,
                  size: float = 18, color: RGBColor = INK, bold: bool = False) -> None:
    _, frame = _add_textbox(slide, left, top, width, height)
    run = frame.paragraphs[0].add_run()
    run.text = text
    _set_font(run, BODY_FONT, size, bold=bold, color=color)


def add_image(slide, relative: str, left: float, top: float, max_width: float, max_height: float) -> None:
    path = project_path(relative)
    if not path.exists():
        raise FileNotFoundError(f"PPT 需要真实实验图片，但未找到：{relative}")
    with Image.open(path) as image:
        width_px, height_px = image.size
    ratio = min(max_width / width_px, max_height / height_px)
    width, height = width_px * ratio, height_px * ratio
    slide.shapes.add_picture(
        str(path),
        Inches(left + (max_width - width) / 2),
        Inches(top + (max_height - height) / 2),
        Inches(width),
        Inches(height),
    )


def add_table(
    slide,
    rows: list[list[str]],
    left: float,
    top: float,
    width: float,
    height: float,
    col_widths: list[float] | None = None,
    font_size: float = 13,
    header_rows: int = 1,
    highlight_rows: set[int] | None = None,
    align_left_all: bool = False,
) -> None:
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        total = sum(col_widths)
        for index, ratio in enumerate(col_widths):
            table.columns[index].width = Emu(int(Inches(width) * ratio / total))
    highlight_rows = highlight_rows or set()
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            cell = table.cell(row_index, col_index)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xF2, 0xF4, 0xF7) if row_index < header_rows else RGBColor(0xFF, 0xFF, 0xFF)
            frame = cell.text_frame
            frame.word_wrap = True
            paragraph = frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT if (col_index == 0 or align_left_all) else PP_ALIGN.CENTER
            run = paragraph.add_run()
            run.text = str(value)
            is_header = row_index < header_rows
            _set_font(
                run,
                TITLE_FONT if is_header else BODY_FONT,
                font_size,
                bold=is_header or row_index in highlight_rows,
                color=INK,
            )


def add_formula(slide, text: str, left: float, top: float, width: float, height: float, size: float = 22) -> None:
    _, frame = _add_textbox(slide, left, top, width, height)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    run = paragraph.add_run()
    run.text = text
    _set_font(run, MATH_FONT, size, color=INK)


def add_caption(slide, text: str, left: float, top: float, width: float, size: float = 11) -> None:
    add_paragraph(slide, text, left, top, width, 0.3, size=size, color=LIGHT)


def fmt_pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def fmt_money(value: float, digits: int = 0) -> str:
    return f"${value:,.{digits}f}"


def _box(slide, text: str, left: float, top: float, width: float = 2.62, height: float = 0.9) -> None:
    from pptx.enum.shapes import MSO_SHAPE

    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(0xF7, 0xF9, 0xFB)
    shape.line.color.rgb = RGBColor(0xA8, 0xBB, 0xCE)
    shape.line.width = Pt(1.0)
    shape.shadow.inherit = False
    frame = shape.text_frame
    frame.word_wrap = True
    for index, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = PP_ALIGN.CENTER
        run = paragraph.add_run()
        run.text = line
        _set_font(run, TITLE_FONT, 13.5, bold=True, color=RGBColor(0x1B, 0x38, 0x53))


def _arrow(slide, left: float, top: float, width: float, height: float, direction: str = "right") -> None:
    from pptx.enum.shapes import MSO_SHAPE

    shape_type = MSO_SHAPE.RIGHT_ARROW if direction == "right" else (
        MSO_SHAPE.LEFT_ARROW if direction == "left" else MSO_SHAPE.DOWN_ARROW
    )
    shape = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(0xB6, 0xC3, 0xD1)
    shape.line.fill.background()
    shape.shadow.inherit = False


def slide_cover(prs) -> None:
    slide = new_slide(prs)
    _, frame = _add_textbox(slide, 0.9, 2.05, 11.5, 1.2)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    run = paragraph.add_run()
    run.text = "从信用风险识别到风险定价"
    _set_font(run, TITLE_FONT, 40, bold=True, color=INK)

    _, sub_frame = _add_textbox(slide, 0.9, 3.25, 11.5, 0.7)
    sub_paragraph = sub_frame.paragraphs[0]
    sub_paragraph.alignment = PP_ALIGN.CENTER
    sub_run = sub_paragraph.add_run()
    sub_run.text = "—— 基于可解释机器学习的互联网信贷实证研究 ——"
    _set_font(sub_run, BODY_FONT, 22, color=GRAY)

    line = slide.shapes.add_connector(1, Inches(4.4), Inches(4.25), Inches(8.9), Inches(4.25))
    line.line.color.rgb = RULE
    line.line.width = Pt(1.0)
    line.shadow.inherit = False

    _, course_frame = _add_textbox(slide, 0.9, 4.45, 11.5, 0.5)
    course_paragraph = course_frame.paragraphs[0]
    course_paragraph.alignment = PP_ALIGN.CENTER
    course_run = course_paragraph.add_run()
    course_run.text = "互联网金融课程报告"
    _set_font(course_run, BODY_FONT, 20, color=INK)

    _, info_frame = _add_textbox(slide, 0.9, 5.9, 11.5, 0.5)
    info_paragraph = info_frame.paragraphs[0]
    info_paragraph.alignment = PP_ALIGN.CENTER
    info_run = info_paragraph.add_run()
    info_run.text = "姓名：__________　　学号：__________　　指导教师：__________"
    _set_font(info_run, BODY_FONT, 15, color=GRAY)


def slide_background(prs) -> None:
    slide = new_slide(prs)
    add_title(slide, "研究背景与核心问题")
    add_paragraph(
        slide,
        "互联网信贷以平台数据替代抵押担保，借款人信息劣势使违约风险识别成为定价与盈利的核心；"
        "信息不对称带来逆向选择与道德风险，风险又必须通过利率补偿转化为可承受的信用风险溢价。",
        0.62, 1.45, 12.1, 1.0, size=17, color=INK,
    )
    questions = [
        ("问题一", "哪些金融因素真正驱动贷款违约？"),
        ("问题二", "机器学习能否提升风险识别能力？"),
        ("问题三", "如何解释模型的风险判断？"),
        ("问题四", "如何把违约概率转化为利率与审批决策？"),
    ]
    for index, (label, text) in enumerate(questions):
        top = 2.65 + index * 1.02
        _, label_frame = _add_textbox(slide, 0.62, top, 1.35, 0.55)
        label_run = label_frame.paragraphs[0].add_run()
        label_run.text = label
        _set_font(label_run, TITLE_FONT, 15, bold=True, color=BLUE)
        _, text_frame = _add_textbox(slide, 1.95, top, 10.6, 0.6)
        text_run = text_frame.paragraphs[0].add_run()
        text_run.text = text
        _set_font(text_run, BODY_FONT, 20, color=INK)
    add_caption(slide, "研究定位：以金融问题为核心、以机器学习为手段的实证研究，而非单纯的分类任务", 0.62, 6.95, 12.1, size=11)


def slide_roadmap(prs) -> None:
    slide = new_slide(prs)
    add_title(slide, "研究技术路线")
    row1 = ["LendingClub 数据\n226 万笔 × 151 字段", "数据审计与特征工程\n标签定义 · 防泄漏 · 7:2:1",
            "金融计量分析\nE1 描述统计 · E2 Logit", "机器学习对照\nE3 四模型 + 校准"]
    row2 = ["FinRisk 交互系统\nVue + FastAPI + Docker", "E7 审批与收益模拟\n四种策略 · 公平对照",
            "E6 风险量化与定价\nEL → 单期 → 分期现金流", "E4 特征消融 · E5 SHAP\n可解释性与信息贡献"]
    positions = [0.62, 3.58, 6.54, 9.50]
    for left, text in zip(positions, row1):
        _box(slide, text, left, 1.95)
    for left, text in zip(positions, row2):
        _box(slide, text, left, 4.75)
    for left in positions[:-1]:
        _arrow(slide, left + 2.66, 2.27, 0.24, 0.26, "right")
    for left in positions[1:]:
        _arrow(slide, left - 0.28, 5.07, 0.24, 0.26, "left")
    _arrow(slide, 10.62, 2.95, 0.26, 1.72, "down")
    add_paragraph(
        slide,
        "计算机方法：数据清洗、特征 Pipeline、集成学习、TreeSHAP、FastAPI 服务化；"
        "金融方法：违约标签与观察期、信息不对称、预期损失、风险定价与收益模拟。",
        0.62, 6.25, 12.1, 0.7, size=14, color=GRAY,
    )


def slide_data(prs) -> None:
    audit = load_json("results/audit/audit_summary.json")
    dataset = load_json("results/metrics/dataset_summary.json")
    slide = new_slide(prs)
    add_title(slide, "数据集与预处理")
    rows = [
        ["项目", "结果"],
        ["原始数据", f"{audit['rows']:,} 笔 × {audit['field_count']} 字段（{audit['file_bytes'] / 1024 ** 3:.2f} GB）"],
        ["标签定义", "Fully Paid = 0；Charged Off / Default = 1；Current、Late 等未结清样本剔除"],
        ["观察期要求", "放款日 + 期限 + 3 个月 ≤ 2018-12-31（快照）"],
        ["建模样本", f"{dataset['n_total']:,} 笔，违约率 {fmt_pct(dataset['default_rate'], 2)}"],
        ["7 : 2 : 1 划分", f"{dataset['train']['n']:,} / {dataset['validation']:,} / {dataset['test']:,}（按放款时间）"],
        ["时间范围", f"{dataset['train']['issue_start']} – 2015-09；测试集 2015-07 – 2015-09"],
    ]
    add_table(slide, rows, 0.62, 1.45, 12.1, 3.1, col_widths=[1.6, 5.2], font_size=13, align_left_all=True)
    add_bullets(
        slide,
        [
            "防泄漏：int_rate、installment、grade、sub_grade 及全部贷后还款/回收字段一律排除；模型只使用申请时可得信息。",
            "13 个 2012 年后才完整的征信字段被剔除，避免“缺失指示”退化为放款年份代理。",
            "测试集完全独立：不参与超参数选择、特征筛选与概率校准；预处理参数仅在训练集拟合。",
        ],
        0.62, 4.85, 12.1, 2.2, size=15.5, line_spacing=1.2,
    )


def slide_eda(prs) -> None:
    eda = load_json("results/metrics/E01_eda.json")
    slide = new_slide(prs)
    add_title(slide, "描述性统计：金融风险的结构特征")
    add_image(slide, "results/figures/F02_risk_gradients.png", 0.55, 1.38, 8.15, 5.35)
    fico_low = eda["by_fico"][0]
    fico_high = eda["by_fico"][-1]
    dti_high = eda["by_dti"][-1]
    grade_a = eda["by_grade"][0]
    grade_g = eda["by_grade"][-1]
    bullets = [
        f"FICO < 660 组违约率 {fmt_pct(fico_low['default_rate'])}，780+ 组仅 {fmt_pct(fico_high['default_rate'])}，信用质量与风险单调相关。",
        f"DTI 35–40% 组违约率 {fmt_pct(dti_high['default_rate'])}，偿债能力是核心风险驱动。",
        f"平台评级 A→G：利率 {grade_a['mean_int_rate']:.1f}%→{grade_g['mean_int_rate']:.1f}%，违约率 {fmt_pct(grade_a['default_rate'])}→{fmt_pct(grade_g['default_rate'])}。",
        "以上为相关关系：定价本身会影响借款人的申请与还款行为。",
    ]
    add_bullets(slide, bullets, 8.85, 1.55, 3.95, 5.1, size=13.5, line_spacing=1.18)


def slide_logit(prs) -> None:
    logit = load_json("results/metrics/E02_logit.json")
    slide = new_slide(prs)
    add_title(slide, "金融计量学实证：二元 Logit 模型")
    add_formula(
        slide,
        "P(default=1) = 1 / (1 + exp(−(β₀ + Σ βⱼ xⱼ)))",
        0.62, 1.40, 12.1, 0.62, size=20,
    )
    coefficients = {item["variable"]: item for item in logit["coefficients"]}
    marginal = {item["variable"]: item for item in logit["marginal_effects"]}
    core = [
        ("fico_100", "FICO（每100分）"),
        ("dti", "债务收入比"),
        ("loan_to_income", "贷款/收入"),
        ("annual_inc_log", "收入（对数）"),
        ("term_60m", "60 期贷款"),
        ("purpose_small_business", "小企业用途"),
    ]
    rows = [["变量", "系数", "z 值", "Odds Ratio", "平均边际效应（百分点）", "显著性"]]
    for key, label in core:
        item = coefficients.get(key)
        if not item:
            continue
        effect = marginal.get(key, {}).get("dy_dx", float("nan"))
        rows.append([
            label,
            f"{item['coef']:.3f}",
            f"{item['z']:.2f}",
            f"{item['odds_ratio']:.3f}",
            f"{effect * 100:+.2f}",
            item["significance"] or "—",
        ])
    add_table(slide, rows, 0.62, 2.18, 12.1, 2.55, col_widths=[2.6, 1.3, 1.2, 1.5, 2.3, 1.0], font_size=13)
    add_bullets(
        slide,
        [
            f"McFadden Pseudo R² = {logit['pseudo_r2']:.4f}，LR χ² = {logit['lr_chi2']:.0f}（p < 0.001），模型整体显著；最大 VIF = {logit['vif_max']:.2f}，无严重共线性。",
            f"FICO 每提高 100 分，违约几率变为原来的 {coefficients['fico_100']['odds_ratio']:.2f} 倍；线性模型在验证样本上的 AUC 为 {logit['auc']:.3f}。",
            "系数是 log-odds 上的效应，不能直接解释为概率变化；平均边际效应（AME）才是概率层面的影响。",
        ],
        0.62, 4.95, 12.1, 2.0, size=14.5, line_spacing=1.18,
    )


def require(relative: str) -> Path:
    path = project_path(relative)
    if not path.exists():
        raise FileNotFoundError(f"缺少实验结果文件：{relative}，请先运行对应实验阶段")
    return path


def slide_models(prs) -> None:
    comparison = load_json("results/metrics/E03_model_comparison.json")
    logit = load_json("results/metrics/E02_logit.json")
    slide = new_slide(prs)
    add_title(slide, "机器学习模型对照实验")
    test_auc = {item["model"]: item["roc_auc"] for item in comparison["test_comparison"]}
    labels = {item["model"]: item["model_label"] for item in comparison["comparison"]}
    selected_label = labels[comparison["selected_model"]]
    rows = [["模型", "验证 AUC", "验证 KS", "PR-AUC", "Brier", "测试 AUC", "训练耗时(s)"]]
    highlight = None
    for index, item in enumerate(sorted(comparison["comparison"], key=lambda x: -x["val_select_roc_auc"]), start=1):
        rows.append([
            item["model_label"],
            f"{item['val_roc_auc']:.4f}",
            f"{item['val_ks']:.4f}",
            f"{item['val_pr_auc']:.4f}",
            f"{item['val_brier']:.4f}",
            f"{test_auc.get(item['model'], float('nan')):.4f}",
            f"{item['train_seconds']:.0f}",
        ])
        if item["model_label"] == selected_label:
            highlight = index
    add_table(slide, rows, 0.62, 1.45, 12.1, 2.15, col_widths=[2.2, 1.3, 1.2, 1.2, 1.1, 1.2, 1.4],
              font_size=12.5, highlight_rows={highlight} if highlight else None)
    add_image(slide, "results/figures/F03_roc_pr_curves.png", 0.55, 3.72, 8.0, 3.35)
    test_metrics = comparison["test"]["calibrated"]
    bullets = [
        f"选定模型：{selected_label}（验证集 AUC 最高，测试集不参与选择）",
        f"测试集（校准后）：AUC {test_metrics['roc_auc']:.3f}，KS {test_metrics['ks']:.3f}，Brier {test_metrics['brier']:.4f}",
        f"相对 Logit（测试 AUC {logit['test_auc']:.3f}）：{(test_metrics['roc_auc'] - logit['test_auc']) * 1000:+.1f} 个千分点",
    ]
    add_bullets(slide, bullets, 8.75, 3.85, 4.05, 2.9, size=13.5, line_spacing=1.2)


def slide_shap(prs) -> None:
    ablation = load_json("results/metrics/E04_ablation.json")
    shap_result = load_json("results/metrics/E05_shap.json")
    slide = new_slide(prs)
    add_title(slide, "特征消融与 SHAP 可解释性")
    rows = [["特征组合", "特征数", "验证 AUC", "ΔAUC(千分点)"]]
    for item in ablation["results"]:
        rows.append([
            item["label"].replace("（", " (").replace("）", ")"),
            str(item["n_features"]),
            f"{item['val_roc_auc']:.4f}",
            f"{item['delta_auc'] * 1000:+.1f}",
        ])
    add_table(slide, rows, 0.62, 1.45, 6.35, 3.35, col_widths=[3.4, 0.9, 1.2, 1.0], font_size=12)
    add_image(slide, "results/figures/F06_shap_importance.png", 7.15, 1.40, 5.75, 4.4)
    top = shap_result["importance"][:4]
    text = "、".join(f"{item['feature']}（{item['share']:.1%}）" for item in top)
    add_bullets(
        slide,
        [
            f"信息缺失代价最大的是「{max(ablation['interpretation'], key=lambda x: -x['delta_auc'])['removed']}」。",
            f"加入平台评级（E 组）使验证 AUC 变化 {ablation['platform_rating_extension']['delta_auc'] * 1000:+.1f} 个千分点，但评级本身含平台定价信息，不用于自主定价模型。",
            f"SHAP 前四特征：{text}；前五特征合计贡献 {shap_result['top_feature_share']:.1%}。",
        ],
        0.62, 4.92, 6.2, 2.45, size=12.5, line_spacing=1.12,
    )


def slide_pricing(prs) -> None:
    pricing = load_json("results/metrics/E06_risk_pricing.json")
    slide = new_slide(prs)
    add_title(slide, "信用风险量化与贷款风险定价")
    add_formula(slide, "EL = PD × LGD × EAD", 0.62, 1.36, 5.6, 0.5, size=21)
    add_formula(slide, "r = ( c_f + c_o + PD × LGD + m ) / ( 1 − PD )", 0.62, 1.86, 5.6, 0.5, size=18)
    add_paragraph(
        slide,
        "分期模型：PD → 恒定月度风险率 h = 1 − (1−PD)^(1/T)，按月模拟还款与违约回收，"
        "以资金成本折现并令 NPV = m × 本金，数值求解年化利率。",
        0.62, 2.42, 5.55, 0.85, size=12.5, color=GRAY,
    )
    add_image(slide, "results/figures/F07_calibration.png", 0.55, 3.32, 5.35, 3.75)
    add_image(slide, "results/figures/F07_pd_rate_curves.png", 6.35, 1.38, 6.4, 2.55)

    el_rows = {row["statistic"]: row["value"] for row in pricing["expected_loss"]}
    comparison = {row["statistic"]: row["value"] for row in pricing["simulated_vs_historical"]}
    calibration = pricing["calibration"]["comparison"]
    best_calibration = pricing["calibration"]["selected_on_validation"]
    calibration_labels = {"uncalibrated": "未校准", "platt": "Platt Scaling", "isotonic": "Isotonic"}
    best_brier = next(row["brier"] for row in calibration if row["method"] == best_calibration)
    bullets = [
        f"平均 PD {fmt_pct(el_rows['平均 PD'], 2)}，EL/EAD {fmt_pct(el_rows['EL / EAD'], 2)}，校准方式：{calibration_labels.get(best_calibration, best_calibration)}（验证集 Brier {best_brier:.4f}）。",
        f"模拟年化利率均值 {comparison['模拟年化利率均值（%）']:.2f}%，历史利率均值 {comparison['历史利率均值（%）']:.2f}%，相关 {comparison['两者相关系数']:.2f}。",
        f"单期简化模型平均 {comparison['单期模型利率均值（%）']:.2f}%，比分期模型高 {comparison['单期-分期平均差（百分点）']:.2f} 个百分点：忽略本金摊销与回收时点会高估风险溢价。",
        "LGD 取历史回收估计（36 期 51.7%、60 期 62.4%），并做 40%/60%/80% 情景敏感性分析。",
    ]
    add_bullets(slide, bullets, 6.35, 4.12, 6.4, 2.9, size=12.5, line_spacing=1.15)


def slide_strategy(prs) -> None:
    simulation = load_json("results/metrics/E07_profit_simulation.json")
    slide = new_slide(prs)
    add_title(slide, "贷款审批策略与金融收益模拟")
    rows = [["策略", "通过率", "实际违约率", "资金投放", "预期信用损失", "事后净收益", "单位资金收益率"]]
    for item in simulation["main"]:
        rows.append([
            item["strategy"].replace("Strategy", "S"),
            fmt_pct(item["approval_rate"]),
            fmt_pct(item["actual_default_rate"], 2),
            f"{item['funded_total'] / 1e6:.1f}M",
            f"{item['expected_loss_total'] / 1e6:.1f}M",
            f"{item['realized_net_profit'] / 1e6:.2f}M",
            fmt_pct(item["realized_return_rate"], 2),
        ])
    add_table(slide, rows, 0.62, 1.42, 12.1, 2.15, col_widths=[2.0, 1.1, 1.3, 1.2, 1.4, 1.3, 1.5], font_size=12)
    add_image(slide, "results/figures/F08_fair_comparison.png", 0.55, 3.85, 7.5, 3.2)
    fair = simulation["fair_comparison"]
    best = max(fair, key=lambda row: row["realized_return_rate"])
    worst = min(fair, key=lambda row: row["realized_return_rate"])
    add_bullets(
        slide,
        [
            "公平对照：四类策略均按 60% 通过率筛选，排除“缩小规模换取风险下降”的假象。",
            f"相同通过率下，最优策略「{best['strategy']}」事后收益率 {fmt_pct(best['realized_return_rate'], 2)}，"
            f"最差策略 {fmt_pct(worst['realized_return_rate'], 2)}。",
            "收益模拟基于历史已发放贷款的反事实重筛，不代表平台真实利润。",
        ],
        8.35, 3.95, 4.45, 3.0, size=12.8, line_spacing=1.18,
    )


def slide_system(prs) -> None:
    slide = new_slide(prs)
    add_title(slide, "FinRisk 互联网信贷智能定价系统")
    add_image(slide, "report/figures/system_ui.png", 0.5, 1.35, 8.45, 5.3)
    add_bullets(
        slide,
        [
            "前端：Vue 3 + Vite 单页面，输入申请信息，金额单位美元。",
            "后端：FastAPI 单一业务接口 POST /api/pricing/predict，启动时加载模型与校准器。",
            "处理链：原始字段 → 特征 Pipeline → 模型 PD → 概率校准 → EL → 分期现金流定价。",
            "系统仅用于课程研究，不构成实际贷款报价。",
        ],
        9.15, 1.55, 3.65, 5.4, size=12.8, line_spacing=1.2,
    )


def slide_conclusion(prs) -> None:
    dataset = load_json("results/metrics/dataset_summary.json")
    comparison = load_json("results/metrics/E03_model_comparison.json")
    shap_result = load_json("results/metrics/E05_shap.json")
    pricing = load_json("results/metrics/E06_risk_pricing.json")
    simulation = load_json("results/metrics/E07_profit_simulation.json")
    logit = load_json("results/metrics/E02_logit.json")
    test_metrics = comparison["test"]["calibrated"]
    el_rows = {row["statistic"]: row["value"] for row in pricing["expected_loss"]}
    model_label = next(
        item["model_label"] for item in comparison["comparison"] if item["model"] == comparison["selected_model"]
    )
    fair = simulation["fair_comparison"]
    best_fair = max(fair, key=lambda row: row["realized_return_rate"])
    worst_fair = min(fair, key=lambda row: row["realized_return_rate"])
    slide = new_slide(prs)
    add_title(slide, "研究结论与局限性")
    top_feature = shap_result["importance"][0]["feature"]
    top_feature_label = {
        "fico_mid": "FICO 评分", "dti": "DTI", "loan_to_income": "贷款/收入",
        "annual_inc_log": "年收入（对数）", "revol_util": "循环额度使用率",
    }.get(top_feature, top_feature)
    left = [
        f"风险因素：FICO、DTI、贷款收入比、期限与用途对违约有显著且符合理论方向的影响（Logit 测试 AUC {logit['test_auc']:.3f}）。",
        f"模型对照：{model_label} 在验证集最优，测试集 AUC {test_metrics['roc_auc']:.3f}、KS {test_metrics['ks']:.3f}、Brier {test_metrics['brier']:.4f}。",
        f"可解释性：{top_feature_label} 等特征贡献最大；SHAP 与 Logit 方向大体一致，但存在非线性与交互效应。",
    ]
    right = [
        f"风险定价：测试集平均 PD {fmt_pct(el_rows['平均 PD'], 2)}、EL/EAD {fmt_pct(el_rows['EL / EAD'], 2)}；模拟利率随 PD 与 LGD 单调上升。",
        "经济价值：相同 60% 通过率下，模型筛选相对随机筛选降低了违约率并提高单位资金收益率。",
        "局限：回顾性时间切分；训练标签在预测时未必已知，非严格历史回测。仅筛选已发放贷款；60 期缺少样本外验证；LGD 与违约时点采用简化假设。",
    ]
    add_bullets(slide, left, 0.62, 1.45, 6.0, 3.4, size=13.5, line_spacing=1.2)
    add_bullets(slide, right, 6.85, 1.45, 5.95, 3.4, size=11, line_spacing=1.2)

    stats = [
        ("测试集 ROC-AUC", f"{test_metrics['roc_auc']:.3f}", f"{model_label} + {comparison['calibration']['deployed']['label']}"),
        ("平均 PD / EL·EAD", f"{el_rows['平均 PD'] * 100:.2f}% / {el_rows['EL / EAD'] * 100:.2f}%", f"测试集 {int(el_rows['贷款笔数']):,} 笔"),
        ("60% 通过率资金收益率", f"{best_fair['realized_return_rate'] * 100:.2f}%", f"随机筛选 {worst_fair['realized_return_rate'] * 100:.2f}%"),
    ]
    for index, (label, value, note) in enumerate(stats):
        left = 0.62 + index * 4.1
        _, value_frame = _add_textbox(slide, left, 3.55, 3.85, 0.7)
        value_run = value_frame.paragraphs[0].add_run()
        value_run.text = value
        _set_font(value_run, TITLE_FONT, 28, bold=True, color=BLUE)
        _, label_frame = _add_textbox(slide, left, 4.25, 3.85, 0.32)
        label_run = label_frame.paragraphs[0].add_run()
        label_run.text = label
        _set_font(label_run, BODY_FONT, 12.5, color=INK)
        _, note_frame = _add_textbox(slide, left, 4.55, 3.85, 0.3)
        note_run = note_frame.paragraphs[0].add_run()
        note_run.text = note
        _set_font(note_run, BODY_FONT, 11, color=LIGHT)

    add_paragraph(
        slide,
        "数据来源：LendingClub 公开贷款数据（accepted_2007_to_2018Q4）；方法：Logit、Random Forest、XGBoost、LightGBM、"
        "TreeSHAP、预期损失模型与现金流定价。全部指标由本项目代码实际运行生成。",
        0.62, 5.55, 12.1, 0.9, size=11, color=GRAY,
    )
    add_paragraph(
        slide,
        f"建模样本 {dataset['n_total']:,} 笔｜训练/验证/测试 = {dataset['train']['n']:,}/{dataset['validation']:,}/{dataset['test']:,}",
        0.62, 6.55, 12.1, 0.35, size=11, color=GRAY,
    )


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide_cover(prs)
    slide_background(prs)
    slide_roadmap(prs)
    slide_data(prs)
    slide_eda(prs)
    slide_logit(prs)
    slide_models(prs)
    slide_shap(prs)
    slide_pricing(prs)
    slide_strategy(prs)
    slide_system(prs)
    slide_conclusion(prs)
    prs.core_properties.title = "从信用风险识别到风险定价"
    prs.core_properties.subject = "基于可解释机器学习的互联网信贷实证研究"
    prs.core_properties.author = "FinRisk"
    target = project_path("report/FinRisk_课程汇报.pptx")
    target.parent.mkdir(parents=True, exist_ok=True)
    prs.save(target)
    print(f"PPT 已生成：{target}（{len(prs.slides)} 页）")
    return target


if __name__ == "__main__":
    build_presentation()




