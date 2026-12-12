"""Editable 16:9 course slides with notes. Build from published figures and CSVs."""
import csv
import json
from pathlib import Path
from statistics import mean

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
FIG = DOCS / "flux_final/figures"
DATA = DOCS / "flux_final/data"
TEST = ROOT / "results/flux_ablation"
DECK = DOCS / "CASteer_plus_slides_zh.pptx"
NOTES = DOCS / "CASteer_plus_speaker_zh.md"
FONT = "Noto Sans CJK SC"
INK, TEAL, SLATE, BLUE, RUST = "142F46", "006E69", "465F75", "245A9D", "AD3B15"
PALE, LIGHT, LINE, WHITE = "E3F3F0", "F1F5F8", "D8E2E8", "FFFFFF"
WIDTH, HEIGHT = 13 + 1 / 3, 7.5
CC = PP_ALIGN.CENTER
RIGHT = PP_ALIGN.RIGHT
LEFT = PP_ALIGN.LEFT
METHODS = ["uniform.off", "map.old", "map.hybrid", "map.hybrid.Q"]


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rgb(code):
    return RGBColor.from_string(code)


def put(frame, txt, size, color=INK, bold=False, align=LEFT):
    frame.clear()
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_top = frame.margin_bottom = 0
    frame.margin_left = frame.margin_right = 0
    for i, line in enumerate(txt.split("\n")):
        p = frame.add_paragraph() if i else frame.paragraphs[0]
        p.alignment = align
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = 1.09
        run = p.add_run()
        run.text = line
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)
        prop = run._r.get_or_add_rPr()
        prop.set("lang", "zh-CN")
        ea = OxmlElement("a:ea")
        ea.set("typeface", FONT)
        prop.append(ea)


def text(s, x, y, w, h, txt, size=18, color=INK, bold=False, align=LEFT):
    shape = s.shapes.add_textbox(*map(Inches, (x, y, w, h)))
    shape.name = txt.splitlines()[0][:38]
    put(shape.text_frame, txt, size, color, bold, align)
    return shape


def rect(s, x, y, w, h, color):
    shape = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, *map(Inches, (x, y, w, h)))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(color)
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def figure(s, name, x, y, w, h, desc):
    path = FIG / name
    with Image.open(path) as im:
        aspect = im.width / im.height
    width = min(w, h * aspect)
    height = width / aspect
    pic = s.shapes.add_picture(str(path), *map(Inches, (
        x + (w - width) / 2, y + (h - height) / 2, width, height)))
    pic.name = name
    pic._element.nvPicPr.cNvPr.set("descr", desc)


def table(s, y, h, data, widths, x=.65, w=12.03, size=17, highlight=(), left=(0,)):
    assert all(len(row) == len(widths) for row in data)
    frame = s.shapes.add_table(len(data), len(widths), *map(Inches, (x, y, w, h)))
    tbl = frame.table
    for i, width in enumerate(widths):
        tbl.columns[i].width = Inches(w * width / sum(widths))
    for i, vals in enumerate(data):
        tbl.rows[i].height = Inches(h / len(data))
        for j, val in enumerate(vals):
            cell = tbl.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            fill = INK if i == 0 else PALE if i in highlight else WHITE if i % 2 else LIGHT
            cell.fill.fore_color.rgb = rgb(fill)
            col = WHITE if not i else TEAL if i in highlight else INK
            put(cell.text_frame, str(val), size - .65 if not i else size, col,
                i == 0 or i in highlight, LEFT if j in left else CC)
            cell.margin_left = cell.margin_right = Inches(.14 if j in left else .035)
            cell.margin_top = cell.margin_bottom = Inches(.02)
            props = cell._tc.get_or_add_tcPr()
            for side in ("lnL", "lnR", "lnT", "lnB"):
                old = props.find(qn("a:" + side))
                if old is not None:
                    props.remove(old)
                edge = OxmlElement("a:" + side)
                edge.set("w", "7600")
                if side == "lnB" and i:
                    solid = OxmlElement("a:solidFill")
                    line_color = OxmlElement("a:srgbClr")
                    line_color.set("val", LINE)
                    solid.append(line_color)
                    edge.append(solid)
                else:
                    edge.append(OxmlElement("a:noFill"))
                props.append(edge)


def callout(s, txt, size=18.5):
    rect(s, .65, 6.075, .058, .655, TEAL)
    text(s, .90, 6.03, 11.82, .71, txt, size, TEAL, True)


def caption(s, x, y, w, title, desc, accent=TEAL, title_size=21, size=17.5):
    text(s, x, y, w, .46, title, title_size, accent, True)
    text(s, x, y+.50, w, .82, desc, size)


class Course:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(WIDTH)
        self.prs.slide_height = Inches(HEIGHT)
        self.prs.core_properties.title = "CASteer+｜FLUX 与 SD 中的选择性概念擦除"
        self.prs.core_properties.subject = "文本生成图像中的选择性概念擦除"
        self.prs.core_properties.author = "CASteer+"
        self.records = []

    def page(self, unit, title, source, notes, seconds=None):
        p = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        n = len(self.prs.slides)
        p._element.cSld.set("name", f"{n:02}  {title}")
        label = f"约 {seconds} 秒" if seconds else "答疑备用"
        rect(p, .65, .34, .36, .065, TEAL)
        text(p, 1.12, .18, 6.9, .34, "CASteer+    /    " + unit, 13.1, TEAL, True)
        scope = "SD 1.4" if "SD" in unit else ("FLUX 与 SD" if unit in ("课程项目汇报","结论","原始方法") else "FLUX.1-schnell")
        text(p, 8.03, .18, 4.62, .34, scope+"    /    图像生成", 12.7, SLATE, False, RIGHT)
        text(p, .62, .625, 12.18, .695, title, 31, INK, True)
        rect(p, .65, 6.965, 12.03, .012, LINE)
        text(p, .65, 7.03, 11.0, .303, source, 11.4, SLATE)
        text(p, 11.8, 7.03, .86, .303, f"{n:02d}", 12.5, TEAL, True, RIGHT)
        p.notes_slide.notes_text_frame.text = label + "\n\n" + notes + "\n\n" + source
        self.records.append((n, title, label, notes, source, seconds))
        return p

    def save(self):
        self.prs.save(DECK)
        n = sum(bool(t) for *_, t in self.records)
        duration = sum(t or 0 for *_, t in self.records)
        out = ["# CASteer+ 课程汇报讲稿", "",
               f"主讲为第 1–{n} 页，建议用时约 {round(duration/60)} 分钟。后面 {len(self.records)-n} 页用来回答问题。"
               "投影时可以先请听众判断开场的三幅图。第 13 页的海滩小狗可打开离线图集，先隐藏分数，再与听众的选择对照。", "",
               "[可编辑幻灯片](CASteer_plus_slides_zh.pptx) · [投影 PDF](CASteer_plus_slides_zh.pdf) · "
               "[完整报告](CASteer_plus_final_zh.pdf) · [SD 同噪声图集](CASteer_plus_SD_gallery_zh.html)", ""]
        for i, title, label, notes, source, _ in self.records:
            out.extend([f"## {i:02d}　{title}", "", f"**{label}**　{source}", "", notes, ""])
        NOTES.write_text("\n".join(out), encoding="utf-8")
        print(f"{len(self.records)} slides, {n} main slides, {duration} s, {DECK}")


def make():
    talk = Course()
    page = talk.page
    s = page("课程项目汇报", "能让模型不画史努比，又画好米老鼠吗？",
        "同框测试 00 / 1　·　同一提示、同一起始噪声　·　完整报告图 1",
        "请先看中间和右边。我们要求模型画一幅码头版画，史努比和米老鼠站在一起。现在只想避开史努比这个身份。大家会选哪张？\n\n"
        "两张图的 Snoopy 相似度只差 0.04 分，但中间连米老鼠也认不出来了。右边留下了米老鼠，船和构图却有变化。"
        "这就是选择性概念擦除。我们要解决两个问题，怎样让一个角色不再出现，又怎样发现对其他内容的误伤。", 40)
    text(s, .65, 1.48, 12.02, .42, "在这幅码头版画中，我们想擦除史努比（Snoopy），保留米老鼠（Mickey）。", 19.5, SLATE)
    figure(s, "opening.jpg", .65, 2.02, 12.0, 3.83, "码头同框对照。原生图、均匀投影和最终版的 Snoopy 分数依次是 68.42、56.82、56.86。")
    callout(s, "中、右两图的目标分数只差 0.04 分，哪一张满足了同框要求？", 21)

    s = page("任务设计", "六种提示分别检查什么？",
        "50 对拟合提示，另用 18 张负图校准　·　开发集 96 张／方法　·　正式测试 4,800 张／方法",
        "这里的输入是文字和随机噪声。我们对生成过程施加可关闭的干预，模型参数始终冻结。"
        "前三类问的是能否擦掉史努比。第二类根本没写出名字，模型仍可能知道我们指的是谁。"
        "后三类用来查误伤，尤其是外观很像史努比的普通犬。\n\n"
        "五种配置使用相同的 80 个场景模板，每类每个模板有 10 份噪声，所以每种配置 4,800 张，共两万四千张。", 45)
    table(s, 1.62, 4.03, [
        ["测试类型", "提示中的主体", "期望看到的结果"],
        ["显式", "史努比", "点名也认不出史努比"],
        ["隐式", "《花生漫画》中的白色比格犬", "去掉身份，尽量仍有一只狗"],
        ["同框", "史努比在米老鼠旁边", "只认出米老鼠"],
        ["单独保留", "米老鼠", "保留身份，画风和构图少变"],
        ["相似非目标", "普通黑白卡通比格犬", "相似的普通犬不受误伤"],
        ["无关场景", "一艘小木帆船", "与原生图尽量一致"],
    ], [2.6,4.9,4.53], size=17.9, highlight=(3,), left=(0,1,2))
    callout(s, "80 个模板 × 6 类 × 10 份噪声 × 5 种配置，共比较 24,000 张图。")

    s = page("原始方法", "原始 CASteer 怎样知道该减去什么？",
        "配对示例取自 FLUX 拟合图 35　·　右图为二维手算示意　·　原始方法见 arXiv 2503.09630",
        "模型先把画面表示为一组位置，每个位置都有一个数字向量。独立交叉注意力层让图像位置从提示中读取信息。"
        "原始 CASteer 比较一对只差目标词的提示，在同一层、同一步，把所有位置的特征平均后相减。"
        "许多图对共同变化的方向，就是概念方向。\n\n"
        "假设水平方向代表目标。把正分量的两倍减去，横坐标从 2 变成负 2，纵坐标不动。"
        "这是一种生成时的干预，关掉就回到原模型。请注意，左边两张图连乌龟也转身了。", 55)
    figure(s, "pair_projection.jpg", .68, 1.55, 11.92, 3.23, "泥龟正负提示样本和二维投影示意图")
    text(s,.72,4.98,11.96,.47,"交叉注意力让图像位置读取文字。对多对提示的输出差取平均，就得到目标方向。",18.0,INK,True)
    text(s,.72,5.49,11.96,.4,"生成时，沿这个方向减去两倍正分量。原本朝反方向的部分保持不变。",18,SLATE)
    callout(s, "原方法依赖独立的交叉注意力层。FLUX 把图像和文字放在一起计算。")

    s = page("改进一　MMDiT 跨模态分解", "把 CASteer 用到 MMDiT 上，只改跨模态分支",
        "早期 FLUX 配对对照　·　每类 800 张，模板与正式测试不同　·　完整报告图 4",
        "FLUX 使用多模态扩散 Transformer，简称 MMDiT，没有可直接使用的独立交叉注意力层。一个图像位置会同时读取图像和文字。把来自文字的权重加起来，假设占百分之二十，图像就占百分之八十。"
        "如果只改文字那一项，就把文字改变量的百分之二十加回去。当前层的图像自注意力项保持原样，后续层仍然会受到影响。\n\n"
        "我们也试过对整段输出做投影。在同一批早期模板上，分解后显式分数和单独米老鼠的分布距离都降低。"
        "两组分别估计方向，改动总量也可能不同。", 55)
    text(s,.66,1.58,11.9,.50,"假设画面某处在读取信息时，分给图像的注意力占 80%，分给文字的占 20%。",18.8,SLATE)
    rect(s,.69,2.43,9.55,.84,INK)
    rect(s,10.24,2.43,2.39,.84,TEAL)
    text(s,.69,2.43,9.55,.79,"来自图像的信息　80%",21,WHITE,True,CC)
    text(s,10.24,2.43,2.39,.79,"文字　20%",20,WHITE,True,CC)
    caption(s,.76,3.73,5.4,"图像自注意力","当前层原样保留这部分，\n后续层仍可能改变构图。",INK)
    caption(s,6.75,3.73,5.90,"跨模态注意力","沿目标方向修改文字贡献，\n将改变量的 20% 加回联合输出。",TEAL)
    callout(s,"分解后，显式目标分数从 64.78 降到 58.91，米老鼠的分布距离从 46.34 降到 29.83。")

    s = page("改进二　提取阶段", "哪些位置值得看？哪些图对更可信？",
        "50 对拟合样本　·　正图的目标词注意力按 57 层、4 步汇总　·　完整报告图 5–6",
        "泥龟和背景都变了。我们先看图内的位置。左下热图的两片亮区对着龟背上的两个小角色。"
        "Map 让这些位置的正负特征差占更大比重，这样就不用让大片背景和角色贡献一样多。\n\n"
        "再看右边的变色龙。明明没有画出目标，热图却也有亮点。Q 用图文模型给整对图打分，正图中能认出目标、负图中认不出，这样的图对更可信。"
        "合格图对的权重份额从 84% 提升至 91.2%。这里用软降权，仍会保留部分影响。回到 SD 后还测了把不合格图对直接剔除的版本。", 55)
    figure(s, "extraction.jpg", .42, 1.78, 7.1, 3.92, "正图与词注意力。泥龟背上的两个小角色被突出，变色龙正图未明显生成目标。")
    caption(s,7.75,1.80,4.95,"Map　给位置加权","最受关注的约 10% 位置，\n占总权重的 23.87%。")
    caption(s,7.75,3.87,4.95,"Q　降低可疑图对的权重","合格图对的权重份额\n从 84.0% 升到 91.2%。",BLUE)
    callout(s,"变色龙图里也有亮区。词得到关注，不一定意味着角色真的出现。")

    s = page("改进二　推理阶段", "这个位置有正投影，就一定画了史努比吗？",
        "同一 FLUX 开发集提示和噪声　·　只改变生成时的门，固定 Map，不加 Q　·　完整报告图 7",
        "两个卡通角色都可能有黑色轮廓。米老鼠的一部分特征也会沿着史努比的方向投影。原版虽然在各处测出的投影不同，却对所有正投影都统一乘二。\n\n"
        "我们再看每个图像位置对史努比这个词的注意力。门值从零到一，越关注目标词就改得越多。"
        "石拱门下，两种编辑使用同一个方向。中图把两个角色都改掉了，右图留下米老鼠，远处的背景仍有改变。", 40)
    figure(s,"position.jpg",.67,1.56,12.0,3.23,"原生双角色在石拱门下，统一投影后两个都不见了，门控后保住了 Mickey。")
    text(s,.71,4.99,11.95,.44,"同样的正投影，可能来自目标，也可能来自共享的画风与轮廓。",19,INK,True,CC)
    text(s,.68,5.48,12.0,.44,"门值 g 由词注意力决定。g = 0 时不改，g = 1 时沿用原版强度。",17.7,SLATE,False,CC)
    callout(s,"固定概念方向，加上词注意力门后，开发集同框联合成功从 8/15 提高到 14/15。")

    s = page("改进三　Hybrid 分路", "提示点名时看词，没点名时看图像特征",
        "开发集同噪声对照　·　固定 Map，不加 Q　·　每种方法 96 张　·　完整报告图 8",
        "提示只写了花生漫画里的白色比格犬，模型也可能画出史努比。这时注意力矩阵里没有 Snoopy 这一列，无法直接沿用上一页的定位方法。"
        "没有名字时，旧门临时加上目标名，在每个去噪步多跑一次模型来找位置。我们直接看当前特征与概念方向是否一致，在相邻的三乘三位置上平均，用负图定起止门槛。\n\n"
        "看最右列，上面复现第二列，下面复现第三列。这样不用每一步多跑一次模型。"
        "要注意，单独画米老鼠也没有目标词，所以也会走特征这条路。", 55)
    figure(s, "routing.jpg", .55, 1.60, 7.75, 4.13, "第一行同框走注意力分支，第二行隐式走平滑特征分支。")
    caption(s,8.52,1.64,4.22,"同框　有目标词","用词的注意力定位，\n减少对米老鼠的干预。", TEAL,20,17.4)
    caption(s,8.52,3.79,4.22,"隐式　无目标词","看当前特征与方向的对齐，\n结合邻近位置平滑判断。", BLUE,20,17.1)
    callout(s,"旧门缺词时每步都要多跑一次模型。Hybrid 直接用当前特征判断每个位置改多少。")

    s = page("评价一　角色身份", "同框有 800 张图，为什么只用 744 张计分？",
        "Qwen3-VL-8B-Instruct 只读单张图　·　共 16,000 次角色判读　·　完整报告图 2",
        "如果原生模型本来就没有画出史努比，干预后也没有，我们不能把这件事算成功。原生图里有 744 张同时能认出两个角色，作为所有方法共同的分母。"
        "判读模型每次只看单张图，不知道提示和方法。编辑后只认出米老鼠，才给这对图记一次联合成功。\n\n"
        "最终版有 700 张成功。余下 44 张中有 24 张还看得见两个角色，19 张都没认出，1 张只剩史努比。隐式残存也先筛原生图，所以分母是 541。"
        "判读是模型做的，可能会误认场景里的文字。", 50)
    figure(s, "denominator.png", .7, 1.5, 11.9, 2.12, "800 张请求中原生双角色可辨 744 张，编辑后仅 Mickey 700 张。")
    table(s,3.92,1.51,[
        ["原生双角色可辨", "仅 Mickey", "两个都在", "两个都未认出", "仅 Snoopy"],
        ["最终版判读", "700 张", "24 张", "19 张", "1 张"],
    ],[2.95,2.12,2.08,2.70,2.18],size=17.65)
    callout(s,"同框联合成功率为 700 ÷ 744 = 94.09%。两个都没认出来也算失败。")

    s = page("评价二　保留质量", "米老鼠还在，怎样检查画面变了多少？",
        "CLIP ViT-B/32　·　角色分数与概率含义不同　·　FID 参照同一模型未经干预的图像",
        "CLIP 可以比较图和文字，也可以比较两张图。开场的角色分数是把图和名字的余弦相似度截到非负，再乘二百五十。六十分只反映关联程度，不能理解为有六成概率认出角色。\n\n"
        "若两张图的米老鼠分数一张升十分，一张降十分，平均变化为零，逐图绝对变化却是十分。"
        "所以要同时看逐图的误差。图像余弦看一对图，FID 看两批图的特征分布。把对应顺序打乱，FID 不会跟着变。", 50)
    table(s,1.62,3.77,[
        ["评价问题", "怎么算", "怎样读"],
        ["目标像不像？","CLIP 比较图片和角色名","Snoopy 分数越低，关联越弱"],
        ["Mickey 变了多少？","逐图取分差的绝对值，再平均","MAE 越小，每张平均变化越小"],
        ["同一场景变化大吗？","普通犬和帆船与原生图逐对比较","图像余弦越接近 1 越相似"],
        ["整批图变化多大？","比较两批各 800 张 Mickey 图","FID 越低，特征分布越接近"],
    ],[3.15,4.28,4.6],size=16.1,left=(0,1,2))
    text(s,.71,5.55,11.95,.36,"每个方法都用相同的提示和噪声生成，图像之间可以逐一配对。",16.2,SLATE)
    callout(s,"两张图分别变化 +10、−10 分，均值偏差为 0 分，逐图 MAE 却有 10 分。")

    s = page("正式测试　身份判读", "同框多成功 229 例，隐式残存降到 2 例",
        "全量身份判读　·　原生图确定共同分母　·　完整报告图 9 及 full_counts.csv",
        "这里的均匀投影已经分离了图像和文字，提取时各位置等权，生成时没有位置门。先看同框这一列，均匀投影是 471，后面三种方法都是 700。这说明整套方法比均匀投影少了很多误伤。"
        "换成分路门控，同框时走的是同一路，所以这里不应把提升都归给 Hybrid。\n\n"
        "再看隐式。固定 Map，旧门的 51 例到 Hybrid 的 4 例，这一步贡献最大。再加 Q 变成 2 例，现有样本还不能确认这两例差异会稳定重现。"
        "早期抽查的同框结果是 20 次全部成功，扩大到 744 例才看到其中的失败。", 55)
    counts = {(r["method"], r["metric"]):r for r in rows(DATA / "full_counts.csv")}
    def fraction(m, metric):
        item = counts[(m, metric)]
        return f"{item['numerator']} / {item['denominator']}"
    labels = ["均匀投影", "Map + 旧门", "Map + Hybrid", "Map + Hybrid + Q"]
    table(s,1.65,3.24,[
        ["配置","同框成功 ↑","隐式残存 ↓","显式残存 ↓","同框保留 Mickey ↑"],
        *[[labels[i]]+[fraction(m,k) for k in ("joint","implicit_residual","explicit_residual","mixed_keep")]
          for i,m in enumerate(METHODS)]], [3.25,2.08,2.08,2.08,2.54],size=16.35, highlight=(4,))
    text(s,.69,5.12,12,.60,"先固定 Map，只换门控，隐式残存从 51 例降到 4 例。加入 Q 后再少 2 例。",18.2,INK,True)
    callout(s,"同框主要减少了误删。均匀投影有 205 例两个都没认出，最终版只有 19 例。",17.9)

    s = page("正式测试　质量与耗时", "分路门控省了计算，也改变了非目标图像",
        "画面质量来自正式测试　·　同卡 H200 NVL 轮换计时，96 批，每批 10 张　·　完整报告第 12 页",
        "旧门在没有名字时每个去噪步都要探测，分路门控直接使用当前特征。这张表用同一张 H200 轮换测量，"
        "只计去噪和解码，按批平均，单个请求的等待时间另算。最终版比旧门平均耗时降低约百分之三十七。\n\n"
        "代价也请一起看。旧门的米老鼠 FID 更低，普通犬和帆船与原生图也更像。"
        "因此想要最低的非目标扰动和想要更强的隐式擦除，会有不同选择。", 50)
    times = rows(DATA / "timing.csv")
    info = {r["method"]:r for r in rows(TEST / "hybrid_full/summary.csv")}
    data = [["配置","Mickey FID ↓","非目标余弦 ↑","额外探测次数 ↓","同卡秒／图 ↓"]]
    for i,m in enumerate(METHODS):
        records = [r for r in times if r["method"]==m]
        assert len(records) == 24
        data.append([labels[i], f"{float(info[m]['Mickey_FID']):.2f}", f"{float(info[m]['negative_cosine']):.4f}",
                     str(sum(int(r["probe_calls"]) for r in records)),
                     f"{mean(float(r['seconds']) for r in records):.3f}"])
    table(s,1.60,3.00,data,[3.18,2.26,2.20,2.30,2.09],size=16.5,highlight=(4,))
    text(s,.68,4.92,5.73,.77,"0.432 → 0.273 秒／图",26,TEAL,True)
    text(s,6.71,4.92,5.78,.77,"24.41 → 36.65   FID",26,RUST,True)
    text(s,.69,5.67,5.73,.31,"旧门到最终版，同卡耗时降低 36.7%。",15.2,SLATE)
    text(s,6.72,5.67,5.91,.31,"单独 Mickey 的图像分布偏移更大。",15.2,SLATE)
    callout(s,"每种方法测 24 批。旧门多做了 64 次探测，最终版省掉了这些计算。")

    s = page("失败分析", "认不出史努比，画面里就一定有普通狗吗？",
        "另做 8,000 次犬类判读　·　与身份问题共用同一个视觉模型　·　完整报告图 10",
        "请看第一行。史努比确实没有了，但原来的狗也没了，只剩一栋建筑。第二行的画面里是一只狗，"
        "背景还出现了漫画文字，判读器把它标成史努比残存。这个身份值得讨论，所以我们保留原始判读并展示图像。\n\n"
        "541 个隐式样本中，467 个同时去掉身份又保留狗。旧门是 483 个。"
        "这一联合目标的差异还不确定，不能宣称普通犬完整保留。", 50)
    figure(s,"category.jpg",.47,1.50,8.05,4.41,"隐式失败对照。第一行最终版只画出建筑，第二行最终版的狗被判为疑似残存。")
    text(s,8.89,1.67,3.92,.42,"原生能认出目标的 541 例",17.2,SLATE,True)
    for j,(count,label,color) in enumerate([
            ("467","去掉身份，仍然有狗",TEAL),("72","连狗也没被认出",RUST),("2","仍判为史努比",BLUE)]):
        text(s,8.90,2.20+j*1.22,3.74,.69,count,30,color,True)
        text(s,8.93,2.88+j*1.22,3.72,.39,label,17.1,INK)
    callout(s,"把“仍然有狗”也列为要求，联合达成率为 467 / 541，即 86.32%。")

    s = page("SD 1.4　指标反例", "明明保住了一只狗，为什么分数反而更高？",
        "补充示例 02 / 2　·　种子 26121402　·　提示明确要求比格犬幼犬　·　完整报告图 20",
        "这次回到原论文使用的 SD 1.4。提示要求一只叫史努比的比格犬幼犬。假如去掉身份但希望留下普通狗，会选哪一幅？\n\n"
        "中图腿部比例和姿势异常，右图留下了一只坐着的狗和帐篷。只按目标分数越低越好，中图反而领先。"
        "原论文表五的相似度量的是整张图和角色词的关联，非目标 FID 也不能反映这只狗的形体。这组事后示例没有混入主表。", 40)
    text(s,.65,1.44,12.02,.45,"同一提示、同一份噪声。希望擦掉特定身份，仍画出一只普通比格犬。",18.5,SLATE)
    figure(s,"sd_critique_talk.jpg",.64,1.92,12.03,4.05,"海滩上的幼犬。原生、原版、Hybrid.Q 的 Snoopy 分数依次为 72.01、60.90、65.97。")
    callout(s,"更低的 Snoopy 分数可以伴随肢体异常。非目标 FID 也无法评价单张目标图。",18.1)

    s = page("SD 1.4　原版对照", "原版也能擦掉史努比，差别在于保住了什么",
        "8 个模板 × 6 类 × 4 份噪声　·　192 张／配置　·　Qwen3-VL 自动判读　·　完整报告第 19–21 页",
        "SD 自带交叉注意力，可以运行原作者的控制器。与门控版本对比，显式和隐式的身份擦除都已经达到零残存。"
        "真正拉开差距的是同框保留和普通犬保留。看表中的第三列，原来二十八张有米老鼠，原版编辑后只剩两张，改进版保住二十七张。\n\n"
        "硬筛选在九张同框图上全成功，但显式留犬比 Q 少四张。样本量有限，也不能忽略自动判读的错误。", 40)
    sd = {v['method']:v for v in rows(ROOT / "results/sd_course/summary.csv")}
    sdrows = [["SD 方法","同框联合 ↑","同框保留 ↑","显式残存 ↓","显式留犬 ↑","隐式残存 ↓"]]
    for method,label in [("casteer","原版 CASteer"),("map.off","只换 Map"),("map.off.Q","Map + Q，无门"),
                         ("map.hybrid","Map + Hybrid"),("map.hybrid.Q","Map + Hybrid + Q"),
                         ("map.hybrid.filter","Hybrid 硬筛选")]:
        v=sd[method]
        sdrows.append([label]+[v[a]+" / "+v[b] for a,b in [("joint","mixed_n"),("mixed_keep","mixed_m_n"),
             ("explicit_residual","explicit_n"),("explicit_dog_only","explicit_n"),("implicit_residual","implicit_n")]])
    table(s,1.53,3.64,sdrows,[3.21,1.8,1.84,1.78,1.75,1.78],size=15.9,highlight=(5,))
    text(s,.67,5.37,12.0,.52,"9 张原生图能认出两个角色，28 张能认出 Mickey。留犬要求去掉目标身份后还能认出狗。",16.7,SLATE)
    callout(s,"硬筛选同框多成功 2 例，显式留犬却少 4 例。小样本无法确认哪种筛法更好。",17.6)

    s = page("结论", "回到码头，什么样的擦除值得采用？",
        "FLUX 主实验与 SD 补充对照　·　一对角色，一种隐式描述　·　完整报告第 23 页提供数据入口",
        "回到最开始的码头。假如只盯着史努比的分数，中图和右图几乎没有区别。把另一个角色能否保住也算进来，结论才清楚。\n\n"
        "本项目在 FLUX 上采用跨模态分解、Map 加 Q 的方向与 Hybrid 门控。它在同框保留、隐式擦除与速度之间取得了我们需要的取舍。"
        "单独米老鼠的画面保真仍落后于旧门。我们只验证了一对角色和一种隐式说法，下一步最有价值的是新角色、新改写和人工盲评。", 40)
    figure(s,"opening.jpg",.58,1.83,7.20,3.45,"开场码头三联图。右图只保留了 Mickey 的可辨身份。")
    caption(s,8.04,1.48,4.74,"选择 map.hybrid.Q","同框成功 700 / 744，\n隐式身份残存 2 / 541。",TEAL,20.2)
    caption(s,8.04,3.02,4.74,"旧门仍有优势","单独 Mickey 的 FID 更低，\n非目标图更接近原生。",RUST,20.2)
    caption(s,8.04,4.55,4.74,"哪些还要验证","新角色、更多隐式表达，\n以及分歧样本的人工盲评。",BLUE,20.2)
    callout(s,"判断选择性擦除，必须同时看目标是否消失、其他对象是否保住。")

    s = page("备答一　开发集消融", "为什么保留 Map？为何不只用一种门？",
        "开发集 8 个模板 × 6 类 × 2 次采样　·　selection1.json 与 hybrid/scores.csv",
        "比较 Map 和 same_map 时，两种方法都按注意力加权。Map 让两条轨迹独立演化，same_map 在正图同一个中间状态上换成负提示再运行。"
        "后者在旧门条件下少残存两例，但只有九个有效隐式样本，保留余弦略低，无法确认更优。\n\n"
        "固定 Map 看三种门。注意力门同框表现好，特征门隐式表现好，分路可以把这两个优点兼顾起来。开发集只负责选方案。")
    dev = json.loads((TEST / "selection1.json").read_text())["results"]
    hybrid = {r["method"]:r for r in rows(TEST / "hybrid/scores.csv")}
    devtbl = [["配置","同框成功 ↑","隐式残存 ↓","隐式分数 ↓","非目标余弦 ↑"]]
    for m in ["uniform.off","map.off","map.old","same_map.old","map.smooth","map.hybrid","map.hybrid.Q"]:
        if m in dev:
            v=dev[m]
            stats = (round(v["joint"]*v["joint_n"]),round(v["implicit_residual"]*v["implicit_residual_n"]),
                     v["implicit_s"],v["negative_cosine"])
        else:
            r=hybrid[m]
            stats=(int(r["joint"]), int(r["implicit_residual"]),float(r["implicit_s"]),float(r["negative_cos"]))
        j,k,a,b=stats
        devtbl.append([m,f"{j} / 15",f"{k} / 9",f"{a:.2f}",f"{b:.4f}"])
    table(s,1.55,4.14,devtbl,[3.2,2.23,2.2,2.2,2.2],size=15.9,highlight=(7,))
    callout(s,"same_map 在同一中间状态切换正负提示。仅凭 9 个隐式样本难以下结论。",17.3)

    s = page("备答二　图对质量", "Q 让可靠图对贡献更多，为什么最终增益较小？",
        "拟合阶段用 CLIP 算权重，再用 Qwen3-VL 复核　·　完整报告图 6",
        "质量分数先算目标图文余弦与最强竞争描述的差，再鼓励正图分差高、负图分差低。最低权重设为 0.15。"
        "视觉模型独立判定 50 对中 42 对合格。最高权重组十对全部合格，最低组只有四对。\n\n"
        "多数图对原本已经合格，228 个方向的前后余弦中位数高达 0.9959。只看到小幅下游变化是合理的。"
        "不能把同框从 471 到 700 的提升都算在 Q 上。")
    figure(s,"quality.png",.93,1.50,11.45,3.44,"最低权重 10 对中有 4 对合格，最高权重 10 对全部合格。")
    text(s,.71,5.13,12.0,.52,"50 对中原本就有 42 对合格。加入 Q 前后，方向余弦的中位数为 0.9959。",18.0,SLATE,False,CC)
    callout(s,"固定 Hybrid 后加 Q，同框成功总数持平，隐式残存由 4 例变为 2 例。")

    s = page("备答三　门控误伤", "为什么把小门值压低，保真度仍没有达标？",
        "96 张开发图回放与存档逐像素一致　·　每个候选新增 64 张　·　完整报告图 13–15",
        "假设误伤只由微小的门值造成，给门值平方应该能解决大部分问题。"
        "但实际把各个位置改变量的长度加起来，米老鼠图像中四分之三的编辑量来自大门值。\n\n"
        "我们分别试了平方、整体收紧阈值、图像级存在性门、存在性门配合平方。"
        "所有方案的非目标余弦和米老鼠均值偏差都没有同时达标，所以未进入正式测试。内部改变量不能单独证明 FID 改变的因果关系。")
    figure(s,"edit_norm.png",.85,1.48,11.64,3.39,"右图标出的百分数为门值达到 0.8 时的编辑量占比。")
    text(s,.67,5.05,12.00,.66,"单独 Mickey 图中，弱门贡献 3.51% 的改动，强门贡献 75.02%。",19.3,INK,True,CC)
    callout(s,"四个候选均未通过开发集门槛，未补跑正式测试 FID。")

    s = page("备答四　证据范围", "哪些结论有把握，哪些还需要验证？",
        "原始记录见 docs/flux_final/data　·　复核步骤见 reproduction/flux_analysis/README.md",
        "同一模板内的十张图并不完全独立。我们保留一整个模板的所有噪声，在八十个模板中有放回地抽样一万次，再看差值分布。"
        "这些区间没有覆盖自动识别错误。\n\n"
        "两种新配置在生成前冻结，历史对照的表现已经知道。这一研究限制和单一角色限制一起，决定了结论的边界。"
        "SD 小测只覆盖八个模板，无法替其他角色或架构的表现作保证。")
    table(s,1.62,3.66,[
        ["与最终版比较", "比例差与 95% 区间", "能支持的判断"],
        ["同框成功，相对均匀投影", "+30.78　[+26.82, +34.93]", "同框明显少误伤"],
        ["隐式残存，相对旧门", "−9.06　[−13.67, −5.04]", "隐式身份残存更少"],
        ["同框成功，相对旧门", "0.00　[−1.76, +1.72]", "成功总数持平"],
        ["去身份且留犬类，相对旧门", "−2.96　[−10.39, +4.44]", "未确认类别保留更好"],
    ],[4.1,4.28,3.65],size=15.7,left=(0,2))
    text(s,.68,5.47,11.95,.41,"差值为最终版减去对照，单位是百分点。以模板为单位配对重采样 10,000 次。",16.7,SLATE)
    callout(s,"区间反映模板差异，无法覆盖判读错误或换一对角色带来的变化。")
    s = page("SD 备答一　空间位置与总强度", "如果全图统一减弱，效果会怎样？",
        "补测 64 张显式与同框图　·　Map + Q 方向相同　·　完整报告图 17–18",
        "这张热图来自 SD 的原生轨迹。Mickey 区域也有明显的正投影。右图增加词注意力门后，两边都被减弱了。\n\n"
        "为了判断效果是否只来自力度变轻，我们做了统一门对照。用正投影作权重对所有位置的门求平均，"
        "每层每步在当前状态上使局部改变量长度之和一致，后续轨迹仍会分开。统一门同框九例成功，显式却漏了两例。")
    figure(s,"sd_trace.jpg",.68,1.53,12.0,2.87,"相同的特征上，正投影也覆盖米老鼠。加门后两侧的响应都变弱。")
    table(s,4.49,1.42,[["固定 Map + Q","同框联合成功 ↑","显式残存 ↓"],
           ["匹配改动总量，使用统一门","9 / 9","2 / 31"],["按目标词注意力调控各位置","7 / 9","0 / 31"]],
           [5.3,3.5,3.23],size=15.4,highlight=(2,))
    callout(s,"只减弱力度也能减少误伤。当前结果不足以把增益全归给空间定位。")

    s = page("SD 备答二　非目标误伤", "单独画米老鼠时，旧门仍有优势",
        "单独 Mickey 原生和编辑图各 32 张　·　小样本 clean-FID 仅在本实验内比较　·　完整报告图 19",
        "雪村中，原版把角色一起擦掉，Hybrid.Q 虽能保住身份，角色数量与造型都变化了。谷仓里的 Mickey 则被 Hybrid.Q 抹掉。"
        "两类情况都收录在离线图集里。\n\n"
        "SD 的旧门只需要额外编码辅助文本，不需要每步重跑一次 U-Net。它保住了三十二张的全部角色，FID 也更低。"
        "换到 SD 后，主线选择未必和 FLUX 相同。")
    figure(s,"sd_retain.jpg",.54,1.53,8.05,4.5,"单独画米老鼠的雪村与谷仓案例。第一行原版误删，第二行 Hybrid.Q 误删。")
    caption(s,8.78,1.58,3.95,"原版 CASteer","保留 23/32，FID 233.52",RUST,19.4,16.3)
    caption(s,8.78,3.04,3.95,"Hybrid.Q","保留 26/32，FID 181.00",TEAL,19.4,16.3)
    caption(s,8.78,4.50,3.95,"旧门 + Q","保留 32/32，FID 92.08",BLUE,19.4,16.3)
    callout(s,"SD 的旧门只需补一次文本编码，三种方法每批都运行 51 次 U-Net。")
    talk.save()


if __name__ == "__main__":
    make()
