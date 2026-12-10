# 四川大学课程论文 LaTeX 模板

四川大学研究生/本科**课程论文（课程报告）**通用模板，排版规范改编自四川大学研究生学位论文模板
[scu_thesis_2020](https://github.com/kevinleeex/scu_thesis_2020)（GPL-3.0），
封面复用四川大学校名图片，参考文献遵循 **GB/T 7714-2015**。

## 文件结构

```
scu_course_paper_template/
├── main.tex          ← 论文主文件，只需要改这一个（封面信息 + 正文）
├── refs.bib          ← 参考文献库（BibTeX）
├── latexmkrc         ← 编译配置（强制 XeLaTeX，勿删）
├── figures/
│   ├── SCU_TITLE.png      川大彩色校名（封面用）
│   └── SCU_TITLE_BW.png   川大黑白校名（打印备用）
├── LICENSE           ← GPL 协议（沿用原学位论文模板协议，分发时请保留）
└── README.md         ← 本说明
```

## Overleaf 使用（推荐）

1. 登录 [overleaf.com](https://www.overleaf.com) → **New Project → Upload Project**，
   把整个文件夹打包成 zip 上传（或直接把文件夹拖进去）。
2. 左上角 **Menu → Compiler** 选择 **XeLaTeX**（模板已带 `latexmkrc`，通常会自动选好）。
3. 打开 `main.tex`，修改封面信息与正文，点击 **Recompile** 即可。

> Overleaf 的 TeX Live 已自带 `ctex`、`gbt7714`、Fandol 中文字体，无需任何额外配置。

## 本地编译

必须使用 **XeLaTeX**（不能用 pdfLaTeX）。含参考文献的完整编译顺序：

```bash
xelatex main
bibtex  main
xelatex main
xelatex main
```

或使用 latexmk：`latexmk -xelatex main.tex`。

- TeX Live / MacTeX：开箱即用。
- Windows + MiKTeX：按提示自动安装缺失宏包即可。
- 想用 Windows 系统自带的宋体/黑体/楷体：把 `main.tex` 第 14 行的
  `fontset=fandol` 改为 `fontset=windows`。

## 学生需要改的地方（都在 main.tex 中）

1. **封面信息填写区**（搜索“学生填写区”）：课程名称、论文题目、学院、专业、姓名、学号、任课教师、学期。
   - 本科生把 `\papertype{研究生课程论文}` 改为 `\papertype{本科课程论文}`。
   - 黑白打印把第 19 行 `\colorlogotrue` 改为 `\colorlogofalse`。
2. **中文摘要 / 英文摘要**：英文摘要如课程不要求，整段删除即可。
3. **目录**：论文较短时删除 `\tableofcontents` 前后两行。
4. **正文**：`\section{}` 一级标题、`\subsection{}` 二级、`\subsubsection{}` 三级。
5. **参考文献**：把文献条目加入 `refs.bib`，正文用 `\cite{key}` 引用。
6. 自己的图片放进 `figures/`，用
   `\includegraphics[width=0.8\textwidth]{figures/你的图片.png}` 插入。

## 常用排版示例（main.tex 中均有可编译范例）

| 内容 | 写法 / 环境 |
|---|---|
| 公式 | `equation` 环境，编号自动为“节-序号”，如 式(3-1) |
| 图片 | `figure` 环境 + `\includegraphics` |
| 表格 | `table` 环境 + 三线表 `booktabs`（`\toprule \midrule \bottomrule`） |
| 算法 | `algorithm` + `algorithmic`，输入/输出已汉化为“输入：/输出：” |
| 定理/定义/引理 | `theorem` / `definition` / `lemma` 环境 |
| 智能交叉引用 | `\cref{eq:dp}` 自动生成“式(3-1)”，`\cref{fig:demo}` → “图4-1” |
| 参考文献 | BibTeX，`gbt7714-numerical` 顺序编码制（上标 [1] 风格用 `\cite`，行内“文献[1]”风格可直接写 `文献~\cite{}`） |
| 附录 | 去掉文末 `\appendix` 两行的注释 |

## 排版规格（与川大学位论文规范保持一致）

- 页面 A4，页边距 左右 2.5 cm、上 2.75 cm、下 3 cm
- 正文小四号，1.5 倍行距，首行缩进 2 字符
- 一级标题：三号黑体居中；二级：四号黑体；三级：小四黑体
- 页眉：《课程名称》课程论文（小五号宋体），页脚居中页码
- 图表题注：小五号加粗，图/表按节编号（图 3-1、表 3-1）

## 常见问题

- **编译报错 `Fandol` 字体找不到**：说明编译器不是 XeLaTeX，请在 Overleaf Menu 中切换；本地不要用 pdfLaTeX。
- **参考文献显示 `[?]`**：需要完整跑一遍 bibtex 流程（见上），Overleaf 一般 Recompile 两次即可。
- **封面校名图片不显示**：确认 `figures/SCU_TITLE.png` 与 `main.tex` 的相对位置未被改动。
- **想加“评分/成绩”栏**：在 `\makecover` 的 tabular 中仿照“任课教师：”一行添加即可。

## 致谢与协议

- 校徽图片与排版规范来自 [kevinleeex/scu_thesis_2020](https://github.com/kevinleeex/scu_thesis_2020)，
  基于其 fork 的 *pkuthss* 与 cuiao 模板，遵循 GPL 协议；
- 本模板同样以 **GPL-3.0** 开放（见 LICENSE），仅供学习与格式参考，
  具体格式要求以任课教师/学院的规定为准。
