---
title: "ACL / ARR 投稿前一站式合规质检工具"
description: "Go `make check` 风格的 ACL/ARR 投稿前全套质检工具，只读原稿目录并串联样式红线、日志、双盲/XMP 元数据、PDF 规格、checkcites、chktex、官方 aclpubcheck、rebiber 与 arxiv_latex_cleaner。"
date: 2026-12-19
updated: 2026-12-19
type: tool
status: active
tags:
  - 论文质检
  - ACL
  - ARR
  - LaTeX
  - aclpubcheck
  - Makefile
---

# ACL / ARR 投稿前一站式合规质检工具

## 解决什么问题

将英文顶会（ACL / EMNLP / NAACL / ARR）投稿前最易触发 Desk Reject 的全套形式校验收口为类似 Go 工程的 `make check` 一键门禁：

1. **样式篡改红线**：拦截 `\textfloatsep`/`\abovecaptionskip`/`\abovedisplayskip` 等间距压缩、`\captionsetup{font=small}` 图注缩字号、负 `\vspace`、`savetrees`、`letterpaper` 以及 `amsmath` 早于 `acl.sty` 加载。
2. **编译日志清零**：核查 `main.log` 与 `main.blg` 零报错、零 LaTeX/字体/BibTeX 警告、零 `Overfull \hbox/\vbox`。
3. **双盲与 PDF/XMP 元数据防泄密**：扫描源码与主 PDF、全部插图 PDF 的 `/Author`、XMP `dc_creator`、本地路径、非匿名链接、致谢与自引破盲句式，并校验 PDF 未加密。
4. **PDF 版式与字号检验**：核验全页 A4、正文页数上限（自动定位 `Limitations` 起始页）、全 Type 1 嵌入字体、体积上限与 `\resizebox` 缩放表格最小可读字号。
5. **文本卫生 + `checkcites` + `chktex`**：扫描遗留 `TODO`/`TBD`/`PENDING` 与连续重复词，检查 0 未用/未定义引用，并用 `chktex` 捕捉语法与排版错误。
6. **官方 `aclpubcheck`（`[final]` 临时对照）+ `rebiber` + `arxiv_latex_cleaner`（`--full` 模式）**：在系统临时目录中自动切换 `[final]` 跑 `aclpubcheck` 确认 `All Clear!`，只读检查是否存在可升级为正式发表版的 arXiv 预印本，以及正文残留注释情况。

## 如何运行

在论文目录（如 `papers/ACL2027-Draft/`）中直接运行：

```bash
# 仅重新编译 PDF（日志重定向防刷屏）
make build

# 全套投稿前质检（Go `make check` 模式：含 aclpubcheck + rebiber + cleaner）
make check

# 离线秒级快速质检（改稿中途随时跑）
make check-fast

# 编译 + 全套质检一条龙
make all
```

也可以在其他论文目录直接调用脚本：

```bash
python3 tools/acl-preflight-check/check_submission.py \
  --paper-dir <论文目录> \
  --paper-type long \
  --full \
  --leak-keywords <敏感词列表>
```

## 输入、输出与安全性

- **输入**：含 `main.tex`、`main.pdf`（及 `main.aux`/`main.log`/`main.blg`/`sections/`/`figures/`）的论文目录。
- **输出**：终端逐项质检结果表；退出码 `0` 表示 0 阻断错误，退出码 `1` 表示存在需修复项。
- **原文件安全性**：严格只读原论文目录；`[final]` 编译、`aclpubcheck`、`rebiber` 与 `arxiv_latex_cleaner` 全部在系统 `TemporaryDirectory` 中执行并自动销毁，不污染仓库。

## 常见失败情况

- **`checkcites` / `chktex` 显示 `SKIPPED`**：通过 `tlmgr install chktex checkcites && tlmgr path add` 安装即可启用（本机 TinyTeX 已安装）。
- **离线环境**：改跑 `make check-fast` 或追加 `--fast`。
- **误将 `Makefile` 同步至 Overleaf**：`papers/ACL2027-Draft/.olignore` 已将 `Makefile` 加入忽略列表。
