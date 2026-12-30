#!/usr/bin/env python3
"""ACL / ARR 投稿前全套自动化质检工具（Go `make check` 风格，只读原稿目录）。"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None  # type: ignore[assignment]


A4_W, A4_H = 595.28, 841.89
PAGE_LIMITS = {"long": 8, "short": 4, "demo": 6, "other": 999}
TINYTEX_BIN = Path.home() / "Library/TinyTeX/bin/universal-darwin"


def find_bin(name: str) -> Optional[str]:
    hit = shutil.which(name)
    if hit:
        return hit
    for folder in (Path.home() / ".local/bin", TINYTEX_BIN):
        cand = folder / name
        if cand.exists():
            return str(cand)
    return None


def strip_tex_comments(line: str) -> str:
    return re.sub(r"(?<!\\)%.*$", "", line)


def ignore_root_build_artifacts(paper_dir: Path):
    def _ignore(directory: str, names: List[str]) -> List[str]:
        if Path(directory).resolve() == paper_dir:
            return [
                n for n in names
                if n.endswith((".aux", ".bbl", ".blg", ".log", ".out", ".pdf", ".fls", ".fdb_latexmk", ".synctex.gz"))
            ]
        return []
    return _ignore


def check_style_redlines(paper_dir: Path, main_tex: Path) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    main_src = main_tex.read_text(encoding="utf-8", errors="replace")
    main_clean = "\n".join(strip_tex_comments(l) for l in main_src.splitlines())

    if not re.search(r"\\usepackage\[[^\]]*\breview\b[^\]]*\]\{acl\}", main_clean):
        errors.append("main.tex 未检测到 \\usepackage[review]{acl}（匿名送审模式）")

    acl_pos = main_clean.find("{acl}")
    ams_pos = main_clean.find("{amsmath}")
    if acl_pos != -1 and ams_pos != -1 and ams_pos < acl_pos:
        errors.append("amsmath 在 acl.sty 之前加载，可能导致公式前段落审稿行号缺失")

    if re.search(r"\bletterpaper\b", main_clean):
        errors.append("检测到 letterpaper，ACL/ARR 强制要求 A4 纸张")

    if re.search(r"\\usepackage(\[[^\]]*\])?\{savetrees\}", main_clean):
        errors.append("检测到禁止宏包 savetrees")

    spacing_pats = [
        (r"\\setlength\{\\(dbl)?(text)?floatsep\}", "修改浮动体间距 \\textfloatsep/\\floatsep"),
        (r"\\setlength\{\\intextsep\}", "修改行内浮动间距 \\intextsep"),
        (r"\\setlength\{\\(above|below)captionskip\}", "修改图注上下间距"),
        (r"\\setlength\{\\(above|below)display(short)?skip\}", "修改公式上下间距"),
        (r"\\(linespread|renewcommand\{\\baselinestretch\})", "修改正文行距"),
        (r"\\captionsetup\{[^}]*font\s*=\s*(small|footnotesize|scriptsize|tiny)\b", "图注字号被缩小至 10pt 以下"),
    ]
    for pat, desc in spacing_pats:
        if re.search(pat, main_clean):
            errors.append(f"main.tex 触发样式压缩红线：{desc}")

    tex_files = [main_tex] + sorted((paper_dir / "sections").glob("*.tex"))
    for tf in tex_files:
        for lineno, raw in enumerate(tf.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            line = strip_tex_comments(raw)
            if re.search(r"\\vspace\*?\{\s*-", line):
                errors.append(f"{tf.relative_to(paper_dir)}:{lineno} 存在负 \\vspace 压缩间距")
            if re.search(r"\([^)]*\\cite[p]?\{", line):
                warnings.append(f"{tf.relative_to(paper_dir)}:{lineno} 疑似括号内嵌套 \\cite/\\citep（可能出现双括号）")
            if re.search(r"\\renewcommand\{\\arraystretch\}\{0\.[0-7]\d*\}", line):
                warnings.append(f"{tf.relative_to(paper_dir)}:{lineno} 表格 arraystretch < 0.80，行距过紧")

    return errors, warnings


def check_compile_logs(paper_dir: Path, main_stem: str) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    log_path = paper_dir / f"{main_stem}.log"
    if not log_path.exists():
        warnings.append(f"未找到编译日志 {log_path.name}，请先运行 make build")
    else:
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("! ") or "Fatal error" in line:
                errors.append(f"{log_path.name}: {line.strip()}")
            elif any(k in line for k in ("Rerun to get", "Label(s) may have changed", "Line number reference failed", "Package lineno Warning")):
                errors.append(f"{log_path.name}（未收敛/行号错位风险）: {line.strip()}")
            elif any(k in line for k in ("LaTeX Warning:", "LaTeX Font Warning:", "Package natbib Warning:", "Overfull \\hbox", "Overfull \\vbox")):
                warnings.append(f"{log_path.name}: {line.strip()}")

    blg_path = paper_dir / f"{main_stem}.blg"
    if blg_path.exists():
        for line in blg_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "warning--" in line.lower() or "error message" in line.lower():
                warnings.append(f"{blg_path.name}: {line.strip()}")

    return errors, warnings


def check_anonymity(paper_dir: Path, main_tex: Path, main_pdf: Path, extra_keywords: List[str]) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    leak_pats = [
        (r"/Users/|[A-Za-z]:\\\\", "疑似本地绝对路径"),
        (r"github\.com|gitlab\.com|huggingface\.co", "非匿名代码/模型仓库链接"),
        (r"mailto:", "邮箱链接"),
        (r"\\thanks\{", "疑似 \\thanks 脚注"),
        (r"\\section\*?\{[^}]*Acknowledg", "匿名稿含致谢章节"),
        (r"\bour (previous|prior|earlier) (work|paper|study)\b", "可能暴露身份的自引句式"),
    ]
    for kw in extra_keywords:
        leak_pats.append((re.escape(kw), f"敏感关键词 {kw!r}"))

    tex_files = [main_tex] + sorted((paper_dir / "sections").glob("*.tex"))
    for tf in tex_files:
        for lineno, raw in enumerate(tf.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            line = strip_tex_comments(raw)
            for pat, desc in leak_pats:
                if re.search(pat, line, re.IGNORECASE):
                    errors.append(f"匿名检查命中（{desc}）: {tf.relative_to(paper_dir)}:{lineno}")

    if PdfReader is not None and main_pdf.exists():
        pdfs = [main_pdf]
        fig_dir = paper_dir / "figures"
        if fig_dir.exists():
            pdfs.extend(sorted(fig_dir.glob("*.pdf")))
        for pdf_file in pdfs:
            reader = PdfReader(str(pdf_file))
            if reader.is_encrypted:
                errors.append(f"{pdf_file.name} 已加密（投稿 PDF 禁止加密）")
            meta = reader.metadata or {}
            fields = ("/Author", "/Subject", "/Keywords") if pdf_file == main_pdf else ("/Author",)
            for field in fields:
                val = str(meta.get(field, "") or "").strip()
                if val:
                    errors.append(f"{pdf_file.name} 元数据 {field} 非空: {val!r}")
            xmp = reader.xmp_metadata
            xmp_blob = str(getattr(xmp, "dc_creator", "") or "") if xmp is not None else ""
            if xmp_blob.strip():
                errors.append(f"{pdf_file.name} XMP dc_creator 非空: {xmp_blob!r}")
            for kw in extra_keywords:
                if any(kw.lower() in str(v).lower() for v in meta.values()) or kw.lower() in xmp_blob.lower():
                    errors.append(f"{pdf_file.name} 元数据包含敏感词 {kw!r}")

    return errors, warnings


def _strip_latex_syntax_for_punctuation(line: str, in_title_exempt: bool = False) -> str:
    """Strip LaTeX commands, math, verbatim quotes, and code spans before punctuation redline checks."""
    s = line
    if in_title_exempt and "\\title{" in s:
        s = re.sub(r"\\title\{[^}]*\}", "", s)
    # Remove verbatim quoted prompt bodies like \emph{``...''}
    s = re.sub(r"\\emph\{``.*?''\}", "", s)
    # Remove command arguments that legitimately contain :, /, ;
    s = re.sub(
        r"\\(?:label|ref|eqref|autoref|cref|cite[a-z]*|url|href|includegraphics|input|bibliography|documentclass|usepackage)\s*(?:\[[^\]]*\])?\s*\{[^}]*\}",
        "",
        s,
    )
    s = re.sub(r"@\{[^}]*\}", "", s)
    s = re.sub(r"\\begin\{tabular\}\{[^}]*\}", "", s)
    s = re.sub(r"https?://\S+", "", s)
    # Remove inline math $...$
    s = re.sub(r"\$[^$]*\$", "", s)
    # Remove \texttt{...} spans that are HF repo IDs (org/model), JSON, or BibTeX keys like (lyrio:2004),
    # while leaving plain prose tokens like \texttt{Ours w/o Critic} visible to checks.
    def _clean_texttt(m: re.Match) -> str:
        inner = m.group(1)
        if re.search(r"^(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|\([a-z0-9_-]+:\d{4}\)|\{.*\"[^\"]+\":.*)$", inner):
            return ""
        return inner
    s = re.sub(r"\\texttt\{([^{}]*)\}", _clean_texttt, s)
    return s


def check_prose_hygiene(
    paper_dir: Path,
    main_tex: Path,
    allow_title_colon: bool = False,
) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    tex_files = [main_tex] + sorted((paper_dir / "sections").glob("*.tex"))
    for tf in tex_files:
        rel = tf.relative_to(paper_dir)
        in_abstract = False
        in_tabular = False
        for lineno, raw in enumerate(tf.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            line = strip_tex_comments(raw)
            if "\\begin{abstract}" in line:
                in_abstract = True
            if "\\begin{tabular}" in line:
                in_tabular = True
            if in_abstract and re.search(r"\\(?:ref|eqref|autoref|cref)\{", line):
                errors.append(f"摘要含前向交叉引用 (P0 #1): {rel}:{lineno}")
            if "\\end{abstract}" in line:
                in_abstract = False

            for m in re.finditer(r"\b(TODO|TBD|FIXME|XXX|PENDING)\b", line, re.IGNORECASE):
                errors.append(f"遗留占位符 {m.group(0)!r}: {rel}:{lineno}")

            if "\\begin{tabular}" not in line:
                for m in re.finditer(r"\b([A-Za-z]{2,})\s+\1\b", line, re.IGNORECASE):
                    warnings.append(f"疑似连续重复词 {m.group(0)!r}: {rel}:{lineno}")
                cleaned = _strip_latex_syntax_for_punctuation(line, in_title_exempt=allow_title_colon)
                if "---" in cleaned or "—" in cleaned:
                    errors.append(f"正文含破折号 (P0 #3): {rel}:{lineno}")
                if ":" in cleaned:
                    errors.append(f"正文/标题/图注含冒号 (P0 #3): {rel}:{lineno}")
                if ";" in cleaned:
                    errors.append(f"正文/图注含分号 (P0 #3): {rel}:{lineno}")
                if "/" in cleaned:
                    errors.append(f"正文/表格含斜杠 (P0 #3): {rel}:{lineno}")
                if re.search(r"\bw/o\b", line, re.IGNORECASE):
                    errors.append(f"含非规范缩写 w/o (P0 #3/#4): {rel}:{lineno}")
                if (
                    not in_tabular
                    and "\\textbf{" in line
                    and not any(tok in line for tok in ("\\caption{", "\\item \\textbf{", "\\paragraph{", "\\section", "\\subsection"))
                ):
                    warnings.append(f"普通段落含行内加粗 (P1 #3): {rel}:{lineno}")

            if "\\end{tabular}" in line:
                in_tabular = False

    return errors, warnings


def check_pdf_specs(main_pdf: Path, paper_type: str) -> Tuple[List[str], List[str], Dict[str, object]]:
    errors: List[str] = []
    warnings: List[str] = []
    info: Dict[str, object] = {}

    if not main_pdf.exists():
        errors.append(f"未找到编译产物 {main_pdf}")
        return errors, warnings, info
    if PdfReader is None:
        warnings.append("当前 Python 环境未安装 pypdf，跳过 PDF 深度检查")
        return errors, warnings, info

    size_mb = main_pdf.stat().st_size / (1024 * 1024)
    info["size_mb"] = round(size_mb, 2)
    if size_mb > 50:
        errors.append(f"PDF 体积 {size_mb:.2f} MB 超过 50 MB 上限")

    reader = PdfReader(str(main_pdf))
    info["total_pages"] = len(reader.pages)
    info["pdf_version"] = reader.pdf_header

    non_a4 = []
    lim_page = None
    unembedded_fonts = []
    type3_fonts = []
    min_table_pt = 999.0
    min_table_page = None

    for idx, page in enumerate(reader.pages, 1):
        w, h = float(page.mediabox.width), float(page.mediabox.height)
        if abs(w - A4_W) > 3.0 or abs(h - A4_H) > 3.0:
            non_a4.append((idx, round(w, 1), round(h, 1)))

        text = page.extract_text() or ""
        page_lines = [l.strip() for l in text.splitlines() if l.strip()]
        max_main = 8 if paper_type == "long" else (4 if paper_type == "short" else 99)
        if lim_page is None:
            for li, ln in enumerate(page_lines):
                if ln.startswith("Limitations"):
                    lim_page = idx
                    preceding = [x for x in page_lines[:li] if not re.fullmatch(r"\d+", x)]
                    if preceding and idx > max_main:
                        errors.append(
                            f"正文溢出至第 {idx} 页（Limitations 之前仍有 {len(preceding)} 行正文，超 {max_main} 页硬限）"
                        )
                    break

        res = page.get("/Resources")
        if res and "/Font" in res:
            for fobj in res["/Font"].get_object().values():
                f = fobj.get_object()
                bf = str(f.get("/BaseFont", ""))
                st = str(f.get("/Subtype", ""))
                if st == "/Type3":
                    type3_fonts.append(bf)
                fd = f.get("/FontDescriptor")
                if st != "/Type3" and fd:
                    fdo = fd.get_object()
                    if not any(k in fdo for k in ("/FontFile", "/FontFile2", "/FontFile3")):
                        unembedded_fonts.append(bf)

        def visitor(t: str, cm, tm, font_dict, font_size: float) -> None:
            nonlocal min_table_pt, min_table_page
            s = t.strip()
            if len(s) < 4 or not font_dict:
                return
            bf = str(font_dict.get("/BaseFont", ""))
            if "NimbusRomNo9L" not in bf:
                return
            if abs(abs(cm[3]) - 1.0) < 1e-3:
                return
            eff = font_size * abs(tm[3]) * abs(cm[3])
            if 1.0 < eff < min_table_pt:
                min_table_pt = eff
                min_table_page = idx

        page.extract_text(visitor_text=visitor)

    if non_a4:
        errors.append(f"存在非 A4 页面: {non_a4[:3]}")

    if lim_page is None:
        errors.append("未检测到独立 Limitations 章节（ARR/ACL 强制必备）")
    else:
        main_pages = lim_page - 1
        info["main_pages"] = main_pages
        info["limitations_page"] = lim_page
        limit = PAGE_LIMITS[paper_type]
        if main_pages > limit:
            errors.append(f"正文页数 {main_pages} 页超过 {paper_type} 上限 {limit} 页（Limitations 始于第 {lim_page} 页）")

    if type3_fonts:
        errors.append(f"检测到 Type 3 位图字体: {sorted(set(type3_fonts))}")
    if unembedded_fonts:
        errors.append(f"检测到未嵌入字体: {sorted(set(unembedded_fonts))}")

    if min_table_pt < 999.0:
        info["min_scaled_table_pt"] = round(min_table_pt, 2)
        if min_table_pt < 6.5:
            errors.append(f"第 {min_table_page} 页缩放表格字号缩至 {min_table_pt:.2f}pt（过小，存在拒稿风险）")
        elif min_table_pt < 7.5:
            warnings.append(f"第 {min_table_page} 页缩放表格字号最小为 {min_table_pt:.2f}pt，建议检查可读性")

    return errors, warnings, info


def run_checkcites(paper_dir: Path, main_stem: str) -> Tuple[List[str], List[str], str]:
    errors: List[str] = []
    warnings: List[str] = []
    exe = find_bin("checkcites")
    aux = paper_dir / f"{main_stem}.aux"
    if not exe or not aux.exists():
        return errors, warnings, "SKIPPED"

    r = subprocess.run([exe, aux.name], cwd=paper_dir, capture_output=True, text=True)
    out = r.stdout or ""
    m_unused = re.search(r"Unused references in your TeX document:\s*(\d+)", out)
    m_undef = re.search(r"Undefined references in your TeX document:\s*(\d+)", out)
    unused = int(m_unused.group(1)) if m_unused else -1
    undef = int(m_undef.group(1)) if m_undef else -1
    if undef > 0:
        errors.append(f"checkcites 发现 {undef} 条未定义引用")
    if unused > 0:
        warnings.append(f"checkcites 发现 {unused} 条 .bib 未引用条目")
    return errors, warnings, f"unused={unused}, undefined={undef}"


def run_chktex(paper_dir: Path, main_tex_name: str) -> Tuple[List[str], List[str], str]:
    errors: List[str] = []
    warnings: List[str] = []
    exe = find_bin("chktex")
    if not exe:
        return errors, warnings, "SKIPPED"

    # 过滤学术稿高频噪音（连字符/label空格/JSON引号/省略号），保留实质语法与断行隐患
    r = subprocess.run(
        [exe, "-q", "-v0", "-n1", "-n8", "-n11", "-n13", "-n18", "-n24", "-n26", "-n36", "-n38", main_tex_name],
        cwd=paper_dir,
        capture_output=True,
        text=True,
    )
    findings = [l.strip() for l in (r.stdout or "").splitlines() if l.strip()]
    # Warn 2（逗号并列引用如 Sections~\ref{a}, \ref{b}）记入提醒，其他语法错误记入阻断
    real_errs = [f for f in findings if ":2:" not in f]
    minor = [f for f in findings if ":2:" in f]
    for f in real_errs:
        errors.append(f"chktex: {f}")
    if minor:
        return errors, warnings, f"0 errors, {len(minor)} minor(~)"
    return errors, warnings, "0 errors"


def run_aclpubcheck_final(paper_dir: Path, main_tex_name: str, paper_type: str) -> Tuple[List[str], List[str], str]:
    errors: List[str] = []
    warnings: List[str] = []

    pubcheck_bin = find_bin("aclpubcheck")
    uvx = find_bin("uvx")
    pdflatex = find_bin("pdflatex")
    bibtex = find_bin("bibtex")
    if not ((pubcheck_bin or uvx) and pdflatex and bibtex):
        warnings.append("缺少 aclpubcheck/uvx 或 pdflatex/bibtex，跳过 aclpubcheck")
        return errors, warnings, "SKIPPED"

    with tempfile.TemporaryDirectory(prefix="acl_preflight_") as tmp:
        work = Path(tmp) / "paper"
        shutil.copytree(paper_dir, work, ignore=ignore_root_build_artifacts(paper_dir))
        tex_path = work / main_tex_name
        src = tex_path.read_text(encoding="utf-8")
        final_src, n = re.subn(r"\\usepackage\[[^\]]*\breview\b[^\]]*\]\{acl\}", r"\\usepackage[final]{acl}", src)
        if n == 0:
            warnings.append("未能自动切换 [review] -> [final]，直接检查原模板编译结果")
        tex_path.write_text(final_src, encoding="utf-8")

        stem = Path(main_tex_name).stem
        with open(Path(tmp) / "build.log", "w", encoding="utf-8") as bf:
            for cmd in (
                [pdflatex, "-interaction=nonstopmode", main_tex_name],
                [bibtex, stem],
                [pdflatex, "-interaction=nonstopmode", main_tex_name],
                [pdflatex, "-interaction=nonstopmode", main_tex_name],
            ):
                r = subprocess.run(cmd, cwd=work, stdout=bf, stderr=subprocess.STDOUT)
                if r.returncode != 0:
                    errors.append(f"[final] 对照编译失败: {' '.join(cmd)} (rc={r.returncode})")
                    return errors, warnings, "BUILD_FAILED"

        env = os.environ.copy()
        env["UV_NO_PROGRESS"] = "1"
        base_cmd = (
            [pubcheck_bin]
            if pubcheck_bin
            else [uvx, "--from", "git+https://github.com/acl-org/aclpubcheck", "aclpubcheck"]
        )
        r = subprocess.run(
            base_cmd + ["--paper_type", paper_type, "--temp-output-dir", str(work / f"{stem}.pdf")],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
        )
        combined = (r.stdout or "") + "\n" + (r.stderr or "")
        if "All Clear!" in combined:
            return errors, warnings, "All Clear!"

        relevant = [
            l.strip()
            for l in combined.splitlines()
            if l.strip().startswith(("Error", "Warning", "We detected"))
        ]
        for line in relevant:
            if line.startswith("Error"):
                errors.append(f"aclpubcheck([final]): {line}")
            elif line.startswith("Warning"):
                warnings.append(f"aclpubcheck([final]): {line}")
        if not relevant and r.returncode != 0:
            errors.append(f"aclpubcheck 执行异常 (rc={r.returncode})")
        summary = next((l for l in relevant if l.startswith("We detected")), f"rc={r.returncode}")
        return errors, warnings, summary


def run_rebiber_upgrade_check(paper_dir: Path) -> Tuple[List[str], List[str], str]:
    errors: List[str] = []
    warnings: List[str] = []
    rebiber_bin = find_bin("rebiber")
    uvx = find_bin("uvx")
    bibs = sorted(paper_dir.glob("*.bib"))
    if not (rebiber_bin or uvx) or not bibs:
        return errors, warnings, "SKIPPED"

    bib_path = bibs[0]
    with tempfile.TemporaryDirectory(prefix="acl_rebiber_") as tmp:
        out_bib = Path(tmp) / "norm.bib"
        env = os.environ.copy()
        env["UV_NO_PROGRESS"] = "1"
        base_cmd = (
            [rebiber_bin]
            if rebiber_bin
            else [uvx, "--from", "git+https://github.com/yuchenlin/rebiber", "rebiber"]
        )
        r = subprocess.run(
            base_cmd + ["-i", str(bib_path), "-o", str(out_bib)],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0 or not out_bib.exists():
            warnings.append(f"rebiber 运行失败 (rc={r.returncode})")
            return errors, warnings, "FAILED"

        def parse_types(text: str) -> Dict[str, str]:
            res: Dict[str, str] = {}
            for blk in re.split(r"\n(?=@)", text.strip()):
                m = re.match(r"@(\w+)\{([^,]+),", blk.strip())
                if m:
                    res[m.group(2).strip()] = m.group(1).lower()
            return res

        t_orig = parse_types(bib_path.read_text(encoding="utf-8", errors="replace"))
        t_new = parse_types(out_bib.read_text(encoding="utf-8", errors="replace"))
        upgrades = [
            f"{k} ({t_orig[k]} -> {t_new[k]})"
            for k in t_orig
            if t_orig[k] in ("misc", "unpublished") and t_new.get(k) in ("inproceedings", "article")
        ]
        for up in upgrades:
            warnings.append(f"rebiber 发现可升级为正式发表版的预印本: {up}")
        return errors, warnings, f"{len(upgrades)} preprint upgrades"


def run_cleaner_dryrun(paper_dir: Path) -> Tuple[List[str], List[str], str]:
    errors: List[str] = []
    warnings: List[str] = []
    cleaner_bin = find_bin("arxiv_latex_cleaner")
    uvx = find_bin("uvx")
    if not (cleaner_bin or uvx):
        return errors, warnings, "SKIPPED"

    with tempfile.TemporaryDirectory(prefix="acl_cleaner_") as tmp:
        copy_dir = Path(tmp) / "src"
        shutil.copytree(paper_dir, copy_dir)
        env = os.environ.copy()
        env["UV_NO_PROGRESS"] = "1"
        base_cmd = (
            [cleaner_bin]
            if cleaner_bin
            else [uvx, "--from", "arxiv-latex-cleaner", "arxiv_latex_cleaner"]
        )
        r = subprocess.run(
            base_cmd + [str(copy_dir)],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
        )
        cleaned = Path(tmp) / "src_arXiv"
        if r.returncode != 0 or not cleaned.exists():
            warnings.append(f"arxiv_latex_cleaner 干跑失败 (rc={r.returncode})")
            return errors, warnings, "FAILED"

        # 统计注释被删改的 sections/*.tex 数量（反映正文是否有残留 % 注释）
        sec_diffs = 0
        if (copy_dir / "sections").exists():
            for sf in (copy_dir / "sections").glob("*.tex"):
                cf = cleaned / "sections" / sf.name
                if cf.exists() and sf.read_text(errors="replace") != cf.read_text(errors="replace"):
                    sec_diffs += 1
        return errors, warnings, f"section_comment_diffs={sec_diffs}"


def main() -> int:
    parser = argparse.ArgumentParser(description="ACL / ARR 投稿前全套质检工具（make check）")
    parser.add_argument("--paper-dir", type=Path, required=True, help="LaTeX 论文目录路径")
    parser.add_argument("--main", default="main.tex", help="主 tex 文件名（默认 main.tex）")
    parser.add_argument("--paper-type", choices=("long", "short", "demo", "other"), default="long")
    parser.add_argument("--fast", action="store_true", help="快速离线模式（跳过 aclpubcheck / rebiber / cleaner）")
    parser.add_argument("--full", action="store_true", help="全套模式（含 aclpubcheck + rebiber + arxiv_latex_cleaner）")
    parser.add_argument("--skip-aclpubcheck", action="store_true", help="跳过临时 [final] 编译与 aclpubcheck")
    parser.add_argument("--leak-keywords", nargs="*", default=[], help="额外需拦截的敏感词（如用户名、项目代号）")
    parser.add_argument("--allow-title-colon", action="store_true", help="豁免 \\title{...} 中的冒号（默认严禁）")
    args = parser.parse_args()

    paper_dir = args.paper_dir.resolve()
    main_tex = paper_dir / args.main
    main_stem = Path(args.main).stem
    main_pdf = paper_dir / f"{main_stem}.pdf"

    if not main_tex.exists():
        print(f"[ERROR] 未找到主文件: {main_tex}", file=sys.stderr)
        return 2

    all_errors: List[str] = []
    all_warnings: List[str] = []
    status: Dict[str, str] = {}

    for label, fn in (
        ("style_redlines", lambda: check_style_redlines(paper_dir, main_tex)),
        ("compile_logs", lambda: check_compile_logs(paper_dir, main_stem)),
        ("anonymity_xmp", lambda: check_anonymity(paper_dir, main_tex, main_pdf, args.leak_keywords)),
        ("prose_hygiene", lambda: check_prose_hygiene(paper_dir, main_tex, allow_title_colon=args.allow_title_colon)),
    ):
        e, w = fn()
        all_errors.extend(e)
        all_warnings.extend(w)
        status[label] = "PASS" if not e and not w else f"err={len(e)}, warn={len(w)}"

    e, w, pdf_info = check_pdf_specs(main_pdf, args.paper_type)
    all_errors.extend(e)
    all_warnings.extend(w)
    status["pdf_specs"] = "PASS" if not e and not w else f"err={len(e)}, warn={len(w)}"

    e, w, st = run_checkcites(paper_dir, main_stem)
    all_errors.extend(e)
    all_warnings.extend(w)
    status["checkcites"] = st

    e, w, st = run_chktex(paper_dir, args.main)
    all_errors.extend(e)
    all_warnings.extend(w)
    status["chktex"] = st

    if not args.fast and not args.skip_aclpubcheck:
        e, w, st = run_aclpubcheck_final(paper_dir, args.main, args.paper_type)
        all_errors.extend(e)
        all_warnings.extend(w)
        status["aclpubcheck([final])"] = st
    else:
        status["aclpubcheck([final])"] = "SKIPPED"

    if args.full and not args.fast:
        e, w, st = run_rebiber_upgrade_check(paper_dir)
        all_errors.extend(e)
        all_warnings.extend(w)
        status["rebiber"] = st

        e, w, st = run_cleaner_dryrun(paper_dir)
        all_errors.extend(e)
        all_warnings.extend(w)
        status["arxiv_latex_cleaner"] = st

    print("=== ACL / ARR 投稿前全套质检报告 ===")
    print(f"论文目录: {paper_dir}")
    print(f"论文类型: {args.paper_type} | PDF 规格: {pdf_info}")
    for k, v in status.items():
        print(f"  - {k:22s}: {v}")
    print(f"汇总结果: Errors={len(all_errors)} | Warnings={len(all_warnings)}")

    if all_errors:
        print("\n[阻断项]")
        for item in all_errors:
            print(f"  - {item}")
    if all_warnings:
        print("\n[提醒项]")
        for item in all_warnings:
            print(f"  - {item}")

    return 1 if all_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
