#!/usr/bin/env python3
"""
Pre-publish sanitization and style compliance scanner for the WONM repository.

Checks target files and directories for:
  1. Private branding, local filesystem paths, internal hostnames, and private IPs.
  2. Dollar and currency price figures.
  3. Prose style violations in Markdown and LaTeX (em-dashes, semicolons outside
     code/math, emojis, and hype vocabulary).

Exit status is 0 when zero violations are detected and 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


TEXT_EXTENSIONS = {
    ".md",
    ".tex",
    ".bib",
    ".py",
    ".yml",
    ".yaml",
    ".toml",
    ".cff",
    ".txt",
    ".rst",
    ".json",
    ".cfg",
    ".ini",
    ".sh",
}

PROSE_EXTENSIONS = {".md", ".tex", ".txt", ".rst"}

SKIP_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "build",
    "dist",
    "node_modules",
    "wonm.egg-info",
}

SKIP_FILE_NAMES = {
    "uv.lock",
    "sanitize_check.py",
    "audit_paper_numbers.py",
    "AUDIT_LAB4.md",
    "AUDIT_THEORY_CODE_LAB5.md",
    "THEORY_UPGRADES.md",
    "BRIEF_FOR_LAB5.md",
}

# 1. Privacy, branding, path, hostname, and internal IP patterns
PRIVACY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_brand", re.compile(r"\bfortress\b", re.IGNORECASE)),
    ("local_mac_path", re.compile(r"/Users/[A-Za-z0-9._-]+")),
    ("local_home_path", re.compile(r"~/fortress[^\s\"']*")),
    ("local_win_path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+")),
    ("local_workspace_path", re.compile(r"/workspace/[A-Za-z0-9._/-]+")),
    ("internal_hostname", re.compile(r"\bDESKTOP-[A-Z0-9]+\b")),
    ("private_tailscale_ip", re.compile(r"\b100\.107\.\d{1,3}\.\d{1,3}\b")),
    ("private_lan_ip", re.compile(r"\b10\.0\.0\.\d{1,3}\b")),
    ("private_lan_ip_192", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    (
        "bare_spark_host",
        re.compile(
            r"(?<!DGX\s)(?<!dgx\s)(?:\b(?:on|touching|ssh|from|via)\s+spark\b|\bspark\s+gpu\b)",
            re.IGNORECASE,
        ),
    ),
]

# 2. Dollar and currency price patterns
CURRENCY_WORD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("currency_phrase", re.compile(r"\b(?:per\s+dollar|USD)\b", re.IGNORECASE)),
    ("currency_word", re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*dollars?\b", re.IGNORECASE)),
]

# Literal escaped dollar price in LaTeX (e.g. \$4,000, \$4K, \$25)
TEX_DOLLAR_RE = re.compile(r"\\\$\s*\d[\d,]*(?:\.\d+)?(?:\s*[kKmMbB]\b)?")

# Dollar price in Markdown / code / text (e.g. $4,000, $4K, $25,000, $25)
NON_TEX_DOLLAR_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "dollar_figure",
        re.compile(r"(?<!\\)\$\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$\s*\d+(?:\.\d+)?\s*[kKmMbB]\b"),
    ),
    ("dollar_amount", re.compile(r"(?<!\\)\$\s*\d+(?:\.\d+)?(?=\s|[.,;:)!?]|$)")),
]

# 3. Style rules for public prose (.md, .tex, .txt)
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE0F"
    "]"
)

HYPE_RE = re.compile(
    r"\b(?:revolutionary|game[- ]changing|groundbreaking|delve|delves|delving)\b",
    re.IGNORECASE,
)

# Inline code / LaTeX math / command scrubbers for prose-only checks
INLINE_CODE_RE = re.compile(r"`[^`]*`")
INLINE_MATH_RE = re.compile(r"(?<!\\)\$[^$\n]+\$")
HTML_ENTITY_RE = re.compile(r"&[A-Za-z0-9#]+;")
URL_RE = re.compile(r"https?://\S+")
TEX_MATH_SPACE_RE = re.compile(r"\\;")
TEX_COMMAND_ARG_RE = re.compile(r"\\(?:texttt|url|href|label|ref|eqref|cite[a-z]*|includegraphics)\{[^}]*\}")


@dataclass
class Violation:
    file: str
    line: int
    category: str
    rule: str
    snippet: str


def is_text_candidate(path: Path) -> bool:
    if path.name in SKIP_FILE_NAMES:
        return False
    if path.name in ("LICENSE", "README", "CITATION.cff"):
        return True
    return path.suffix.lower() in TEXT_EXTENSIONS


def iter_files(targets: Iterable[Path], exclude_names: set[str]) -> Iterable[Path]:
    for target in targets:
        if not target.exists():
            continue
        if target.is_file():
            if target.name not in exclude_names and is_text_candidate(target):
                yield target
            continue
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(
                d for d in dirs
                if d not in SKIP_DIR_NAMES and d not in exclude_names and not d.endswith(".egg-info")
            )
            for fn in sorted(files):
                if fn in exclude_names:
                    continue
                p = Path(root) / fn
                if is_text_candidate(p):
                    yield p


def strip_prose_non_text(line: str, is_tex: bool) -> str:
    """Remove inline code, URLs, HTML entities, and inline math before prose checks."""
    s = URL_RE.sub("", line)
    s = HTML_ENTITY_RE.sub("", s)
    if is_tex:
        # Remove LaTeX comments (unescaped %)
        s = re.sub(r"(?<!\\)%.*$", "", s)
        s = TEX_MATH_SPACE_RE.sub("", s)
        s = TEX_COMMAND_ARG_RE.sub("", s)
        s = INLINE_MATH_RE.sub("", s)
    else:
        s = INLINE_CODE_RE.sub("", s)
        s = INLINE_MATH_RE.sub("", s)
    return s


def scan_file(path: Path) -> list[Violation]:
    violations: list[Violation] = []
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return violations

    ext = path.suffix.lower()
    is_prose = ext in PROSE_EXTENSIONS
    is_tex = ext == ".tex"
    is_md = ext == ".md"

    in_fenced_code = False
    in_tex_math_env = False
    in_tex_display_math = False

    for lineno, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()

        # Track fenced code blocks in Markdown
        if is_md and stripped.startswith("```"):
            in_fenced_code = not in_fenced_code
            # Still scan fenced code for privacy/currency leaks below
            code_fence_toggle = True
        else:
            code_fence_toggle = False

        # Track LaTeX math/algorithm environments
        if is_tex:
            if re.search(r"\\begin\{(?:equation\*?|align\*?|gather\*?|verbatim|lstlisting)\}", stripped):
                in_tex_math_env = True
            if stripped.startswith(r"\["):
                in_tex_display_math = True

        # 1. Privacy / branding checks apply to ALL lines of ALL text files
        for rule_name, pat in PRIVACY_PATTERNS:
            if pat.search(line):
                violations.append(
                    Violation(
                        file=str(path),
                        line=lineno,
                        category="privacy_branding",
                        rule=rule_name,
                        snippet=stripped[:140],
                    )
                )

        # 2. Currency / price checks
        for rule_name, pat in CURRENCY_WORD_PATTERNS:
            if pat.search(line):
                violations.append(
                    Violation(
                        file=str(path),
                        line=lineno,
                        category="pricing_currency",
                        rule=rule_name,
                        snippet=stripped[:140],
                    )
                )

        if is_tex:
            # In LaTeX, literal currency uses \$ followed by digits (unescaped $ is math mode)
            if TEX_DOLLAR_RE.search(line):
                violations.append(
                    Violation(
                        file=str(path),
                        line=lineno,
                        category="pricing_currency",
                        rule="tex_dollar_figure",
                        snippet=stripped[:140],
                    )
                )
        else:
            line_for_currency = line
            if is_md:
                # Strip paired Markdown inline LaTeX math ($...$) containing TeX syntax
                line_for_currency = re.sub(
                    r"(?<!\\)\$[^$\n]*?(?:\\[A-Za-z]+|[=<>^_{}])[^$\n]*?\$",
                    "",
                    line_for_currency,
                )
            for rule_name, pat in NON_TEX_DOLLAR_PATTERNS:
                if pat.search(line_for_currency):
                    if rule_name == "dollar_amount" and any(
                        v.file == str(path) and v.line == lineno and v.rule == "dollar_figure"
                        for v in violations
                    ):
                        continue
                    violations.append(
                        Violation(
                            file=str(path),
                            line=lineno,
                            category="pricing_currency",
                            rule=rule_name,
                            snippet=stripped[:140],
                        )
                    )

        # 3. Prose style checks (.md / .tex / .txt outside code & display math)
        if is_prose and not in_fenced_code and not code_fence_toggle and not in_tex_math_env and not in_tex_display_math:
            prose = strip_prose_non_text(line, is_tex=is_tex)

            # Em-dash: Unicode U+2014 everywhere in prose; LaTeX --- outside table separator cells
            if "\u2014" in prose:
                violations.append(
                    Violation(
                        file=str(path),
                        line=lineno,
                        category="style_prose",
                        rule="em_dash_unicode",
                        snippet=stripped[:140],
                    )
                )
            elif is_tex and "---" in prose:
                # Flag LaTeX prose em-dash (distinguish table placeholder '& --- &')
                is_table_dash = bool(re.search(r"&\s*---\s*&", prose))
                rule_lbl = "em_dash_tex_table" if is_table_dash else "em_dash_tex"
                violations.append(
                    Violation(
                        file=str(path),
                        line=lineno,
                        category="style_prose",
                        rule=rule_lbl,
                        snippet=stripped[:140],
                    )
                )

            # Semicolon in prose (skip Markdown horizontal rules / LaTeX preamble commands)
            if ";" in prose:
                # Ignore BibTeX-like or LaTeX macro-only lines
                if not (is_tex and stripped.startswith("\\usepackage")):
                    violations.append(
                        Violation(
                            file=str(path),
                            line=lineno,
                            category="style_prose",
                            rule="semicolon_prose",
                            snippet=stripped[:140],
                        )
                    )

            # Emoji check
            if EMOJI_RE.search(prose):
                violations.append(
                    Violation(
                        file=str(path),
                        line=lineno,
                        category="style_prose",
                        rule="emoji",
                        snippet=stripped[:140],
                    )
                )

            # Hype / AI slop vocabulary
            m_hype = HYPE_RE.search(prose)
            if m_hype:
                violations.append(
                    Violation(
                        file=str(path),
                        line=lineno,
                        category="style_prose",
                        rule=f"hype_word:{m_hype.group(0).lower()}",
                        snippet=stripped[:140],
                    )
                )

        if is_tex:
            if re.search(r"\\end\{(?:equation\*?|align\*?|gather\*?|verbatim|lstlisting)\}", stripped):
                in_tex_math_env = False
            if stripped.endswith(r"\]"):
                in_tex_display_math = False

    return violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-publish WONM sanitization and style scanner.")
    ap.add_argument("paths", nargs="+", help="Files or directories to scan.")
    ap.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="File or directory basenames to exclude (repeatable).",
    )
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON report.")
    args = ap.parse_args(argv)

    targets = [Path(p) for p in args.paths]
    exclude_names = set(args.exclude)
    files = list(iter_files(targets, exclude_names))

    all_violations: list[Violation] = []
    for f in files:
        all_violations.extend(scan_file(f))

    if args.json:
        payload = {
            "files_scanned": len(files),
            "violation_count": len(all_violations),
            "violations": [asdict(v) for v in all_violations],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Scanned {len(files)} files across {len(targets)} target(s): {len(all_violations)} violation(s).")
        for v in all_violations:
            print(f"  [{v.category}:{v.rule}] {v.file}:{v.line} | {v.snippet}")

    return 0 if not all_violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
