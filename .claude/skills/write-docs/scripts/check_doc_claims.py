"""
Check the backticked paths and code names in a Markdown doc against the repo.

Usage, from the project root:
    python .claude/skills/write-docs/scripts/check_doc_claims.py [--strict] <doc.md> [...]

- Paths with a "/" must exist relative to the root. Gitignored ones
  (generated data, checkpoints) are listed as "generated, not checked".
- Short names ("env.py", "rl/") must exist somewhere in the repo; README
  architecture lists use them under a parent bullet. --strict also lists
  them, for docs where every path should be written in full.
- Code names are searched in git-tracked .py files only, since untracked
  folders may still use old names.
- Math is skipped: the Symbol column of references/notation.md,
  subscripted symbols (S_t, V_0, t_ex), and formula-like tokens (spaces,
  "=", "^", "·", "−", "..", or a "/" without a file extension).
- Template placeholders such as docs/results/<topic>.md are skipped:
  they name a pattern, not a file.
- Relative Markdown links, such as [gbm.py](../optionpricing/core/gbm.py#L10-L20),
  must point to an existing file, resolved from the doc's own folder. A
  #Lx or #Lx-Ly anchor must be a line range inside that file. URLs and
  in-page anchors (#section) are not checked.
- Fenced code blocks (``` or ~~~) are skipped: examples are checked by
  running them.
- Math hazards: GitHub pairs `$` signs before Markdown runs, then applies
  Markdown's escapes and emphasis inside the math. Measured with GitHub's
  markdown API (2026-12-02), these break a formula and are reported:
  - code-span math, $`...`$ or a ```math block (the project writes plain
    $...$ and $$...$$);
  - inside math: \\operatorname, a backslash before ASCII punctuation
    (\\, \\; \\{ \\| \\  and the rest, which lose their backslash), `*`
    (emphasis), `~` (strikethrough), and `|` in a table row;
  - a dollar amount that pairs with a later math `$` in its paragraph.
    A `$` before a digit can open math, and the span closes at the next
    `$` not followed by a digit. `\\$` does not prevent it, while
    <span>$</span> does.

Exits with 1 if any path, name or link is missing, or a math hazard is found.
"""

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path.cwd()
SKILL_DIR = Path(__file__).resolve().parent.parent
FILE_EXTS = (".py", ".md", ".npz", ".pth", ".ini", ".txt", ".json", ".toml")
EXCLUDED_DIRS = {".venv", ".claude", ".git", "__pycache__"}
FORMULA_CHARS = set(" =^·−√σΔΓλ")
# A subscripted math symbol such as S_t, gamma_t, V_0, t_ex or S_{i,j}
SUBSCRIPTED_SYMBOL = re.compile(r"[A-Za-z]{1,6}_(t|t\+1|ex|\d+|[ij]|\{[^}]*\})")
# A Markdown link or image, [label](target): the target is group 1
LINK = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)\)")
FENCED_BLOCK = re.compile(r"^(```|~~~).*?^\1", flags=re.S | re.M)
# Any fenced block, indented too (in a list), its info string in group 2
ANY_FENCE = re.compile(r"^[ \t]*(```|~~~)([^\n]*)\n.*?^[ \t]*\1[ \t]*$", flags=re.S | re.M)


def strip_code_blocks(text: str) -> str:
    """`text` without its fenced code blocks, except ```math ones, which the math check must still see."""
    return ANY_FENCE.sub(lambda block: block[0] if block[2].strip() == "math" else "", text)


# GitHub's inline math with code-span delimiters, $`\sigma`$, a hazard but still not code names
INLINE_MATH = re.compile(r"\$`[^`\n]*`\$")
# A code span, its backtick run in group 1, as CommonMark reads it
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")
# What no inline math span crosses, a code span or a <span>$</span>
BARRIER = "<span>$</span>"
# A display block: $$ alone on its lines, around the formula
DISPLAY_MATH = re.compile(r"^[ \t]*\$\$[ \t]*\n(.*?)^[ \t]*\$\$[ \t]*$", flags=re.S | re.M)
# Inside math: commands GitHub does not render, and characters Markdown rewrites
MATH_HAZARDS = [
    (re.compile(r"\\operatorname\b"), r"\operatorname shows an error on GitHub, write \mathrm{...}"),
    (
        re.compile(r"\\[!-/:-@\[-`{-~ ]"),
        r"a backslash before punctuation is eaten by Markdown (\, -> \thinspace, \{ -> \lbrace)",
    ),
    (re.compile(r"\*"), r"`*` can open emphasis, write \ast"),
    (re.compile(r"~"), r"`~` can strike through, write \space"),
]
# A dollar amount that GitHub paired with later math: the span starts with a number then prose
PAIRED_AMOUNT = re.compile(r"\d[\d.,]*[\s,;:)\-]")


def notation_symbols() -> set[str]:
    """First-column backticked tokens of every table in references/notation.md."""
    symbols = set()
    for line in (SKILL_DIR / "references" / "notation.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            first_cell = line.split("|")[1]
            symbols.update(re.findall(r"`([^`]+)`", first_cell))
    return symbols


def git(*args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    except OSError:  # git not installed
        return None


def repo_files() -> list[Path]:
    """Tracked files, or every file outside EXCLUDED_DIRS without git."""
    listed = git("ls-files")
    if listed is not None and listed.returncode == 0:
        return [Path(p) for p in listed.stdout.split()]
    return [
        p.relative_to(ROOT)
        for p in ROOT.rglob("*")
        if p.is_file() and not EXCLUDED_DIRS & set(p.relative_to(ROOT).parts)
    ]


def is_ignored(path: str) -> bool:
    result = git("check-ignore", "-q", path)
    return result is not None and result.returncode == 0


def check_links(doc: Path, text: str) -> list[str]:
    """Relative link targets in `text` that are broken.

    Args:
        doc (Path): the doc the text comes from. Targets resolve from its folder.
        text (str): the doc's text, with code blocks already removed.

    Returns:
        list[str]: each target whose file does not exist, or whose #Lx / #Lx-Ly anchor is not a line range
        inside the file (first line >= 1, first <= last, last <= the file's line count).
    """
    broken = []
    # A link inside inline code is literal text, quoted as an example
    for target in LINK.findall(re.sub(r"`[^`\n]*`", "", text)):
        # A URL (https:, mailto:) or an anchor in the same doc
        if re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", target) or target.startswith("#"):
            continue
        path_part, _, anchor = target.partition("#")
        file = doc.parent / unquote(path_part)
        if not file.exists():
            broken.append(target)
            continue
        lines = re.fullmatch(r"L(\d+)(?:-L(\d+))?", anchor)
        if lines and file.is_file():
            first, last = int(lines[1]), int(lines[2] or lines[1])
            n_lines = len(file.read_text(encoding="utf-8", errors="ignore").splitlines())
            if not 1 <= first <= last <= n_lines:
                broken.append(target)
    return broken


def inline_blocks(text: str) -> list[str]:
    """The pieces of `text` that inline math cannot cross: paragraphs, list items, headings and table cells.

    Args:
        text (str): a doc's text, with code and display blocks already removed.

    Returns:
        list[str]: each piece, a table row split into its cells.
    """
    blocks, current = [], []
    for line in text.splitlines():
        starts_block = re.match(r"\s*([-*+]|\d+\.)\s|#|\|", line)
        if not line.strip() or starts_block:
            blocks.append("\n".join(current))
            current = []
        if line.lstrip().startswith("|"):
            blocks += line.split("|")
        elif line.strip():
            current.append(line)
    blocks.append("\n".join(current))
    return [b for b in blocks if "$" in b]


def inline_math_spans(block: str) -> list[str]:
    """The inline math spans GitHub finds in one block, as it pairs `$` signs.

    GitHub pairs each `$` with the next one. The pair is math when the first is followed by a non-space and the
    second is not followed by a letter or digit. Otherwise the second `$` is tried as an opener. No span crosses a
    code span or a `<span>$</span>`, and `\\$` does not escape. Inferred from renders by GitHub's markdown API
    (2026-12-02): it reproduces every mis-pair seen there, and none in the docs that render correctly.

    Args:
        block (str): one paragraph, list item, heading or table cell.

    Returns:
        list[str]: the content of each span, without its `$` signs.
    """
    spans = []
    for text in re.split(r"`[^`\n]*`|<span>\$</span>", block):
        signs = [i for i, c in enumerate(text) if c == "$"]
        k = 0
        while k + 1 < len(signs):
            start, end = signs[k], signs[k + 1]
            opens = not text[start + 1].isspace() and end > start + 1
            closes = end + 1 == len(text) or not text[end + 1].isalnum()
            if opens and closes:
                spans.append(text[start + 1 : end])
                k += 2
            else:
                k += 1
    return spans


def check_math(text: str) -> list[str]:
    """Math in `text` that GitHub renders wrongly.

    Args:
        text (str): a doc's text, with non-math code blocks already removed. CRLF line ends are accepted.

    Returns:
        list[str]: one line per hazard, naming the fix and quoting the formula.
    """
    text = text.replace("\r\n", "\n")
    found = ["```math block, write $$ on its own lines" for _ in re.findall(r"^[ \t]*```math", text, flags=re.M)]
    # A code span is math in the old form when a $ touches both its ends, $`\sigma`$. Any other one is code. Both
    # become a barrier, since no math span crosses a code span
    pieces, end = [], 0
    for span in CODE_SPAN.finditer(text):
        dollar_before = span.start() > 0 and text[span.start() - 1] == "$"
        if dollar_before and text[span.end() : span.end() + 1] == "$":
            found.append(f"code-span math, write plain $...$: ${span[0]}$")
            pieces += [text[end : span.start() - 1], BARRIER]
            end = span.end() + 1
        else:
            pieces += [text[end : span.start()], BARRIER]
            end = span.end()
    text = "".join(pieces) + text[end:]
    formulas = DISPLAY_MATH.findall(text)
    text = DISPLAY_MATH.sub("", text)
    # A formula with a | in a table row, cut in two by the cell split
    for row in re.findall(r"^\s*\|.*$", text, flags=re.M):
        for span in re.findall(r"\$([^$\s][^$]*)\$", re.sub(r"`[^`\n]*`", "", row)):
            if "|" in span and (span.startswith("|") or re.search(r"[\\^_]", span.split("|")[0])):
                found.append(rf"`|` in math splits the table cell, write \lvert or \mid: ${span}$")
    for block in inline_blocks(text):
        for span in inline_math_spans(block):
            # A literal $ paired with the next one: the span ends on a space before the math it swallowed, or starts
            # with an amount and a prose word right after it, "0.05 fee". Only the text before the first command or
            # brace counts, so $2 \mathrm{var}(p)$ and $3 \cdot dt$ stay math
            head = re.split(r"[\\{]", span, maxsplit=1)[0]
            if span[-1].isspace() or (PAIRED_AMOUNT.match(span) and re.search(r"[A-Za-z]{2,}", head)):
                found.append(
                    f"a literal $ pairs with later math, write it <span>$</span>: ${' '.join(span.split())[:60]}$"
                )
                continue
            formulas.append(span)
    for formula in formulas:
        for pattern, why in MATH_HAZARDS:
            if pattern.search(formula):
                found.append(f"{why}: ${' '.join(formula.split())[:80]}$")
    return found


def check(doc: Path, symbols: set[str], files: list[Path], source: str, strict: bool) -> dict[str, list[str]]:
    names = {p.name for p in files} | {part for p in files for part in p.parts[:-1]}
    # Top-level folders holding tracked files; any other folder (artifacts/,
    # notes/) only holds generated or untracked files
    tracked_tops = {p.parts[0] for p in files if len(p.parts) > 1}

    def generated(path: str) -> bool:
        return Path(path).parts[0] not in tracked_tops or is_ignored(path)

    raw = doc.read_text(encoding="utf-8")
    text = INLINE_MATH.sub("", FENCED_BLOCK.sub("", raw))
    found = {
        "missing path": [],
        "not in the source": [],
        "broken link": check_links(doc, text),
        "math hazard": check_math(strip_code_blocks(raw)),
        "generated, not checked": [],
        "short name, give the full path": [],
    }
    for token in sorted({t.strip() for t in re.findall(r"`([^`\n]+)`", text)}):
        if token in symbols or FORMULA_CHARS & set(token) or ".." in token or SUBSCRIPTED_SYMBOL.fullmatch(token):
            continue
        if re.fullmatch(r"[0-9a-f]{7,40}", token):  # a commit hash
            continue
        base = token.split("::")[0].split("#")[0]
        if base.startswith((".", "[")):  # an extension (".npz"), a dotfile, quoted link syntax
            continue
        if re.search(r"<[^<>]+>", base):  # a template placeholder, docs/results/<topic>.md
            continue
        if base.endswith(FILE_EXTS) or base.endswith("/"):
            stripped = base.rstrip("/")
            if "/" in stripped:  # a full path
                if not (ROOT / stripped).exists():
                    found["generated, not checked" if generated(stripped) else "missing path"].append(base)
            elif stripped not in names and not (ROOT / stripped).exists():
                found["generated, not checked" if is_ignored(stripped) else "missing path"].append(base)
            elif strict:
                found["short name, give the full path"].append(base)
            continue
        if "/" in base:  # a formula like V_0/K
            continue
        # A code name: the last dotted part, minus call parentheses, must be in the source
        name = re.sub(r"\(.*", "", base).split(".")[-1]
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and not re.search(rf"\b{re.escape(name)}\b", source):
            found["not in the source"].append(token)
    return found


def main(argv: list[str]) -> int:
    # The Windows console defaults to cp1252, which can't print "−" or "σ"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    strict = "--strict" in argv
    docs = [a for a in argv if a != "--strict"]
    if not docs:
        print(__doc__)
        return 2
    files = repo_files()
    source = "\n".join((ROOT / p).read_text(encoding="utf-8", errors="ignore") for p in files if p.suffix == ".py")
    symbols = notation_symbols()
    failed = False
    for doc in docs:
        found = check(Path(doc), symbols, files, source, strict)
        print(f"== {doc}")
        for label, items in found.items():
            for item in items:
                print(f"  {label}: {item}")
        if not any(found.values()):
            print("  OK")
        failed |= bool(
            found["missing path"] or found["not in the source"] or found["broken link"] or found["math hazard"]
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
