"""Tests for the write-docs skill's doc checker (`.claude/skills/write-docs/scripts/check_doc_claims.py`).

The script lives outside the package, so it is loaded from its path, as `test_hooks.py` loads the hooks.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".claude" / "skills" / "write-docs" / "scripts" / "check_doc_claims.py"


@pytest.fixture(scope="module")
def checker():
    spec = importlib.util.spec_from_file_location("check_doc_claims", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tree(tmp_path):
    """A doc in `notes/` and a 5-line source file in `pkg/`, so links resolve from the doc's folder."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("a = 1\nb = 2\nc = 3\nd = 4\ne = 5\n", encoding="utf-8")
    (tmp_path / "notes").mkdir()
    return tmp_path


def broken(checker, tree, text):
    return checker.check_links(tree / "notes" / "doc.md", text)


def test_a_link_to_an_existing_file_relative_to_the_doc_passes(checker, tree):
    assert broken(checker, tree, "See [mod.py](../pkg/mod.py).") == []


def test_a_link_to_a_missing_file_is_reported(checker, tree):
    assert broken(checker, tree, "See [gone.py](../pkg/gone.py).") == ["../pkg/gone.py"]


def test_a_link_resolves_from_the_docs_folder_not_the_root(checker, tree):
    # From notes/, "pkg/mod.py" means notes/pkg/mod.py, which does not exist
    assert broken(checker, tree, "[mod.py](pkg/mod.py)") == ["pkg/mod.py"]


@pytest.mark.parametrize("anchor", ["#L1", "#L5", "#L1-L5", "#L2-L4", "#L3-L3"])
def test_a_line_range_inside_the_file_passes(checker, tree, anchor):
    assert broken(checker, tree, f"[mod.py](../pkg/mod.py{anchor})") == []


@pytest.mark.parametrize("anchor", ["#L0", "#L6", "#L4-L6", "#L4-L2"])
def test_a_line_range_outside_the_file_or_reversed_is_reported(checker, tree, anchor):
    # The file has 5 lines: line 0, line 6 and a range ending at 6 don't exist, and L4-L2 is reversed
    target = f"../pkg/mod.py{anchor}"
    assert broken(checker, tree, f"[mod.py]({target})") == [target]


def test_a_heading_anchor_on_an_existing_file_is_not_checked_as_lines(checker, tree):
    assert broken(checker, tree, "[mod.py](../pkg/mod.py#some-heading)") == []


@pytest.mark.parametrize(
    "text",
    ["[site](https://example.com/x.py)", "[mail](mailto:a@b.c)", "[above](#a-section)", "[it](../pkg/mod.py)"],
)
def test_urls_and_in_page_anchors_are_skipped(checker, tree, text):
    assert broken(checker, tree, text) == []


def test_a_link_inside_inline_code_is_literal_text(checker, tree):
    assert broken(checker, tree, "Write links as `[file.py](../path#Lx-Ly)`.") == []


def test_a_percent_encoded_path_is_decoded(checker, tree):
    (tree / "pkg" / "my file.md").write_text("x\n", encoding="utf-8")
    assert broken(checker, tree, "[f](../pkg/my%20file.md)") == []


def test_every_broken_link_in_a_text_is_reported(checker, tree):
    text = "[a](../pkg/a.py) then [ok](../pkg/mod.py) then [b](../pkg/mod.py#L9)"
    assert broken(checker, tree, text) == ["../pkg/a.py", "../pkg/mod.py#L9"]


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_main_skips_links_in_fenced_blocks_and_fails_on_a_broken_one(checker, tree, monkeypatch, capsys, fence):
    monkeypatch.chdir(tree)
    monkeypatch.setattr(checker, "ROOT", tree)
    doc = tree / "notes" / "doc.md"
    doc.write_text(f"{fence}markdown\n[x](../pkg/gone.py)\n{fence}\n\nSee [mod.py](../pkg/mod.py#L2).\n", "utf-8")
    assert checker.main([str(doc)]) == 0
    doc.write_text("See [mod.py](../pkg/mod.py#L7).\n", encoding="utf-8")
    assert checker.main([str(doc)]) == 1
    assert "broken link: ../pkg/mod.py#L7" in capsys.readouterr().out


def test_main_skips_template_placeholders_but_not_missing_paths(checker, tree, monkeypatch, capsys):
    # a guide names a pattern like docs/results/<topic>.md, which no file matches by design
    monkeypatch.chdir(tree)
    monkeypatch.setattr(checker, "ROOT", tree)
    doc = tree / "notes" / "doc.md"
    doc.write_text("One file per topic, `pkg/<topic>.py`, next to `pkg/mod.py`.\n", encoding="utf-8")
    assert checker.main([str(doc)]) == 0
    doc.write_text("See `pkg/topic.py`.\n", encoding="utf-8")
    assert checker.main([str(doc)]) == 1
    assert "missing path: pkg/topic.py" in capsys.readouterr().out


def test_main_passes_plain_math_and_a_dollar_amount_after_it(checker, tree, monkeypatch, capsys):
    # the project's math form: plain $...$ and $$ blocks; a dollar amount with no math after it opens no span
    monkeypatch.chdir(tree)
    monkeypatch.setattr(checker, "ROOT", tree)
    doc = tree / "notes" / "doc.md"
    math = (
        "At level $\\alpha$ the fee is $f \\mathbb{1}[x \\neq 0]$, and the error is $0.0004.\n\n"
        "$$\n\\large \\mathcal{L} = \\frac{\\mathrm{MSE}}{\\mathrm{var}(p)}\n$$\n"
    )
    doc.write_text(math, encoding="utf-8")
    assert checker.main([str(doc)]) == 0, capsys.readouterr().out


@pytest.mark.parametrize(
    "text",
    ["At level $`\\alpha`$ the fee is paid.", "The loss:\n\n```math\n\\large \\alpha\n```"],
    ids=["inline", "display"],
)
def test_check_math_reports_code_span_math(checker, text):
    # the project writes plain $...$ and $$ blocks, so the old code-span form is flagged
    found = checker.check_math(text)
    assert len(found) == 1 and ("code-span" in found[0] or "```math" in found[0]), found


@pytest.mark.parametrize(
    ("text", "fix"),
    [
        ("The variance $\\operatorname{var}(y)$ here.", "\\mathrm"),  # renders as an error on GitHub
        ("Late, at $0.95\\,S$ here.", "\\thinspace"),  # Markdown drops the backslash of \,
        ("A set $\\{a, b\\}$ here.", "\\lbrace"),  # \{ becomes {, a TeX group
        ("The boundary $S^*$ read here.", "\\ast"),  # * can open emphasis
        ("A clamp $f(a,\\ b)$ here.", "punctuation"),  # \  loses its backslash
        ("A clamp $f(a,~b,~c)$ here.", "\\space"),  # two ~ strike through
        ("The cost:\n\n$$\n\\left\\{ w \\right\\}\n$$\n", "\\lbrace"),  # display blocks are checked too
        ("| Error | $|z| < 1$ |\n|---|---|", "\\lvert"),  # | splits the table cell
    ],
    ids=["operatorname", "thin-space", "brace", "star", "backslash-space", "tilde", "display", "table-pipe"],
)
def test_check_math_reports_what_github_breaks_inside_math(checker, text, fix):
    found = checker.check_math(text)
    assert found and any(fix in f for f in found), found


@pytest.mark.parametrize(
    "text",
    [
        "The loss falls by $0.42 to $0.54, while a larger $\\rho$ hurts.",  # rendered: $0.54, while ... larger $
        "In round 3 (a $0.05 fee on top of 1%, $\\kappa$ = 0.003), the target is low.",
        "A row | Std P&L ($) | $\\gamma$ = 1.4 per $ | without a separator line is a paragraph.",
    ],
    ids=["range", "lone-amount", "pipes-without-table"],
)
def test_check_math_reports_a_dollar_that_pairs_with_later_math(checker, text):
    # each case was rendered by GitHub's markdown API, which put prose inside a math span (2026-12-02)
    found = checker.check_math(text)
    assert found, "the mis-pair was not reported"


@pytest.mark.parametrize(
    "text",
    [
        "| Std P&L ($) | $\\gamma$ = 1.4 per $ |\n|---|---|",  # each cell is parsed on its own
        "The holder's loss is about −$0.005. Waiting only delays receiving $K$, at $K r$.",  # $K closes nothing
        "The ratio $1 - \\rho$ of the trade, and $\\alpha$.",  # a formula starting with a number is math
        "- Costs fell to $0.21.\n- At level $\\alpha$ the tail is short.",  # list items are separate blocks
        # formulas led by a number, with words inside commands, braces or after a command (review, 2026-12-02)
        "The cost $2 \\mathrm{var}(p)$ here.",
        "Wait $2 \\text{ days}$ here.",
        "The share $1 - \\rho_{max}$ here.",
        "The scale $2 \\cdot \\sigma_{ab}$ here.",
        "The step $3 \\cdot dt$ here.",
    ],
    ids=[
        "table-cells",
        "dollar-then-letter",
        "number-formula",
        "list-items",
        "mathrm-arg",
        "text-arg",
        "subscript-word",
        "subscript-letters",
        "bare-variable",
    ],
)
def test_check_math_passes_dollars_that_github_renders_correctly(checker, text):
    # the same shapes render correctly in README.md and the hedging pages, checked span by span (2026-12-02)
    assert checker.check_math(text) == []


def test_a_span_wrapped_dollar_does_not_pair(checker):
    # <span>$</span> rendered as a plain $ with the math intact, in the same GitHub check
    assert checker.check_math("The loss falls by $0.42 to <span>$</span>0.54, while a larger $\\rho$ hurts.") == []
    assert checker.check_math("In round 3 (a <span>$</span>0.05 fee, $\\kappa$ = 0.003), it is low.") == []


@pytest.mark.parametrize(
    "text",
    [
        "The `$D/late` banks, with $\\sigma$ = 20%.",  # a shell variable in code
        "Write `$...$` inline, and `$$` around a display.",  # two code spans quoting the syntax, not $`...`$
        "The old form, `` $`...`$ ``, shows its backticks.",  # a double-backtick span quoting the old form
        "Costs fell to $0.21 (`MIN_IV_VEGA`) and the price depends on $\\sigma$.",  # no span crosses code
    ],
    ids=["shell-variable", "quoted-syntax", "quoted-old-form", "code-span-barrier"],
)
def test_dollar_signs_in_code_spans_are_not_math(checker, text):
    # the last shape renders correctly in docs/results/surrogate.md, checked span by span (2026-12-02)
    assert checker.check_math(text) == []


def test_main_skips_math_in_a_code_block_indented_in_a_list(checker, tree, monkeypatch, capsys):
    # an example in a list item is indented, and its \, would otherwise be reported
    monkeypatch.chdir(tree)
    monkeypatch.setattr(checker, "ROOT", tree)
    doc = tree / "notes" / "doc.md"
    doc.write_text("- An example:\n\n  ```markdown\n  $$V = e^{-r\\,t}$$\n  ```\n", encoding="utf-8")
    assert checker.main([str(doc)]) == 0, capsys.readouterr().out


def test_check_math_reads_display_blocks_with_crlf_line_ends(checker):
    # README.md is CRLF in the working tree; its display blocks must still be checked
    assert checker.check_math("The loss:\r\n\r\n$$\r\n\\left\\{ w \\right\\}\r\n$$\r\n")


def test_main_fails_on_a_math_hazard(checker, tree, monkeypatch, capsys):
    monkeypatch.chdir(tree)
    monkeypatch.setattr(checker, "ROOT", tree)
    doc = tree / "notes" / "doc.md"
    doc.write_text("The variance $\\operatorname{var}(y)$ here.\n", encoding="utf-8")
    assert checker.main([str(doc)]) == 1
    assert "math hazard" in capsys.readouterr().out


def test_main_still_reports_a_code_name_missing_from_the_source(checker, tree, monkeypatch, capsys):
    monkeypatch.chdir(tree)
    monkeypatch.setattr(checker, "ROOT", tree)
    doc = tree / "notes" / "doc.md"
    doc.write_text("The fee `nowhere_defined_name` is paid, at $\\alpha$.\n", encoding="utf-8")
    assert checker.main([str(doc)]) == 1
    assert "not in the source: nowhere_defined_name" in capsys.readouterr().out
