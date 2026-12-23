"""Skills: longer instructions the user writes for chosen apps or tasks reach the model only on matching turns, stay
capped, and never weaken safety."""

import re

import pytest

from freefall.skills import MAX_BODY_CHARS, MAX_BODY_LINES, Skill, SkillError, parse_skill

EXAMPLE = """---
name: expense-reports
description: Filing an expense report in Concur
metadata:
  apps: Safari, Google Chrome
  keywords: expense, expenses, reimbursement
---
Open the Concur tab, not a new window.

Expense type is always "Travel - Other".
"""


def skill_md(name="expense-reports", description="Filing an expense report", meta="  apps: Mail\n", body="Do it.\n"):
    return f"---\nname: {name}\ndescription: {description}\nmetadata:\n{meta}---\n{body}"


# ------------------------------------------------------------------ parse
def test_the_documented_example_parses():
    s = parse_skill(EXAMPLE, "expense-reports")
    assert s == Skill(
        name="expense-reports",
        description="Filing an expense report in Concur",
        apps=("Safari", "Google Chrome"),
        keywords=("expense", "expenses", "reimbursement"),
        lines=("Open the Concur tab, not a new window.", 'Expense type is always "Travel - Other".'),
    )


def test_claude_style_block_description_and_unknown_list_keys_load():
    text = (
        "---\nname: mail-replies\ndescription: |\n  Replying to mail\n  in the house style\n"
        "allowed-tools:\n  - Read\n  - Grep\nlicense: MIT\nmetadata:\n  apps: [Mail]\n  version: 2\n---\nBe brief.\n"
    )
    s = parse_skill(text, "mail-replies")
    assert s.description == "Replying to mail in the house style" and s.apps == ("Mail",) and s.keywords == ()


def test_crlf_bom_and_quotes_parse_like_plain():
    md = skill_md(description='"Quoted, with comma"', meta="  keywords: 'e-mail', \"c++\"\n")
    s = parse_skill("\ufeff" + md.replace("\n", "\r\n"), "expense-reports")
    assert s.description == "Quoted, with comma" and s.keywords == ("e-mail", "c++") and s.lines == ("Do it.",)


def test_duplicate_apps_and_keywords_are_dropped_and_empty_items_ignored():
    s = parse_skill(skill_md(meta="  apps: Mail, mail.app, ,Slack\n  keywords: Fax, fax\n"), "expense-reports")
    assert s.apps == ("Mail", "Slack") and s.keywords == ("Fax",)


@pytest.mark.parametrize(
    ("text", "folder", "reason"),
    [
        ("name: x\n", "x", "no frontmatter"),
        ("---\nname: x\n", "x", "not closed"),
        (skill_md(name=""), "expense-reports", "no name"),
        (skill_md(name="Expense_Reports"), "Expense_Reports", "lowercase letters, digits and hyphens"),
        (skill_md(name="a" * 65), "a" * 65, "lowercase letters, digits and hyphens"),
        (skill_md(), "other-folder", "does not match its folder"),
        (skill_md(description=""), "expense-reports", "no description"),
        (skill_md(description="d" * 1025), "expense-reports", "longer than 1024 characters"),
        (skill_md(meta="  version: 2\n"), "expense-reports", "never be used"),
        (
            skill_md(meta="  apps: " + ", ".join(f"A{i}" for i in range(11)) + "\n"),
            "expense-reports",
            "more than 10 apps",
        ),
        (
            skill_md(meta="  keywords: " + ", ".join(f"k{i}" for i in range(11)) + "\n"),
            "expense-reports",
            "more than 10 keywords",
        ),
        (skill_md(meta="  keywords: " + "k" * 65 + "\n"), "expense-reports", "longer than 64 characters"),
        (skill_md(meta="  apps: " + "A" * 257 + "\n"), "expense-reports", "app name"),
        (skill_md(body="\n\n"), "expense-reports", "no instructions"),
        (skill_md(body="x" * (MAX_BODY_CHARS + 1)), "expense-reports", f"longer than {MAX_BODY_CHARS} characters"),
        (skill_md(body="x\n" * (MAX_BODY_LINES + 1)), "expense-reports", f"longer than {MAX_BODY_LINES} lines"),
        ("---\nname: x\nthis is not a key\n---\nbody\n", "x", "is not 'key: value'"),
    ],
)
def test_bad_skills_are_refused_with_a_reason(text, folder, reason):
    with pytest.raises(SkillError, match=re.escape(reason)):
        parse_skill(text, folder)


def test_only_metadatas_own_fields_are_read_not_deeper_ones():
    meta = "  apps: Mail\n  extra:\n    keywords: payroll\n"
    assert parse_skill(skill_md(meta=meta), "expense-reports").keywords == ()
