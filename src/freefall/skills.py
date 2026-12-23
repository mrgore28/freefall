"""Skills: longer instructions the user writes for chosen apps or kinds of task.

"How we file an expense report in Concur" is too long for a per-app note. A
skill is a folder in the data folder, ~/.freefall/skills/<name>/SKILL.md, in
the Agent Skills format (a name and a description in the frontmatter, then the
instructions), so the same file can be used by other agents. Freefall reads
two more fields under `metadata:`, where that format keeps its own: `apps`,
the apps the skill is for, and `keywords`, words in the task. A skill reaches
the model only on a turn whose app or task it names (`rank`), at most
PER_TURN at a time, and never the run log. Skills are the user's own files,
capped so they cannot crowd the prompt; a broken one is skipped, never a
failed task. They never change the safety rules: the prompt says so, and the
gate, confirmations and modes do not read them at all.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from .app_notes import MAX_APP_NAME, app_key

DIR_NAME = "skills"
SKILL_FILE = "SKILL.md"
MAX_SKILLS = 20  # loaded; more are skipped, by folder name
MAX_NAME = 64  # the Agent Skills limit
MAX_DESCRIPTION = 1024  # the Agent Skills limit
SHOWN_DESCRIPTION = 200  # how much of it the prompt shows
MAX_APPS = 10
MAX_KEYWORDS = 10
MAX_KEYWORD = 64
MAX_BODY_CHARS = 1500
MAX_BODY_LINES = 40
MAX_FILE_BYTES = 16 * 1024  # a larger SKILL.md is skipped unread
PER_TURN = 2

_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_KEY = re.compile(r"([A-Za-z][\w-]*):\s*(.*)")
_BLOCK = frozenset({"|", ">", "|-", ">-", "|+", ">+"})


class SkillError(ValueError):
    """Why a skill is skipped: `freefall skills check` shows the message."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str  # one line
    apps: tuple[str, ...]
    keywords: tuple[str, ...]
    lines: tuple[str, ...]  # the instructions, stripped, without blank lines; the prompt makes them plain


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _value(raw: str, head: list[str], i: int, indent: int) -> tuple[str, int]:
    """A field's value and the index of the line after it: a block value
    (`|`, `>`) is the more indented lines that follow, joined with spaces."""
    raw = raw.strip()
    if raw in _BLOCK:
        parts = []
        while i < len(head) and (not head[i].strip() or _indent(head[i]) > indent):
            if head[i].strip():
                parts.append(head[i].strip())
            i += 1
        return " ".join(parts), i
    return _unquote(raw), i


def _frontmatter(text: str) -> tuple[dict[str, str], dict[str, str], str]:
    """(top-level fields, fields under metadata, the text after the
    frontmatter). A strict subset of YAML, enough for skill files: `key: value`
    lines, block values, and one level under `metadata:`. Lines under any other
    key (allowed-tools lists, for example) are not read."""
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if lines[0].rstrip() != "---":
        raise SkillError("no frontmatter (the file must start with ---)")
    end = next((n for n in range(1, len(lines)) if lines[n].rstrip() == "---"), None)
    if end is None:
        raise SkillError("frontmatter is not closed with ---")
    head = lines[1:end]
    top: dict[str, str] = {}
    meta: dict[str, str] = {}
    current = None
    meta_indent = None
    i = 0
    while i < len(head):
        line = head[i]
        i += 1  # also the line's number, counted from 1 after the opening ---
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = _indent(line)
        if indent == 0 and not stripped.startswith("-"):
            match = _KEY.fullmatch(line.rstrip())
            if not match:
                raise SkillError(f"frontmatter line {i} is not 'key: value'")
            current = match.group(1)
            top[current], i = _value(match.group(2), head, i, indent)
            meta_indent = None
        elif current == "metadata" and (meta_indent is None or indent == meta_indent):
            match = _KEY.fullmatch(stripped)
            if match:
                meta_indent = indent  # metadata's own fields; deeper ones are not read
                meta[match.group(1)], i = _value(match.group(2), head, i, indent)
    return top, meta, "\n".join(lines[end + 1 :])


def _items(raw: str, key: Callable[[str], str]) -> tuple[str, ...]:
    """A comma-separated list ("Safari, Google Chrome", also in [ ]), without
    empty items or repeats (compared by `key`), first spelling kept."""
    raw = raw.strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    out: list[str] = []
    seen: set[str] = set()
    for item in raw.split(","):
        item = _unquote(item)
        k = key(item)
        if k and k not in seen:
            seen.add(k)
            out.append(item)
    return tuple(out)


def parse_skill(text: str, folder: str) -> Skill:
    """The skill in a SKILL.md's text, found in the folder `folder`; raises
    SkillError, saying why, for anything Freefall would not use."""
    top, meta, body = _frontmatter(text)
    name = top.get("name", "")
    if not name:
        raise SkillError("no name")
    if len(name) > MAX_NAME or not _NAME.fullmatch(name):
        raise SkillError(f"name must be lowercase letters, digits and hyphens, at most {MAX_NAME} characters")
    if name != folder:
        raise SkillError(f"name '{name}' does not match its folder '{folder}'")
    description = " ".join(top.get("description", "").split())
    if not description:
        raise SkillError("no description")
    if len(description) > MAX_DESCRIPTION:
        raise SkillError(f"description is longer than {MAX_DESCRIPTION} characters")
    apps = _items(meta.get("apps", ""), app_key)
    keywords = _items(meta.get("keywords", ""), str.casefold)
    if not apps and not keywords:
        raise SkillError("no metadata.apps or metadata.keywords, so it would never be used")
    if len(apps) > MAX_APPS:
        raise SkillError(f"more than {MAX_APPS} apps")
    if any(len(app) > MAX_APP_NAME or not app.isprintable() for app in apps):
        raise SkillError(f"app name must be printable and at most {MAX_APP_NAME} characters")
    if len(keywords) > MAX_KEYWORDS:
        raise SkillError(f"more than {MAX_KEYWORDS} keywords")
    if any(len(keyword) > MAX_KEYWORD for keyword in keywords):
        raise SkillError(f"a keyword is longer than {MAX_KEYWORD} characters")
    body = body.strip()
    if not body:
        raise SkillError("no instructions after the frontmatter")
    if len(body) > MAX_BODY_CHARS:
        raise SkillError(f"instructions are longer than {MAX_BODY_CHARS} characters")
    if len(body.splitlines()) > MAX_BODY_LINES:
        raise SkillError(f"instructions are longer than {MAX_BODY_LINES} lines")
    lines = tuple(line.strip() for line in body.splitlines() if line.strip())
    return Skill(name=name, description=description, apps=apps, keywords=keywords, lines=lines)
