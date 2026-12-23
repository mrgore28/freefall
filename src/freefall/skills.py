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

import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class Skipped:
    folder: str  # its folder in the skills folder
    reason: str


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _value(raw: str, head: list[str], i: int, indent: int) -> tuple[str, int]:
    """A field's value and the index of the line after it: a block value
    (`|`, `>`) is the more indented lines that follow, joined with spaces; an
    empty value followed by `- item` lines is those items, joined with commas."""
    raw = raw.strip()
    if not raw:
        items, j = [], i
        while j < len(head):
            line = head[j].strip()
            if line and not line.startswith("#"):
                if not line.startswith("-") or line.startswith("---") or _indent(head[j]) < indent:
                    break
                items.append(line[1:].strip())
            j += 1
        return (", ".join(items), j) if items else ("", i)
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
    for field, items in (("apps", apps), ("keywords", keywords)):
        if field in meta and not items:  # written, but not in a form read here: never guess what it meant
            raise SkillError(f"metadata.{field} is empty (write it as {field}: a, b, or as - item lines)")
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


def rank(skill: Skill, app: str | None, task: str) -> int | None:
    """How specifically `skill` fits a turn in `app` (None: not known) for
    `task`: 0 when its apps and keywords both match, 1 when its apps match (it
    has no keywords), 2 when a keyword matches (it has no apps), None when it
    does not apply. With both, both must match, so a skill for Mail never
    reaches Mailspring because the task says "email". Apps compare as per-app
    notes do; keywords are whole words or phrases, case ignored."""
    app_hit = app is not None and app_key(app) in {app_key(a) for a in skill.apps}
    word_hit = any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", task, re.IGNORECASE) for k in skill.keywords)
    if skill.apps and skill.keywords:
        return 0 if app_hit and word_hit else None
    if skill.apps:
        return 1 if app_hit else None
    if skill.keywords:
        return 2 if word_hit else None
    return None


def _read_skill(folder: Path) -> Skill | Skipped:
    """The skill in `folder`, or why it is skipped. Opened without blocking
    and read only if it is a regular file: a named pipe there would otherwise
    stop the brain until something wrote to it."""
    path = folder / SKILL_FILE
    try:
        # O_BINARY: Windows would otherwise turn CRLF into LF and stop at Ctrl-Z
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    except FileNotFoundError:
        return Skipped(folder.name, f"no {SKILL_FILE}")
    except OSError as exc:
        return Skipped(folder.name, f"cannot read {SKILL_FILE}: {exc.strerror or exc}")
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            return Skipped(folder.name, f"cannot read {SKILL_FILE}: not a regular file")
        data = f.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        return Skipped(folder.name, f"{SKILL_FILE} is larger than {MAX_FILE_BYTES // 1024} KiB")
    try:
        return parse_skill(data.decode("utf-8"), folder.name)
    except UnicodeDecodeError:
        return Skipped(folder.name, f"{SKILL_FILE} is not UTF-8 text")
    except SkillError as exc:
        return Skipped(folder.name, str(exc))


class Skills:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()

    @classmethod
    def in_data_dir(cls, data_dir: str | Path) -> Skills:
        return cls(Path(data_dir).expanduser() / DIR_NAME)

    def load(self) -> tuple[list[Skill], list[Skipped]]:
        """The skills Freefall uses, by folder name, and the folders it skips
        with the reason. Never raises: an unreadable folder means no skills,
        and an unreadable skill is skipped without hiding the others."""
        loaded: list[Skill] = []
        skipped: list[Skipped] = []
        try:
            if not self.root.is_dir():
                return loaded, skipped
            folders = sorted(self.root.iterdir())
        except OSError:
            return loaded, skipped  # the skills folder cannot be listed
        for folder in folders:
            if folder.name.startswith("."):
                continue
            try:
                if not folder.is_dir():
                    continue
                found = _read_skill(folder)
            except OSError as exc:  # its folder cannot be searched, for example
                found = Skipped(folder.name, f"cannot read {SKILL_FILE}: {exc.strerror or exc}")
            if isinstance(found, Skill) and len(loaded) >= MAX_SKILLS:
                found = Skipped(
                    folder.name, f"more than {MAX_SKILLS} skills: only the first {MAX_SKILLS} by folder name are used"
                )
            (loaded if isinstance(found, Skill) else skipped).append(found)
        return loaded, skipped

    def for_turn(self, app: str | None, task: str) -> list[Skill]:
        """Up to PER_TURN skills for a turn in `app` for `task`, the most
        specific first, then by name. Never raises."""
        try:
            ranked = [(r, skill.name, skill) for skill in self.load()[0] if (r := rank(skill, app, task)) is not None]
            return [skill for _, _, skill in sorted(ranked, key=lambda x: x[:2])][:PER_TURN]
        except Exception:  # a skill is the user's own file: it never fails the task it was written to help
            return []
