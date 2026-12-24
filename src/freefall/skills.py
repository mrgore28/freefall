"""Skills: longer instructions the user writes for chosen apps or kinds of task.

"How we file an expense report in Concur" is too long for a per-app note. A
skill is a folder in the data folder, ~/.freefall/skills/<name>/SKILL.md, in
the Agent Skills format (a name and a description in YAML frontmatter, then
the instructions), so the same file can be used by other agents. Freefall reads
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

import yaml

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
_OURS = frozenset({"apps", "keywords"})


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


def _frontmatter(text: str) -> tuple[dict, str]:
    """(the frontmatter's fields, the text after it). The frontmatter is YAML,
    read with BaseLoader: every value is text, a list or a mapping, and
    nothing YAML could construct (numbers, dates, objects) is made."""
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if lines[0].rstrip() != "---":
        raise SkillError("no frontmatter (the file must start with ---)")
    end = next((n for n in range(1, len(lines)) if lines[n].rstrip() == "---"), None)
    if end is None:
        raise SkillError("frontmatter is not closed with ---")
    try:
        fields = yaml.load(
            "\n".join(lines[1:end]), Loader=yaml.BaseLoader
        )  # not safe_load: values stay text (yes is not True)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark else ""
        why = getattr(exc, "problem", None) or str(exc).splitlines()[0]
        raise SkillError(f"frontmatter is not valid YAML{where}: {why}") from None
    except RecursionError:  # PyYAML recurses once per level; else one file would stop every skill
        raise SkillError("frontmatter is nested too deeply") from None
    if not isinstance(fields, dict | None):
        raise SkillError("frontmatter is not 'key: value' lines")
    return fields or {}, "\n".join(lines[end + 1 :])


def _items(meta: dict, field: str, key: Callable[[str], str]) -> tuple[str, ...]:
    """metadata.<field>, a comma-separated string ("Safari, Google Chrome") or
    a YAML list, without empty items or repeats (compared by `key`), first
    spelling kept."""
    value = meta.get(field, "")
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise SkillError(f"metadata.{field} must be a list (write it as {field}: a, b, or as - item lines)")
    out: list[str] = []
    seen: set[str] = set()
    for item in map(str.strip, value):
        k = key(item)
        if k and k not in seen:
            seen.add(k)
            out.append(item)
    return tuple(out)


def parse_skill(text: str, folder: str) -> Skill:
    """The skill in a SKILL.md's text, found in the folder `folder`; raises
    SkillError, saying why, for anything Freefall would not use."""
    fields, body = _frontmatter(text)
    meta = fields.get("metadata") or {}
    if not isinstance(meta, dict):
        raise SkillError("metadata must be 'key: value' lines")
    stray = [k for k in fields if k.casefold() in _OURS] + [k for k in meta if k.casefold() in _OURS and k not in _OURS]
    if stray:  # refused, never dropped: a skill that lost its apps would reach every app
        raise SkillError(f"'{stray[0]}' is not read: write apps and keywords in lowercase under metadata:")
    for field in ("name", "description"):
        if not isinstance(fields.get(field, ""), str):
            raise SkillError(f"{field} must be text")
    name = fields.get("name", "")
    if not name:
        raise SkillError("no name")
    if len(name) > MAX_NAME or not _NAME.fullmatch(name):
        raise SkillError(f"name must be lowercase letters, digits and hyphens, at most {MAX_NAME} characters")
    if name != folder:
        raise SkillError(f"name '{name}' does not match its folder '{folder}'")
    description = " ".join(fields.get("description", "").split())
    if not description:
        raise SkillError("no description")
    if len(description) > MAX_DESCRIPTION:
        raise SkillError(f"description is longer than {MAX_DESCRIPTION} characters")
    apps = _items(meta, "apps", app_key)
    keywords = _items(meta, "keywords", str.casefold)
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
    numbered = [(n, " ".join(line.split())) for n, line in enumerate(body.splitlines(), 1) if line.strip()]
    if len(numbered) > MAX_BODY_LINES:  # blank lines never reach the model, so they do not count
        raise SkillError(f"instructions are longer than {MAX_BODY_LINES} lines")
    lines = tuple(line for _, line in numbered)
    texts = [("description", description), *(("a keyword", k) for k in keywords)]
    for where, text in texts + [(f"line {n} of the instructions", line) for n, line in numbered]:
        hidden = next((ch for ch in text if not ch.isprintable()), None)
        if hidden:  # it would reach the model unseen, or drive the terminal in `freefall skills`
            raise SkillError(f"{where} has a hidden or control character (U+{ord(hidden):04X})")
    from .brain.prompt import plain_note  # not at the top: brain.prompt imports this module

    if not any(map(plain_note, lines)):  # else it would take one of the PER_TURN places and send nothing
        raise SkillError("no instructions left once markers such as ``` and --- are removed")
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
                if folder.name.isprintable():
                    found = _read_skill(folder)
                else:  # its name is printed by `freefall skills check`
                    found = Skipped(ascii(folder.name), "folder name has a hidden or control character")
            except OSError as exc:  # its folder cannot be searched, for example
                found = Skipped(folder.name, f"cannot read {SKILL_FILE}: {exc.strerror or exc}")
            if isinstance(found, Skill) and len(loaded) >= MAX_SKILLS:
                found = Skipped(
                    folder.name, f"more than {MAX_SKILLS} skills: only the first {MAX_SKILLS} by folder name are used"
                )
            if isinstance(found, Skill):
                loaded.append(found)
            else:
                skipped.append(found)
        return loaded, skipped

    def for_turn(self, app: str | None, task: str) -> list[Skill]:
        """Up to PER_TURN skills for a turn in `app` for `task`, the most
        specific first, then by name. Never raises."""
        try:
            ranked = [(r, skill.name, skill) for skill in self.load()[0] if (r := rank(skill, app, task)) is not None]
            return [skill for _, _, skill in sorted(ranked, key=lambda x: x[:2])][:PER_TURN]
        except Exception:  # a skill is the user's own file: it never fails the task it was written to help
            return []
