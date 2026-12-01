"""Profile-scoped Markdown role definitions, independent of delegation routing."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from typing import Literal

from agent.named_agent_files import definition_directory
from agent.skill_utils import find_project_root
from hermes_cli.config_backend import read_config_doc_readonly
from hermes_constants import get_hermes_home
from hermes_yaml import YAMLError, safe_dump, safe_load

_NAME = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*\Z', re.ASCII)
_FRONTMATTER = re.compile(r'\A---[ \t]*\r?\n(.*?)^---[ \t]*\r?\n(.*)\Z', re.DOTALL | re.MULTILINE)
MAX_DEFINITION_BYTES = 32 * 1024
Source = Literal['user', 'project']


class AgentDefinitionError(ValueError):
    """A definition cannot be selected without guessing or downgrading."""


@dataclass(frozen=True)
class AgentDefinition:
    name: str
    description: str
    source: Source
    path: Path
    fingerprint: str
    instructions: str
    raw: str
    ignored_fields: tuple[str, ...]
    shadowed: bool = False

    def identity(self) -> dict[str, str]:
        return dict(name=self.name, source=self.source, path=str(self.path), fingerprint=self.fingerprint)

    def summary(self) -> dict:
        return {**self.identity(), 'description': self.description, 'shadowed': self.shadowed,
                'ignored_fields': list(self.ignored_fields)}


@dataclass(frozen=True)
class AgentIssue:
    path: Path
    message: str


@dataclass(frozen=True)
class AgentCatalog:
    entries: tuple[AgentDefinition, ...]
    issues: tuple[AgentIssue, ...]


def _validate_name(value: object) -> str:
    if not isinstance(value, str) or len(value) > 64 or not _NAME.fullmatch(value):
        raise AgentDefinitionError('Agent name must be a lowercase slug (letters, digits, hyphens), not a path.')
    return value


def _read(directory, filename: str) -> str:
    try:
        payload = directory.read(filename, MAX_DEFINITION_BYTES + 1)
        if len(payload) > MAX_DEFINITION_BYTES:
            raise AgentDefinitionError(f'Definition exceeds the {MAX_DEFINITION_BYTES}-byte limit; nothing was truncated.')
        return payload.decode('utf-8')
    except (OSError, UnicodeError) as exc:
        raise AgentDefinitionError('Definition must be a readable regular UTF-8 Markdown file; links are not allowed.') from exc


def _parse(path: Path, source: Source, raw: str, *, shadowed: bool = False) -> AgentDefinition:
    parsed = _FRONTMATTER.fullmatch(raw)
    if not parsed:
        raise AgentDefinitionError('Expected YAML frontmatter and a Markdown body.')
    try:
        meta = safe_load(parsed[1])
    except (YAMLError, RecursionError, ValueError) as exc:
        raise AgentDefinitionError('Invalid YAML frontmatter.') from exc
    if not isinstance(meta, Mapping) or any(not isinstance(key, str) for key in meta):
        raise AgentDefinitionError('Frontmatter must be a mapping with string keys.')
    name = _validate_name(meta.get('name'))
    if path.name != f'{name}.md':
        raise AgentDefinitionError('Frontmatter name must match the Markdown filename.')
    description = meta.get('description')
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        raise AgentDefinitionError('Expected a nonempty description of at most 1024 characters.')
    if not parsed[2].strip():
        raise AgentDefinitionError('Agent instructions are empty.')
    return AgentDefinition(name, description.strip(), source, path, sha256(raw.encode()).hexdigest(),
                           parsed[2], raw, tuple(sorted(meta.keys() - {'name', 'description'})), shadowed)


def _project_root(home: Path, cwd: Path | None) -> Path | None:
    root = find_project_root(cwd)
    if root is None:
        return None
    config = home / 'config.yaml'
    if not config.is_file():
        return None
    try:
        document = read_config_doc_readonly(config)
    except (OSError, YAMLError, ValueError):
        return None  # An unreadable authorization file never grants project trust.
    section = document.get('agents') if isinstance(document, Mapping) else None
    dirs = section.get('trusted_project_dirs') if isinstance(section, Mapping) else None
    if not isinstance(dirs, list):
        return None
    return root if str(root) in dirs else None


def _roots(home: Path, cwd: Path | None, *, include_project: bool) -> list[tuple[Source, Path]]:
    result: list[tuple[Source, Path]] = [('user', home / 'agents')]
    project = _project_root(home, cwd) if include_project else None
    if project is not None:
        result.append(('project', project / '.hermes' / 'agents'))
    return result



def agent_catalog(*, home: Path | None = None, cwd: Path | None = None,
                  include_project: bool = True) -> AgentCatalog:
    home = Path(home or get_hermes_home()).resolve()
    entries: list[AgentDefinition] = []
    issues: list[AgentIssue] = []
    names: set[str] = set()
    for source, directory in _roots(home, cwd, include_project=include_project):
        try:
            with definition_directory(directory) as opened:
                for filename in sorted(name for name in opened.names() if name.lower().endswith('.md')):
                    path = directory / filename
                    shadowed = path.stem in names
                    if filename.endswith('.md'):
                        names.add(path.stem)  # A broken exact-name higher-priority definition never falls through.
                    try:
                        entries.append(_parse(path, source, _read(opened, filename), shadowed=shadowed))
                    except AgentDefinitionError as exc:
                        issues.append(AgentIssue(path, str(exc)))
        except FileNotFoundError:
            continue
        except OSError as exc:
            issues.append(AgentIssue(directory, f'Cannot open the agent directory safely: {exc.strerror or exc}'))
    return AgentCatalog(tuple(entries), tuple(issues))


def resolve_agent(name: object, *, home: Path | None = None, cwd: Path | None = None,
                  include_project: bool = True) -> AgentDefinition:
    name = _validate_name(name)
    home = Path(home or get_hermes_home()).resolve()
    for source, directory in _roots(home, cwd, include_project=include_project):
        path = directory / f'{name}.md'
        try:
            with definition_directory(directory) as opened:
                if path.name in opened.names():
                    return _parse(path, source, _read(opened, path.name))
        except FileNotFoundError:
            continue
        except (AgentDefinitionError, OSError) as exc:
            raise AgentDefinitionError(f"Agent '{name}' at {path}: {exc}") from exc
    raise AgentDefinitionError(f"Agent '{name}' is not available in this profile or a trusted project.")


def import_agent(path: Path, *, home: Path | None = None, name: str | None = None,
                 description: str | None = None) -> AgentDefinition:
    """Explicit CLI import; no automatic discovery under .claude/ or arbitrary launch path."""
    with definition_directory(path.parent.resolve()) as opened:
        raw = _read(opened, path.name)
    if name is not None or description is not None:
        if _FRONTMATTER.fullmatch(raw) or name is None or description is None:
            raise AgentDefinitionError('Provide both metadata fields only when importing plain Markdown.')
        filename = _validate_name(name)
        raw = '---\n' + safe_dump({'name': filename, 'description': description}) + '---\n' + raw
    else:
        filename = _validate_name(path.stem)
    if len(raw.encode()) > MAX_DEFINITION_BYTES:
        raise AgentDefinitionError('Imported definition exceeds the byte limit.')
    home = Path(home or get_hermes_home()).resolve()
    dest = home / 'agents' / f'{filename}.md'
    entry = _parse(dest, 'user', raw)
    try:
        with definition_directory(dest.parent, create=True) as opened:
            opened.write_new(dest.name, raw.encode())
    except FileExistsError as exc:
        raise AgentDefinitionError(f'Agent already exists: {dest}') from exc
    return entry
