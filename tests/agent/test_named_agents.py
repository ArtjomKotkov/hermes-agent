from pathlib import Path

import pytest

from agent.named_agents import AgentDefinitionError, agent_catalog, import_agent, resolve_agent


def define(root: Path, name: str, body: str, metadata: str = '') -> Path:
    root.mkdir(parents=True, exist_ok=True)
    file = root / f'{name}.md'
    file.write_text(f'---\nname: {name}\ndescription: An isolated test agent\n{metadata}---\n{body}', encoding='utf-8')
    return file


def test_project_definition_requires_its_own_trust_and_cannot_override_user(tmp_path):
    home, repo = tmp_path / 'home', tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    own = define(home / 'agents', 'reviewer', 'User instructions.\n')
    define(repo / '.hermes/agents', 'reviewer', 'Shadow instructions.\n')
    private = define(repo / '.hermes/agents', 'project-reviewer', 'Project instructions.\n')
    (home / 'config.yaml').write_text(f'skills:\n  trusted_project_dirs: [{repo}]\n', encoding="utf-8")
    assert resolve_agent('reviewer', home=home, cwd=repo).path == own
    with pytest.raises(AgentDefinitionError, match='project-reviewer'):
        resolve_agent('project-reviewer', home=home, cwd=repo)
    (home / 'config.yaml').write_text(f'agents:\n  trusted_project_dirs: [{repo}]\n', encoding="utf-8")
    catalog = agent_catalog(home=home, cwd=repo)
    assert {(entry.name, entry.source, entry.shadowed) for entry in catalog.entries} == {
        ('reviewer', 'user', False), ('reviewer', 'project', True), ('project-reviewer', 'project', False),
    }
    profile = resolve_agent('project-reviewer', home=home, cwd=repo)
    assert profile.path == private
    assert profile.instructions == 'Project instructions.\n'


def test_invalid_and_escaping_definitions_are_diagnosed(tmp_path):
    home = tmp_path / 'profile'
    (home / 'agents').mkdir(parents=True)
    outside = define(tmp_path, 'external', 'SENSITIVE')
    (home / 'agents/external.md').symlink_to(outside)
    bad = define(home / 'agents', 'broken', 'instructions', 'name: wrong\n')
    catalog = agent_catalog(home=home)
    assert not catalog.entries
    assert {issue.path for issue in catalog.issues} == {bad, home / 'agents/external.md'}
    for name in ('../outside', str(outside), 'external', 'broken'):
        with pytest.raises(AgentDefinitionError):
            resolve_agent(name, home=home)


def test_explicit_import_preserves_body_and_ignores_permissions_and_model(tmp_path):
    original = define(tmp_path / '.claude/agents', 'custom-review', '\nRead the entire diff.\n\n', 'tools: [Bash]\nmodel: opus\n')
    home = tmp_path / 'profile'
    entry = import_agent(original, home=home)
    assert entry.instructions == '\nRead the entire diff.\n\n'
    assert entry.ignored_fields == ('model', 'tools')
    assert entry.raw == original.read_text(encoding="utf-8-sig")
    assert resolve_agent('custom-review', home=home).fingerprint == entry.fingerprint
    with pytest.raises(AgentDefinitionError, match='already exists'):
        import_agent(original, home=home)
    plain = tmp_path / 'role.md'
    plain.write_bytes(b'Instructions.\r\n\r\n')
    imported = import_agent(plain, home=home, name='plain', description='An existing role')
    assert imported.instructions == 'Instructions.\r\n\r\n'


def test_role_over_limit_is_not_truncated(tmp_path):
    define(tmp_path / 'agents', 'huge', 'word ' * 100_000)
    with pytest.raises(AgentDefinitionError, match='limit'):
        resolve_agent('huge', home=tmp_path)


def test_launch_requires_exact_directory_entry_even_on_case_insensitive_disk(tmp_path):
    home = tmp_path / 'profile'
    role = define(home / 'agents', 'reviewer', 'Instructions.\n')
    upper = role.with_name('Reviewer.md')
    role.rename(upper)
    assert not agent_catalog(home=home).entries
    with pytest.raises(AgentDefinitionError, match='not available'):
        resolve_agent('reviewer', home=home)


def test_import_creates_private_file_and_never_overwrites(tmp_path):
    import os
    import stat
    source = define(tmp_path / 'source', 'reviewer', 'Instructions.\n')
    home = tmp_path / 'profile'
    if os.name != 'nt':
        entry = import_agent(source, home=home)
        assert stat.S_IMODE(entry.path.stat().st_mode) == 0o600
    else:
        entry = import_agent(source, home=home)
    with pytest.raises(AgentDefinitionError, match='already exists'):
        import_agent(source, home=home)
    assert entry.path.read_text(encoding="utf-8-sig") == source.read_text(encoding="utf-8-sig")
