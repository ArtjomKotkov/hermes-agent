"""Role catalog RPCs use the owning session, not the caller's filesystem path."""

from types import SimpleNamespace


def test_catalog_reads_owner_profile_and_trusted_cwd_only(tmp_path, monkeypatch):
    from tui_gateway import server

    home, repo = tmp_path / 'profile', tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    roles = repo / '.hermes/agents'
    roles.mkdir(parents=True)
    raw = '---\nname: reviewer\ndescription: Project reviewer\n---\nExact system prompt.\n'
    (roles / 'reviewer.md').write_text(raw, encoding="utf-8")
    home.mkdir()
    (home / 'config.yaml').write_text(f'agents:\n  trusted_project_dirs: [{repo}]\n', encoding="utf-8")
    transport, stranger = [SimpleNamespace(write=lambda _: True) for _ in range(2)]
    owner = {'cwd': str(repo), 'profile_home': str(home), 'transport': transport}
    monkeypatch.setattr(server, '_sessions', {'ui': owner})

    def call(method, via=transport, **params):
        return server.dispatch({'id': 1, 'method': method, 'params': {'session_id': 'ui', **params}}, transport=via)

    listed = call('subagent.definitions.list')['result']
    assert listed['definitions'][0]['source'] == 'project'
    assert 'raw' not in listed['definitions'][0]
    shown = call('subagent.definitions.show', name='reviewer')['result']
    assert shown['raw'] == raw
    assert 'error' in call('subagent.definitions.show', via=stranger, name='reviewer')
    assert 'error' in call('subagent.definitions.show', name='../reviewer')
