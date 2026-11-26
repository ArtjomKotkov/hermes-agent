"""Derive a separate interactive chat from an authorized parent snapshot."""
from pathlib import Path

from persistence.core.errors import AuthorityRefusal


def worker_launch_params(parent_id, parent, params):
    if not parent_id or not parent_id.strip():
        raise AuthorityRefusal('invalid_params', field='session_id')
    if parent.get('archived') is not False:
        raise AuthorityRefusal('not_found', field='session_id')
    if not isinstance(params['request_id'], str) or not params['request_id'].strip():
        raise AuthorityRefusal('invalid_params', field='request_id')
    if not isinstance(params['title'], str):
        raise AuthorityRefusal('invalid_params', field='title')
    title = ' '.join(params['title'].split())
    if not title:
        raise AuthorityRefusal('invalid_params', field='title')
    cwd = parent.get('cwd')
    # Keep the gateway's original path spelling for lexical project matching.
    if not cwd or not Path(cwd).is_absolute() or not Path(cwd).is_dir():
        raise AuthorityRefusal('worker_parent_no_workspace', field='session_id')
    model, provider = parent.get('model'), parent.get('provider')
    if not model or not provider or provider == 'auto':
        raise AuthorityRefusal('worker_parent_no_model', field='session_id')
    original = parent.get('launch_request') or {}
    launch = {'title': title, 'request_id': params['request_id'], 'source': 'gui',
              'cwd': cwd, 'row_cwd': cwd, 'cwd_explicit': True, 'model': model,
              'provider': provider, 'orchestrator_session_id': parent_id}
    if reasoning := parent.get('reasoning_effort', original.get('reasoning')):
        launch['reasoning'] = reasoning
    if (tier := parent.get('service_tier', original.get('service_tier'))) is not None:
        launch['service_tier'] = tier
    return launch
