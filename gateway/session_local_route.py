"""``-m <alias | provider:model | provider/model>`` at ``session.create``, resolved by the owner."""
from __future__ import annotations


DECLARED_LAUNCH_ROUTE = '_declared_launch_route'


def resolve_launch_route(params: dict, config: dict, *, provenance: dict | None = None) -> dict:
    """Return ``params`` with an explicit launch model decoded the way every other startup path does.

    The client sends the raw ``-m`` string; the authority owns the profile whose ``model_aliases:``
    / ``providers:`` define it. Unresolved, the alias name becomes the model sent to the profile
    DEFAULT provider, and the alias's own endpoint/key are never used (#103933/#107191/#109440).
    Same owner as HermesCLI / oneshot / the TUI factory: ``resolve_startup_model_route``. A plain
    model id (no alias, no qualifier) is returned untouched; explicit ``--base-url``/``--api-key``
    launches already carry their route.
    """
    model = params.get('model')
    if (not isinstance(model, str) or not model.strip() or 'base_url' in params or 'api_key' in params
            or 'openrouter_alias' in params):
        return params
    from hermes_cli.model_switch import resolve_startup_model_route
    model_cfg = config.get('model')
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    explicit_provider = str(params.get('provider') or '').strip()
    route = resolve_startup_model_route(
        model, explicit_provider=explicit_provider,
        current_provider=(explicit_provider or str(model_cfg.get('provider') or '')).strip().lower(),
        user_providers=config.get('providers'), custom_providers=config.get('custom_providers'),
        alias_config=config)  # this snapshot's aliases, not a cache keyed on config.yaml alone
    if route is None:
        return params
    resolved = dict(params, model=route.model)
    if route.provider:
        resolved['provider'] = route.provider
    if route.base_url:
        resolved['base_url'] = route.base_url
    if route.api_key:
        # An alias key is a launch key: authority memory only, revoked by restart (bind_launch_key).
        resolved['api_key'] = route.api_key
    if provenance is not None and route.declared_provider:
        provenance[DECLARED_LAUNCH_ROUTE] = [route.model, route.provider, resolved['base_url'], route.declared_provider]
    return resolved


def declared_launch_provider(config: dict, model: str | None, runtime: dict) -> str | None:
    """The declaration is provenance, never a request to resolve another provider's key."""
    from hermes_cli.route_identity import normalize_route_base_url

    saved = config.get(DECLARED_LAUNCH_ROUTE)
    if not isinstance(saved, list) or len(saved) != 4:
        return None
    saved_model, saved_provider, saved_url, declared = saved
    if (declared == 'openrouter' and saved_model == model and saved_provider == runtime.get('provider')
            and saved_url and normalize_route_base_url(saved_url) == normalize_route_base_url(runtime.get('base_url'))):
        return declared
    return None
