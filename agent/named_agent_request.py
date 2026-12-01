"""Fail-closed admission and final transport boundary for named-agent instructions."""

import logging
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

from agent.named_agents import AgentDefinitionError
from utils import base_url_host_matches

logger = logging.getLogger(__name__)


class NamedAgentRequestError(AgentDefinitionError):
    """A local refusal, not a provider failure to retry or fail over."""


def _require_query_free(base_url: Any, *parameters: Any) -> None:
    # The SDK may split a query out of base_url and add it only to the final wire URL.
    if ('?' in str(base_url or '').partition('#')[0]
            or any(isinstance(value, Mapping) and value for value in parameters)):
        raise NamedAgentRequestError('Named agents do not support endpoint query parameters; the effective route cannot be verified.')


def require_configured_endpoint(base_url: Any) -> None:
    """Refuse before a route resolver can log or interpolate the original URL."""
    _require_query_free(base_url)


def require_primary_query_free(agent: Any) -> None:
    """Check both views of an endpoint; inheritance may copy only the normalized URL."""
    kwargs = getattr(agent, '_client_kwargs', None)
    _require_query_free(getattr(agent, 'base_url', None),
                        kwargs.get('default_query') if isinstance(kwargs, Mapping) else None,
                        getattr(getattr(agent, 'client', None), 'default_query', None))


def require_system_route(provider=None, base_url=None, api_mode=None, acp_command=None) -> None:
    from hermes_cli.runtime_provider_backends import _is_external_process_provider

    if (isinstance(acp_command, str) and acp_command
            or str(base_url or '').lower().startswith(('acp://', 'acp+tcp://'))
            or _is_external_process_provider(provider if isinstance(provider, str) else '')):
        raise NamedAgentRequestError('Named agents require a system-instruction channel; ACP routes are not supported.')
    if api_mode == 'codex_app_server' or provider == 'moa':
        raise NamedAgentRequestError('This route cannot verify the system instructions and context window of a named agent.')
    _require_query_free(base_url)


def require_child_route(agent: Any) -> None:
    require_system_route(agent.provider, agent.base_url, agent.api_mode, getattr(agent, 'acp_command', None))
    require_primary_query_free(agent)


def _route_identity(runtime: Any) -> tuple:
    return (getattr(runtime, 'model', None), getattr(runtime, 'provider', None),
            str(getattr(runtime, 'base_url', '') or '').rstrip('/'), getattr(runtime, 'api_mode', None))


def _is_openrouter_route(provider: str, base_url: str, declared_provider: str | None) -> bool:
    return 'openrouter' in (provider, declared_provider) or base_url_host_matches(base_url, 'openrouter.ai')


def _provider_id(value: Any) -> str:
    from hermes_cli.auth import _plugin_aliases

    if not isinstance(value, str):
        return ''
    name = value.strip().lower()
    # Match auth/runtime aliases, not the display catalogue's lossy OpenAI → OpenRouter mapping.
    return _plugin_aliases().get(name, name) if name and name != 'auto' else ''


def _declared_provider(agent: Any) -> str:
    return _provider_id(declared_provider_for_route(agent) or getattr(agent, 'requested_provider', None))


def declared_provider_for_route(agent: Any) -> str | None:
    recorded_route = getattr(agent, '_delegate_declared_route', None)
    declared = getattr(agent, '_delegate_declared_provider', None)
    if isinstance(declared, str) and (recorded_route is None or recorded_route == _route_identity(agent)):
        return declared
    return None


def remember_startup_provider_declaration(agent: Any, config: dict) -> None:
    """Keep OpenRouter identity for a configured alias resolved as host-bound Custom."""
    from hermes_cli.config import split_model_config_default
    from hermes_cli.model_switch import find_startup_direct_alias

    route = _route_identity(agent)
    if not getattr(agent, '_delegate_declared_provider', None) and route[1] == 'custom':
        model_cfg = config.get('model')
        default = (model_cfg.get('default') or model_cfg.get('model')) if isinstance(model_cfg, dict) else model_cfg
        configured_model, _ = split_model_config_default(default)
        alias = find_startup_direct_alias(configured_model, config)
        if (alias is not None and isinstance(alias.base_url, str) and alias.base_url
                and (alias.model, alias.base_url.rstrip('/')) == (route[0], route[2])
                and _provider_id(alias.provider) == 'openrouter'):
            agent._delegate_declared_provider = alias.provider
    if getattr(agent, '_delegate_declared_provider', None):
        # A later model/endpoint/provider/transport switch must not inherit this label.
        agent._delegate_declared_route = route


def _route_pin(route: tuple, config: dict, declared_provider: str, *, openrouter: bool) -> int | None:
    from hermes_cli.config import get_compatible_custom_providers, split_model_config_default
    from hermes_cli.model_switch import find_startup_direct_alias
    from hermes_cli.providers import custom_provider_aliases
    from hermes_cli.runtime_provider import _fallback_api_mode, _parse_api_mode
    from providers import get_provider_profile

    model, runtime_provider, base_url, api_mode = route
    provider = _provider_id(runtime_provider)
    if openrouter:
        # A mirror or a direct host can run as Custom. Neither can borrow a different provider's pin.
        pin_providers = {'openrouter'}
    else:
        pin_providers = {name for name in (provider, declared_provider) if name}
    entries = get_compatible_custom_providers(config)
    matches = [entry for entry in entries if str(entry.get('base_url', '')).rstrip('/') == base_url]
    matching_provider = [entry for entry in matches if pin_providers.intersection(
        _provider_id(alias) for alias in custom_provider_aliases(entry.get('name', ''), entry.get('provider_key', '')))]
    if not openrouter and provider == 'custom' and len(matches) == 1:
        matching_provider = matches  # the generic Custom runtime uses the sole exact endpoint entry
    def configured_api_mode(raw: Any) -> str | None:
        return _parse_api_mode(raw) if raw else _fallback_api_mode(provider, base_url, model, allow_network=False)

    model_config = config.get('model')
    entry = matching_provider[0] if len(matching_provider) == 1 else {}
    if isinstance(model_config, dict):
        configured_model, provider_hint = split_model_config_default(model_config.get('default'))
        alias = find_startup_direct_alias(configured_model, config)
        if alias is not None:
            configured_model, configured_provider = alias.model, _provider_id(alias.provider)
        else:
            configured_provider = _provider_id(provider_hint or model_config.get('provider'))
        if configured_provider not in pin_providers:
            configured_provider = ''
        profile = get_provider_profile(configured_provider) if configured_provider else None
        configured_url = str((alias.base_url if alias else model_config.get('base_url'))
                             or entry.get('base_url') or (profile.base_url if profile else '')).rstrip('/')
        configured_mode = model_config.get('api_mode') or model_config.get('transport') or entry.get('api_mode')
        pin = model_config.get('context_length')
        if (configured_model == model and configured_provider and base_url and configured_url == base_url
                and type(pin) is int and pin > 0 and configured_api_mode(configured_mode) == api_mode):
            return pin
    if entry:
        model_row = (entry.get('models') or {}).get(model, {})
        provider_pin = None if openrouter else entry.get('context_length')
        for pin in (model_row.get('context_length'), provider_pin):
            if type(pin) is int and pin > 0 and configured_api_mode(entry.get('api_mode')) == api_mode:
                return pin
    return None


def initial_openrouter_context_pin(agent: Any, config: dict) -> int | None:
    """Resolve the mandatory exact pin before any ordinary context lookup."""
    require_child_route(agent)
    route = _route_identity(agent)
    declared = _declared_provider(agent)
    if not _is_openrouter_route(_provider_id(route[1]), route[2], declared):
        return None
    limit = _route_pin(route, config, declared, openrouter=True)
    if limit is None:
        raise NamedAgentRequestError('Named agents require an explicitly configured context window for this OpenRouter model and route.')
    agent._named_verified_context = (route, limit)
    return limit


def _probe_chat_context(model: str, base_url: str, api_key: Any) -> int | None:
    """Exact Chat Completions evidence, never the ordinary fuzzy/alternate-path cache."""
    from agent import model_metadata_http
    from agent.model_metadata import _auth_headers, _extract_flat_context_length

    try:
        route = urlparse(base_url)
        if (route.scheme not in ('http', 'https') or not route.hostname or route.query or route.fragment
                or route.username is not None or route.password is not None):
            return None
        response = model_metadata_http.get(
            base_url + '/models', headers=_auth_headers(api_key), timeout=5.0,
            verify=model_metadata_http.resolve_verify(base_url),
        )
        response.raise_for_status()
        if not response.history:
            for row in response.json().get('data', []):
                if isinstance(row, dict) and row.get('id') == model:
                    return _extract_flat_context_length(row)
    except Exception:
        logger.debug('Exact named-agent window probe unavailable', exc_info=True)
    return None


def _route_context(agent: Any) -> int:
    unverified = 'Cannot verify the model context window for this named agent. Configure the window for this route or pick another model.'
    require_child_route(agent)
    compressor = agent.context_compressor
    route = _route_identity(agent)
    if route != _route_identity(compressor):
        raise NamedAgentRequestError(unverified)
    verified = getattr(agent, '_named_verified_context', None)
    if verified is None:
        from hermes_cli.config import load_config_readonly

        model, _, base_url, api_mode = route
        config = load_config_readonly()
        limit = initial_openrouter_context_pin(agent, config)
        if limit is None:
            limit = _route_pin(route, config, _declared_provider(agent), openrouter=False)
        if limit is None and api_mode == 'chat_completions':
            limit = _probe_chat_context(model, base_url, getattr(agent, 'api_key', ''))
        if type(limit) is not int or limit <= 0:
            raise NamedAgentRequestError(unverified)
        verified = agent._named_verified_context = (route, limit)
    if route != verified[0]:
        # Ordinary switch/fallback resolutions can reuse loose pins and unscoped caches.
        # They cannot transfer the checked named instructions to a different route.
        raise NamedAgentRequestError('Cannot verify the context window after the named agent changed routes.')
    window = compressor.context_length
    if type(window) is not int or window <= 0:
        raise NamedAgentRequestError(unverified)
    return min(window, verified[1])


_IMAGE_TYPES = frozenset({'image_url', 'input_image', 'image', 'image_base64'})
# Payload bytes are not image tokens. Budget high-detail images conservatively;
# transport-specific decoding and downscaling can only reduce this allowance.
_IMAGE_RESERVE = 16_384
_OUTPUT_RESERVE = 1_024

# OpenAI and Anthropic merge extra_body after serializing the checked kwargs.
# Include alternate wire carriers and OpenRouter's model fallback list, without
# blocking provider preferences, cache hints, or other non-conflicting extensions.
_EXTRA_BODY_ROUTE_FIELDS = frozenset({
    'model', 'modelId', 'models', 'system', 'instructions', 'systemInstruction', 'system_instruction',
    'messages', 'input', 'contents', 'prompt', 'previous_response_id', 'conversation', 'transforms',
})


def _bound(value: Any) -> int:
    """One token per UTF-8 byte plus framing: conservative for normal text/schema tokenizers.

    Count every nested input/tool field, including prefills and retained history.
    Known image carriers are charged separately, not as base64 text.
    """
    if isinstance(value, str):
        return len(value.encode('utf-8', 'replace')) + 2
    if isinstance(value, (tuple, list)):
        return 2 + sum(2 + _bound(item) for item in value)
    if isinstance(value, dict):
        kind = value.get('type')
        if isinstance(kind, str) and kind in _IMAGE_TYPES or 'image' in value and isinstance(value['image'], dict):
            return _IMAGE_RESERVE
        return 2 + sum(_bound(key) + _bound(item) + 4 for key, item in value.items())
    if isinstance(value, bytes):
        return len(value)
    return len(str(value)) + 2


def _check_window(limit: int, input_payload: Any, output_tokens: int = 0) -> None:
    if _bound(input_payload) + max(_OUTPUT_RESERVE, output_tokens) > limit:
        raise NamedAgentRequestError('The named agent instructions and the request do not fit the model context window.')


def _output_cap(source: dict) -> int:
    return max((source[key] for key in ('max_tokens', 'max_output_tokens', 'max_completion_tokens', 'maxTokens')
                if type(source.get(key)) is int), default=0)


def check_initial_request(agent: Any, user_content: Any, history: list[dict] | None) -> None:
    """Admission before publishing the child. The final guard also sees per-turn projections and middleware."""
    # The system prompt builder can resolve a window on its own; refuse an
    # unpinned route before it consults ordinary model metadata.
    limit = _route_context(agent)
    rows = []
    for row in history or ():
        # Price the exact replay sidecar rather than charging it twice or using visible UI text.
        row = dict(row)
        sidecar = row.pop('api_content', None)
        if isinstance(sidecar, str) and sidecar and row.get('role') in ('user', 'assistant'):
            row['content'] = sidecar
        rows.append(row)
    _check_window(limit, [agent._build_system_prompt(None), agent.ephemeral_system_prompt,
                          *(agent.prefill_messages or []), *rows, {'role': 'user', 'content': user_content},
                          agent.tools], _output_cap({'max_tokens': agent.max_tokens}))


def _system_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (tuple, list)):
        return ''.join(_system_text(item) for item in value)
    if isinstance(value, dict):
        return _system_text(value.get('text', value.get('content')))
    return ''


def _system_channels(agent: Any, request: dict) -> list:
    from agent.gemini_urls import is_native_gemini_base_url

    if agent.api_mode in ('anthropic_messages', 'bedrock_converse'):
        return [request.get('system')]
    responses = agent.api_mode == 'codex_responses'
    channels = [request.get('instructions')] if responses else []
    rows = request.get('input' if responses else 'messages')
    # Native Gemini translates developer to a user part, not to systemInstruction.
    roles = ('system',) if not responses and is_native_gemini_base_url(agent.base_url) else ('system', 'developer')
    if isinstance(rows, list):
        channels.extend(row.get('content') for row in rows if isinstance(row, dict) and row.get('role') in roles)
    return channels


def check_outbound_request(agent: Any, request: dict, *, client: Any = None) -> None:
    """After execution middleware, before transport. Recheck after every route change."""
    role = getattr(agent, '_named_agent_system_block', None)
    if not isinstance(role, str):
        return
    require_child_route(agent)
    from agent.model_metadata import strip_codex_context_variant_suffix

    client_url = getattr(client, 'base_url', None)
    _require_query_free(client_url, getattr(client, 'default_query', None), request.get('extra_query'))
    # Anthropic's SDK strips /v1 from its constructor URL because it appends
    # /v1/messages itself. Compare routes in that transport's URL form.
    transport_url = str(client_url).rstrip('/')
    expected_url = _route_identity(agent)[2]
    if agent.api_mode == 'anthropic_messages':
        expected_url = expected_url.removesuffix('/v1')
    if client_url is not None and transport_url != expected_url:
        raise NamedAgentRequestError('Cannot verify the context window after the named agent transport changed endpoints.')
    extra = request.get('extra_body')
    if isinstance(extra, Mapping) and (conflicts := _EXTRA_BODY_ROUTE_FIELDS.intersection(extra)):
        raise NamedAgentRequestError(
            f"Named agent extra_body cannot override model or instruction fields: {', '.join(sorted(conflicts))}."
        )
    route_model = strip_codex_context_variant_suffix(agent.model) if agent.api_mode == 'codex_responses' else agent.model
    model_key = 'modelId' if agent.api_mode == 'bedrock_converse' else 'model'
    if request.get(model_key) != route_model:
        raise NamedAgentRequestError('Cannot verify the context window after the named agent request changed models.')
    if not any(role in _system_text(channel) for channel in _system_channels(agent, request)):
        raise NamedAgentRequestError('The transport did not retain the complete named agent instructions as system instructions.')
    input_keys = ('system', 'instructions', 'messages', 'input', 'tools', 'toolConfig', 'response_format', 'text',
                  'additionalModelRequestFields', 'extra_body')
    output = max([_output_cap(request), *(_output_cap(request[key]) for key in ('inferenceConfig', 'extra_body')
                                        if isinstance(request.get(key), dict))])
    # A translating client can reserve more output than the OpenAI-shaped kwargs say.
    # Use the same capability the bounded cache replay checks, on the actual request client.
    effective_output_cap = getattr(client, 'effective_output_cap', None)
    if callable(effective_output_cap):
        effective = effective_output_cap(**request)
        if type(effective) is not int or effective <= 0:
            raise NamedAgentRequestError('Cannot verify the transport output cap for this named agent.')
        output = max(output, effective)
    _check_window(_route_context(agent), {key: request[key] for key in input_keys if key in request}, output)
