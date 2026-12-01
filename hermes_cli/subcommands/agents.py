"""Read or explicitly import named subagent definitions."""

import argparse
import json
from pathlib import Path
import sys

from agent.named_agents import AgentDefinitionError, agent_catalog, import_agent, resolve_agent


def _list(args: argparse.Namespace) -> None:
    result = agent_catalog(cwd=Path.cwd())
    if args.json:
        print(json.dumps({"definitions": [entry.summary() for entry in result.entries],
                          "issues": [{"path": str(issue.path), "message": issue.message} for issue in result.issues]},
                         ensure_ascii=False))
        return
    for entry in result.entries:
        suffix = " (shadowed)" if entry.shadowed else ""
        print(f"{entry.name} [{entry.source}]{suffix} — {entry.description}\n  {entry.path}")
        if entry.ignored_fields:
            print(f"  Ignored fields: {', '.join(entry.ignored_fields)}")
    for issue in result.issues:
        print(f"{issue.path}: {issue.message}", file=sys.stderr)
    if not result.entries:
        print("No named agents available.")


def _apply(args: argparse.Namespace) -> None:
    try:
        if args.agents_action == 'show':
            definition = resolve_agent(args.name, cwd=Path.cwd())
            if args.json:
                print(json.dumps({**definition.summary(), 'raw': definition.raw}, ensure_ascii=False))
            else:
                sys.stdout.write(definition.raw)
        else:
            definition = import_agent(args.file, name=args.name, description=args.description)
            print(f"Imported {definition.name}: {definition.path}")
            if definition.ignored_fields:
                print(f"Ignored fields: {', '.join(definition.ignored_fields)}")
    except (AgentDefinitionError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc


def build_agents_parser(subparsers: argparse._SubParsersAction) -> None:
    agents = subparsers.add_parser('agents', help='List, show or import named subagent definitions')
    commands = agents.add_subparsers(dest='agents_action', required=True)
    listing = commands.add_parser('list', help='List available definitions and invalid files')
    listing.add_argument('--json', action='store_true')
    listing.set_defaults(func=_list)
    show = commands.add_parser('show', help='Show the exact Markdown source of a definition')
    show.add_argument('name')
    show.add_argument('--json', action='store_true', help='Include source type, path and fingerprint with the Markdown')
    show.set_defaults(func=_apply)
    importing = commands.add_parser('import', help='Import a Claude agent or an existing Markdown role')
    importing.add_argument('file', type=Path)
    importing.add_argument('--name', help='Agent name for Markdown without frontmatter')
    importing.add_argument('--description', help='Agent description for Markdown without frontmatter')
    importing.set_defaults(func=_apply)
