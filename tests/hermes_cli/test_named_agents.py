"""Exercise the public parser and CLI against an isolated profile."""

import json

from hermes_cli.main import _build_cli_parser


def test_agents_cli_lists_and_shows_unmodified_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    directory = tmp_path / 'agents'
    directory.mkdir()
    raw = '---\nname: reviewer\ndescription: A local reviewer\n---\nThe whole instruction.\n\n'
    (directory / 'reviewer.md').write_text(raw, encoding="utf-8")
    parser, _ = _build_cli_parser()
    args = parser.parse_args(['agents', 'list', '--json'])
    args.func(args)
    payload = json.loads(capsys.readouterr().out)
    assert payload['definitions'][0]['name'] == 'reviewer'
    assert 'raw' not in payload['definitions'][0]
    args = parser.parse_args(['agents', 'show', 'reviewer'])
    args.func(args)
    assert capsys.readouterr().out == raw
