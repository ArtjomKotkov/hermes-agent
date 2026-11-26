"""Exercise the native CLI against a real isolated owner, with no Jwu installed."""
import json
import subprocess
import sys

from tests.hermes_cli.live_gateway import REPO_ROOT, live_gateway


def test_native_cli_creates_an_empty_worker_without_jwu(tmp_path):
    with live_gateway(tmp_path, webapp=False) as gateway:
        def rpc(method, **params):
            script = '''
import asyncio, json, sys
from hermes_cli.gateway_client import connect_gateway
async def run():
    async with connect_gateway() as client:
        return await client.rpc(sys.argv[1], **json.loads(sys.argv[2]))
print(json.dumps(asyncio.run(run())))
'''
            result = subprocess.run([sys.executable, '-c', script, method, json.dumps(params)],
                                    cwd=REPO_ROOT, env=gateway.env, capture_output=True, text=True,
                                    timeout=30, check=False)
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        parent = rpc('session.create', source='gui', cwd=str(gateway.user), cwd_explicit=True,
                     request_id='parent', title='Main', toolsets=[])['session_id']
        cli = gateway.cli('sessions', 'create-worker', '--title', 'Draft worker',
                          extra_env={'HERMES_SESSION_ID': parent})
        assert cli.returncode == 0, cli.stdout
        worker = cli.stdout.strip().splitlines()[-1]
        assert worker.startswith('local-') and worker != parent
        snapshot = rpc('session.resume', session_id=worker)
        assert snapshot['info']['title'] == 'Draft worker'
        assert snapshot['info']['launch_request']['orchestrator_session_id'] == parent
        assert snapshot['info']['model'] == 'no-inference'
        assert snapshot['info']['cwd'] == str(gateway.user)
        assert snapshot['messages'] == []
