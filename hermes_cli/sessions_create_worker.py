"""Native CLI entry point for an empty, linked interactive worker."""
import asyncio
import os
import sys
import uuid

from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError, connect_gateway


def cmd_create_worker(args):
    parent = args.parent or os.environ.get('HERMES_SESSION_ID')
    if not parent:
        print('Pass --parent with the ID of the parent chat.', file=sys.stderr)
        return 2

    async def create():
        async with connect_gateway() as client:
            return await client.rpc('session.create_worker', session_id=parent, title=args.title,
                                    request_id=uuid.uuid4().hex)

    try:
        snapshot = asyncio.run(create())
    except GatewayClientError as exc:
        error = ('Update the Hermes gateway: it does not support linked workers.'
                 if isinstance(exc, GatewayRPCError) and exc.unknown_method else str(exc))
        print(error, file=sys.stderr)
        return 1
    print(snapshot['session_id'])
    return 0
