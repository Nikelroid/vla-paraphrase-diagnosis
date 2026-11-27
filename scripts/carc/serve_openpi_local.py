"""Run openpi's scripts/serve_policy.py with the policy server bound to 127.0.0.1 instead of 0.0.0.0.

The policy client runs in the same job on the same node, so the server has no reason to accept connections from other
machines. Everything else (arguments, checkpoint, policy) is openpi's own serve_policy.py, unchanged. Run it from the
openpi checkout with the openpi environment, as scripts/carc/start_openpi_server.sh does:

    uv run --frozen --no-sync python <this file> --env LIBERO --port 8000
"""

import runpy
import sys

from openpi.serving import websocket_policy_server

_original_init = websocket_policy_server.WebsocketPolicyServer.__init__


def _local_init(self, policy, host="0.0.0.0", port=None, metadata=None):
    _original_init(self, policy, host="127.0.0.1", port=port, metadata=metadata)


websocket_policy_server.WebsocketPolicyServer.__init__ = _local_init
sys.argv[0] = "scripts/serve_policy.py"
runpy.run_path("scripts/serve_policy.py", run_name="__main__")
