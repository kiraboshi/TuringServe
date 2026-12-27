#!/usr/bin/env python3
"""Zero-dependency MCP (Model Context Protocol) stdio server for TuringServe Neuron Laboratory.

Allows any MCP-compatible agent to safely inspect, probe, ablate, steer, and hard-reset
a local TuringServe desktop model over loopback HTTP (default http://127.0.0.1:1235).
Requires the Neuron Lab endpoints to be enabled on the server (the default; --no-lab disables them).

Environment variables:
    TURINGSERVE_LAB_URL   Base URL of the TuringServe server (default: http://127.0.0.1:1235).
                          Legacy alias: MOBIINFER_LAB_URL (used only when TURINGSERVE_LAB_URL is unset).
    TURINGSERVE_API_KEY   Optional Bearer API key configured on the server via --api-key or
                          --api-key-file. Legacy alias: MOBIINFER_API_KEY.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict

from agent_tools import RAW_TOOLS, dispatch_tool_call
from client import NeuronLabClient, resolve_api_key, resolve_base_url


SERVER_INFO = {
    "name": "mobiinfer-neuron-lab",
    "version": "1.0.0",
}

PROTOCOL_VERSION = "2024-11-05"


def _mcp_tools() -> list[Dict[str, Any]]:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "inputSchema": t["parameters"],
        }
        for t in RAW_TOOLS
    ]


def handle_jsonrpc_message(client: NeuronLabClient, msg: Dict[str, Any]) -> Dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications have no id and expect no response.
    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": _mcp_tools()},
        }

    if method == "tools/call":
        name = params.get("name", "")
        arguments = params.get("arguments") or {}
        try:
            data = dispatch_tool_call(client, name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    client = NeuronLabClient(base_url=resolve_base_url(), api_key=resolve_api_key())

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_jsonrpc_message(client, msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
