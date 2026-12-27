# TuringServe Neuron Laboratory — Agent Toolkit (`tools/neuron_lab/`)

Zero-dependency Python client, function-calling tool schemas, and MCP stdio bridge for live mechanistic interpretability, activation probing, Logit Lens, MoE router analysis, directional steering, and ablation experiments against a local **TuringServe** desktop model (`http://127.0.0.1:1235`, CPU/CUDA). Adapted from the MobiInfer Neuron Laboratory toolkit.

Full HTTP protocol & UI integration specification: **[`docs/neuron-laboratory-api.md`](../../docs/neuron-laboratory-api.md)**.

## Quick Start

### 1. Connect to the Local TuringServe Server

Start `turing-serve` normally (Neuron Lab endpoints are enabled by default; do not pass `--no-lab`). The server binds loopback IPv4 (`127.0.0.1`) only. The default URL is `http://127.0.0.1:1235`, so `NeuronLabClient()` works without arguments; pass `base_url` or `TURINGSERVE_LAB_URL` to override it.

If the server was started with `--api-key-file <file>` (or `--api-key <key>`), pass `api_key="..."` or set `TURINGSERVE_API_KEY`. The legacy aliases `MOBIINFER_LAB_URL` and `MOBIINFER_API_KEY` are still honored as fallbacks (`TURINGSERVE_*` wins when both are set).

### 2. Run a Safe Guarded Ablation Experiment in Python

```python
import sys
sys.path.insert(0, "tools/neuron_lab")
from client import NeuronLabClient

lab = NeuronLabClient("http://127.0.0.1:1235")  # or api_key="..." when auth is enabled

with lab.safe_session():
    print(lab.info()["model"])

    # Inspect per-layer activations + Logit Lens + MoE router telemetry
    probe = lab.probe(
        prompt="The capital of France is",
        capture_residual=True,
        capture_moe_router=True,
        logit_lens_top_k=5,
    )

    # Run a transactional baseline-vs-ablated A/B comparison
    diff = lab.compare(
        prompt="The capital of France is",
        interventions={
            "heads": [{"layer": 12, "heads": [0, 1], "op": "zero"}]
        },
        max_tokens=16,
    )
    print("KL divergence:", diff["diff"]["distribution"]["kl_base_to_abl"])
```

### 3. Attach an Agent via MCP

Configure your MCP host with the stdio server (run from the repository root, or use an absolute path to `mcp_server.py`):

```json
{
  "mcpServers": {
    "turingserve-neuron-lab": {
      "command": "python",
      "args": ["tools/neuron_lab/mcp_server.py"],
      "env": {
        "TURINGSERVE_LAB_URL": "http://127.0.0.1:1235",
        "TURINGSERVE_API_KEY": ""
      }
    }
  }
}
```

`TURINGSERVE_LAB_URL` and `TURINGSERVE_API_KEY` are optional (defaults: `http://127.0.0.1:1235` and no API key). Omit `TURINGSERVE_API_KEY` from the JSON config when server authentication is disabled rather than passing an empty value.

### 4. Run Unit Tests

From the repository root:

```sh
python -m unittest discover -s tools/neuron_lab -v
```

When built with tests enabled, the same suite also runs through CTest via `ctest -L python` (or `ctest --preset cpu-release`).
