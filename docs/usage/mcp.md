# Nadir MCP server

An assistant, such as Claude or Cursor, can manage your models: list, start and stop them, read their options, look for the best ones, and measure the result. For example:

> Find the best options of this model for long conversations. Measure before and after.

## Turn it on

In **Settings > Advanced**:

1. Turn on **Let an assistant manage your models**.
2. To let it change options too, turn on **Let it change their options**. It is off by default.
3. **Key for the assistant**: create one. Without it, the assistant uses the key of your apps.
4. Save, then restart Nadir.

With an [installation from source](../from-source.md), `python manage.py serve --with-mcp` also starts it.

## Connect the Claude app

The Claude app cannot open a local address by itself, so Nadir comes with a small relay that Claude starts.

1. In Nadir, **Settings > Advanced > Connect the Claude app**: click **Copy**.
2. In the Finder, **Go > Go to Folder…**, paste `~/Library/Application Support/Claude/` and press Return.
3. Open `claude_desktop_config.json` with a text editor, or create it if it is not there, and paste. If it already has content, keep it: add only the `nadir` entry to its `mcpServers` part, or the whole `mcpServers` part if there is none.
4. Quit Claude and open it again.

The file holds no key: the relay reads it from the Keychain. If you set the key as an environment variable, put it in the `.env` file of Nadir, or the relay cannot find it.

The **Code** tab of the Claude app uses the same file.

## Connect Claude Code

After the steps above, bring the server into the terminal version:

```bash
claude mcp add-from-claude-desktop
```

Or connect it to the address, without the Claude app. The key is then written in the configuration of Claude Code:

```bash
claude mcp add --scope user --transport http nadir http://127.0.0.1:11381/mcp --header "Authorization: Bearer YOUR-KEY"
```

## Tools

| Tool | Purpose | Changes something |
|------|---------|---|
| `nadir_instances_list` | List model servers (id, name, status, port, type) | |
| `nadir_instance_get` | One server, by id | |
| `nadir_instance_start` | Start a server | Yes |
| `nadir_instance_stop` | Stop a server | Yes, interrupts requests |
| `nadir_models_list` | List the downloaded models | |
| `nadir_gateway_health` | Check the address of your apps | |
| `nadir_options_get` | Options of a server: value, default and allowed values | |
| `nadir_options_set` | Change options | Yes, can interrupt requests |
| `nadir_options_undo` | Go back to the options before its last changes | Yes, can interrupt requests |
| `nadir_specialized_list` | [Specialized models](nadir-gateway.md#4-specialized-models) of a server: names, settings, and whether each has instructions | |
| `nadir_specialized_set` | Create a specialized model, or change it | Yes, without a restart |
| `nadir_specialized_remove` | Remove one | Yes, without a restart |
| `nadir_benchmark_start` | Start a benchmark (speed, quality, or long conversation), without waiting for the end | Yes, uses the model |
| `nadir_benchmark_get` | Progress and results of a benchmark | |
| `nadir_benchmarks_list` | Most recent benchmarks | |
| `nadir_benchmarks_compare` | Two results side by side, with the options that differ | |
| `nadir_memory_get` | Memory of the Mac, limit for all the models, to keep free, and needed by each model | |

Each tool tells the assistant whether it changes something, so that it can ask you first.

Options apply when a model loads. On a running model, the assistant must ask for a restart, which stops the requests in progress. The last 20 changes of each server can be undone.

You can also ask for a specialized model:

> Create qwen-code from my Qwen model: a Python assistant that answers with code first, temperature 0.2.

The assistant never reads the instructions that are already in Nadir: no tool returns them. It can replace them, not complete them, and a replaced or removed text cannot be brought back. It knows those that you write with it in the conversation.

## Cursor (`mcp.json`)

```json
{
  "mcpServers": {
    "nadir": {
      "url": "http://127.0.0.1:11381/mcp",
      "headers": {
        "Authorization": "Bearer change-me"
      }
    }
  }
}
```

Omit `headers` when no `NADIR_MCP_API_KEY` / `NADIR_GATEWAY_API_KEY` is set (loopback only).

## Environment

| Variable | Default | Description |
|----------|---------|-------------|
| `NADIR_MCP_HOST` | `127.0.0.1` | Bind address for `run_mcp` |
| `NADIR_MCP_PORT` | `11381` | Bind port for `run_mcp` |
| `NADIR_MCP_PATH` | `/mcp` | URL path |
| `NADIR_MCP_API_KEY` | — | Auth for MCP (falls back to gateway key) |
| `NADIR_MCP_CAN_CHANGE_OPTIONS` | `false` | Let the assistant change the options of the models |
| `NADIR_MCP_ENABLED` | `false` | Opt-in mount of `/mcp` on Django ASGI only — does **not** affect `run_mcp` / `serve --with-mcp` |
| `NADIR_MCP_ALLOWED_HOSTS` | — | Extra Host values (loopback always allowed) |
| `NADIR_MCP_CORS_ORIGINS` | — | Allowed browser `Origin` values; empty rejects any `Origin` |

## Combined ASGI (optional)

Instead of `runserver` + `run_mcp`, serve Django and MCP on one port (loopback):

```bash
export NADIR_MCP_ENABLED=true
uvicorn mlx_orchestrator.asgi:application --host 127.0.0.1 --port 8000
```

MCP is then at `http://127.0.0.1:8000/mcp`. Do **not** enable this on a LAN bind without `NADIR_MCP_API_KEY`.

## Security

- Prefer loopback bind (`manage.py run_mcp` default).
- DNS-rebinding protection is **always on**: `Host` must be loopback (or `NADIR_MCP_ALLOWED_HOSTS`); any `Origin` not in `NADIR_MCP_CORS_ORIGINS` is rejected (403).
- Non-loopback bind without an API key is refused (`run_mcp` at startup; ASGI middleware returns 401).
- Start/stop are powerful — treat the MCP key like a local admin credential.
- Changing options and specialized models is off until you allow it in Settings (`NADIR_MCP_CAN_CHANGE_OPTIONS`).
- The assistant can never change these options: access from the network, the code of the model, the adapter folder and the names used by your apps. A draft model must be already downloaded.
- No tool returns an API key, nor the instructions of a specialized model.

## Related

- [Integration recipes](integration-recipes.md)
- [Nadir Gateway](nadir-gateway.md)
- [Instance lifecycle](instance-lifecycle.md)
