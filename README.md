# traceroot-claude-code-plugin

Observability plugin for [Claude Code](https://docs.anthropic.com/en/docs/claude-code) that sends per-turn traces to [traceroot](https://traceroot.ai).

Tracing starts with prompts submitted while the plugin is active and configured. Closing or resuming a session skips earlier prompts. New prompts and replies can still include text quoted from earlier in the conversation.

Each traced turn shows the LLM calls, tool invocations, token usage, and nested sub-agents. The plugin matches the prompt ID from Claude Code’s `UserPromptSubmit` hook to the transcript. If either ID is missing, it skips that turn.

---

## Verify a coding session

When you use the [CLI session setup preview](https://github.com/traceroot-ai/traceroot-cli#connect-a-coding-session), the plugin records the next matching top-level turn under `~/.config/traceroot/session-setup`. If the first prompt is interrupted, send another message in the same chat. The private receipt contains identifiers and timestamps only. With a saved login, the plugin runs `traceroot plugins status --attempt <id>` once after the first completed turn is exported. The CLI checks that exact chat, project and completed root span before showing the link. An upload rejected by the server stays pending for the next Stop or SessionEnd. If the trace is still pending after a successful upload, the next message in the same chat asks the agent to check once more. You can also run the status command yourself. The CLI pins each newly issued key to the approved host. Changing the host requires a new key. Without the preview, use the manual steps below.

## Installation

### Plugin marketplace (recommended)

```bash
claude plugin marketplace add traceroot-ai/traceroot-claude-code-plugin
claude plugin install traceroot-observability@traceroot-claude-code-plugin
```

Or, from within Claude Code using the `/plugin` command:

```
/plugin marketplace add traceroot-ai/traceroot-claude-code-plugin
```

### Manual installation

Clone the repo and register the hook directory with Claude Code:

```bash
git clone https://github.com/traceroot-ai/traceroot-claude-code-plugin.git ~/.claude/plugins/traceroot
# then add the hooks path to your Claude Code config
```

---

## Configuration

Set the following environment variables (or add them to your shell profile):

| Variable | Required | Description |
|---|---|---|
| `TRACEROOT_API_KEY` | Yes | Your traceroot API key. Find it at [app.traceroot.ai](https://app.traceroot.ai) → Settings → API Keys. |
| `TRACEROOT_HOST_URL` | No | traceroot ingest endpoint. Defaults to the hosted service. Set this only when self-hosting. |

Example (add to `~/.zshrc` or `~/.bashrc`):

```bash
export TRACEROOT_API_KEY="tr-..."
# Optional: only needed for self-hosted deployments
# export TRACEROOT_HOST_URL="https://your-traceroot.example.com"
```

Restart Claude Code (or open a new terminal session) after setting the variables.
