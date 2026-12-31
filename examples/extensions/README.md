# luxon extensions

An extension is a folder with an `extension.json`. Install one from
Settings > Extensions > "Install from folder...", or drop the folder into
`%APPDATA%\luxon\data\extensions\`.

| field | meaning |
|---|---|
| `id` | letters, digits, `-` or `_`; also the folder name once installed |
| `name`, `version`, `description`, `author` | shown on the card |
| `kind` | `"prompt"` (only adds `instructions`) or `"mcp"` (runs a program) |
| `command`, `args`, `env` | for `mcp`: the program to start. Relative paths resolve inside the folder |
| `instructions` | optional text appended to the system prompt while the extension is on |

An `mcp` extension is any program that speaks MCP (JSON-RPC, one message per
line) over stdin/stdout: Python, Node, Go, a compiled .exe. Its tools are
offered to the model while the extension is on and the tools chip in the chat
box is enabled. See `quick-notes/server.py` for a dependency-free example.

Tools need a model that does tool calling (e.g. Jan-v3.5-4B, Qwen 2.5/3,
Llama 3.1+, most cloud models). Gemma 3 does not.
