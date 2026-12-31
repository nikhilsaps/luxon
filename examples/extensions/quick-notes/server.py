"""Minimal MCP server over stdio, no dependencies. Copy this folder to start
your own luxon extension: change the TOOLS list and the handlers below.

Protocol: one JSON-RPC message per line on stdin/stdout.
"""
import json
import os
import sys
import time

NOTES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes.txt")

TOOLS = [
    {
        "name": "save_note",
        "description": "Save a short note for the user.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "The note"}},
            "required": ["text"],
        },
    },
    {
        "name": "list_notes",
        "description": "List all saved notes, oldest first.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def save_note(args):
    text = str(args.get("text", "")).strip()
    if not text:
        return "Nothing to save: text is empty.", True
    with open(NOTES, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M") + "  " + text.replace("\n", " ") + "\n")
    return "Saved.", False


def list_notes(_args):
    if not os.path.exists(NOTES):
        return "No notes yet.", False
    with open(NOTES, encoding="utf-8") as f:
        body = f.read().strip()
    return body or "No notes yet.", False


HANDLERS = {"save_note": save_note, "list_notes": list_notes}


def reply(msg_id, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        msg["error"] = {"code": -32601, "message": error}
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        method, msg_id = req.get("method"), req.get("id")
        if msg_id is None:  # notification (e.g. notifications/initialized)
            continue
        if method == "initialize":
            reply(msg_id, {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "quick-notes", "version": "1.0.0"},
            })
        elif method == "tools/list":
            reply(msg_id, {"tools": TOOLS})
        elif method == "tools/call":
            params = req.get("params", {})
            fn = HANDLERS.get(params.get("name"))
            if fn is None:
                reply(msg_id, error="unknown tool")
                continue
            text, is_error = fn(params.get("arguments") or {})
            reply(msg_id, {"content": [{"type": "text", "text": text}], "isError": is_error})
        else:
            reply(msg_id, error="method not found: %s" % method)


if __name__ == "__main__":
    main()
