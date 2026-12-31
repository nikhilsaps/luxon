<h1 align="center">luxon</h1>

<p align="center"><b>A native local-LLM chat app for Windows. Written in pure Rust, with no browser inside.</b></p>

![luxon describing an attached image with gemma-3-4b on the local GPU](docs/screenshots/chat-vision.png)

luxon is a Jan-style desktop chat app. It runs GGUF models on your own GPU through llama.cpp, or talks
to cloud providers, all from one native window. The entire UI is drawn by [egui](https://github.com/emilk/egui)
in Rust, so there is no WebView, no Node and no Electron. The memory goes to your model instead of a browser.

## Download

Get `luxon-v0.1.0-windows-x64.zip` from [Releases](https://github.com/nikhilsaps/luxon/releases), unzip it and run
`luxon.exe`. Nothing to install. Cloud models work right away with an API key; for local models, add the
llama.cpp runtime ([setup below](#local-models)).

## Features

- **Local models**: GGUF through a managed `llama-server` (CUDA or CPU), the same llama.cpp engine Jan uses.
  The server starts on first message, stays warm and restarts only when you switch models.
- **Cloud providers**: OpenAI, Anthropic (native Messages API), OpenRouter, Mistral, Groq, Gemini, xAI,
  NVIDIA NIM, Hugging Face and MiniMax, plus any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM).
  Test the connection, fetch model lists and set fallback keys.
- **Hub**: search Hugging Face and download GGUF files in the app. Interrupted downloads resume where they
  stopped (HTTP Range), network drops retry automatically, and progress shows in the sidebar.
- **Vision**: attach an image. If the model has an `mmproj` file next to it, luxon passes it automatically,
  and the model picker labels the model `· vision`.
- **Files and RAG**: attach PDFs and text files. Text is extracted in pure Rust. With an embeddings model set, long files are
  chunked, embedded and searched per chat.
- **Tools**: built-in calculator, date/time and web fetch. MCP servers use the same `mcp_config.json` format
  as Jan. Local models call tools too (llama-server `--jinja`).
- **Extensions**: a folder with an `extension.json` file. A `prompt` extension adds standing instructions; an
  `mcp` extension runs any program (Python, Node, Go, .exe) that speaks MCP over stdio.
  See [examples/extensions](examples/extensions/README.md).
- **Chat**: Markdown and code blocks with copy; edit, regenerate, branch and delete messages; assistants
  (personas); model parameters; chat search (Ctrl K); light and dark themes.
- **Local API server**: an OpenAI-compatible `/v1` endpoint at `http://127.0.0.1:1337` that serves your
  local models to other apps.

## Why Rust: the numbers

Everything below was measured on one machine: Windows 11, RTX 5060 Laptop (8 GB), llama.cpp b13852 (CUDA 12.4).
For the comparison, the luxon v0.1.0 release build and the installed Jan desktop app ran on that same machine,
each launched fresh and left idle for 15-25 s with no model loaded (two runs each, results within 1 MB).
Both windows appear in about 30 ms on a warm start, so startup speed isn't a difference.

| | **luxon** | **Jan** |
|---|---|---|
| What you download | **10.6 MB zip, one 25.2 MB exe** | 890 MB install folder |
| UI technology | egui: native Rust, GPU-drawn | React web app in WebView2 (Tauri) |
| Extra runtimes it ships or needs | none | bun (110 MB) and uv (30 MB) bundled; system WebView2 |
| Processes at idle | **1** (+1 per MCP extension you enable) | 9 (app, 6 WebView2, llama worker, console) |
| RAM at idle, whole process tree (working set) | **306 MB** (app 276 MB + Python MCP extension 30 MB) | 795 MB (WebView2 alone 453 MB) |
| RAM saved for the model | **about 490 MB** more free for weights and context | |

What Rust gives luxon besides the numbers:

- **One binary, no runtime.** TLS (rustls), PDF text extraction, image decoding and the HTTP server are
  Rust crates compiled into the exe, so there are no DLLs, no Python and no Node next to it.
- **No UI freezes.** Downloads, llama-server, MCP servers and embeddings each run on their own thread and
  report to the UI through channels. The compiler rejects data races, so a 100 tok/s stream and a 3 GB
  download run side by side without stalling the window.
- **No garbage collector.** Memory is freed as soon as it is dropped, so a long stream never pauses for GC.
- **Small and readable.** About 9,700 lines of Rust in 19 files, built from 250 crates with a single
  `cargo build --release`.

To be clear about where the gains are: the model weights are the same files either way, and generation
speed is llama.cpp on your GPU. Rust shrinks the app around the model; it doesn't make a 4B model smaller.
Measured on the same box:

| Model | Task | Result |
|---|---|---|
| gemma-3-4b-it Q4_K_M + mmproj | describe an attached image | 76-104 tok/s decode; 295-token image prompt in 670 ms |
| Jan-v3.5-4B | calculator tool call | correct answer at 96.5 tok/s |
| Hub download | 2.49 GB + 851 MB from Hugging Face | about 13.5 MB/s (limited by the network) |

## Screenshots

| Home | Extensions | Settings |
|---|---|---|
| ![Home](docs/screenshots/home.png) | ![Extensions](docs/screenshots/extensions.png) | ![Settings](docs/screenshots/settings.png) |

## Local models

1. Download llama.cpp for Windows from [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases):
   - NVIDIA GPU: `llama-<build>-bin-win-cuda-12.4-x64.zip` **and** `cudart-llama-bin-win-cuda-12.4-x64.zip`.
     Unzip both into the same folder.
   - CPU only: `llama-<build>-bin-win-cpu-x64.zip`.
2. Put those files in `%APPDATA%\luxon\data\runtime\` (found automatically), or point
   **Settings > Local (llama.cpp) > llama-server binary** at your `llama-server.exe`.
3. Get a model: open **Hub** in the sidebar and download a GGUF, or drop `.gguf` files into
   `%APPDATA%\luxon\data\models\`. For images, also download the model's `mmproj-*.gguf` into the same folder.

Which model to use:

| Use | Model |
|---|---|
| Tools (calculator, MCP, extensions) | `Jan-v3.5-4B` (Gemma 3 has no tool calling) |
| Images | `gemma-3-4b-it` with its `mmproj` file |

## Build from source

Requires stable Rust with the MSVC toolchain.

```sh
cargo build --release      # target\release\luxon.exe
cargo test                 # 24 tests; 7 more are ignored because they need real model files
```

An in-process [mistral.rs](https://github.com/EricLBuehler/mistral.rs) engine is available behind a feature
flag. It is heavy (about 650 extra crates), so it is off by default:

```sh
cargo build --release --features mistralrs
```

## Where your data lives

Everything is in `%APPDATA%\luxon\data\`: `settings.json`, `threads\` (one folder per chat), `models\`,
`extensions\`, `attachments\` and `logs\` (including `llama-server.log`). Nothing leaves your machine unless you
pick a cloud provider.

## License

[MIT](LICENSE). The bundled [Inter](https://github.com/rsms/inter) font is under the
[SIL Open Font License 1.1](assets/Inter-LICENSE.txt).
