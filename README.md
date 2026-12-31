# luxon

A tiny native local-LLM chat app. Pure Rust.

No webview, no Electron. The whole app is a thin native shell (egui/eframe)
so nearly all your RAM goes to the model, not the UI.

## Status

- **M0 (current):** native chat window + mock engine. Proves the GUI stack.
- **M1 (next):** real CPU inference via [mistral.rs](https://github.com/EricLBuehler/mistral.rs)
  (candle backend), model download via `hf-hub`, chat history in `rusqlite`.
- **M2:** `cuda` feature for GPU inference.

## Build

```sh
cargo run --release
```

## Why

Electron chat apps spend ~400 MB on a browser just to draw a textbox. luxon's
shell idles around ~20 MB, leaving that memory for the model.

## License

MIT
