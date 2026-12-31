//! Provider HTTP helpers shared by the settings UI (test connection, fetch
//! models) and the chat engines (API-key fallback, readable HTTP errors).
//! Handles both wire formats: OpenAI-compatible (Bearer auth) and Anthropic
//! (x-api-key + anthropic-version).

use serde_json::Value;
use std::time::Duration;

pub const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Add the auth headers for one key in the given wire format.
pub fn with_auth<B>(
    mut req: ureq::RequestBuilder<B>,
    key: &str,
    anthropic: bool,
) -> ureq::RequestBuilder<B> {
    if anthropic {
        req = req.header("anthropic-version", ANTHROPIC_VERSION);
        if !key.is_empty() {
            req = req.header("x-api-key", key);
        }
    } else if !key.is_empty() {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }
    req
}

/// Turn an HTTP error status + body into one readable line, e.g.
/// "HTTP 401 (invalid or missing API key): Incorrect API key provided".
pub fn http_error(code: u16, body: &str) -> String {
    let v: Option<Value> = serde_json::from_str(body).ok();
    let msg = v
        .as_ref()
        .and_then(|v| {
            let v = if v.is_array() { &v[0] } else { v };
            v["error"]["message"]
                .as_str()
                .or_else(|| v["message"].as_str())
                .or_else(|| v["error"].as_str())
                .or_else(|| v["detail"].as_str())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| body.trim().chars().take(180).collect());
    let hint = match code {
        401 => "invalid or missing API key",
        402 => "out of credits",
        403 => "key not allowed for this endpoint or model",
        404 => "wrong base URL or model id",
        429 => "rate limited or out of credits",
        500..=599 => "provider-side error, try again",
        _ => "",
    };
    let mut s = format!("HTTP {code}");
    if !hint.is_empty() {
        s.push_str(&format!(" ({hint})"));
    }
    let msg = msg.trim();
    if !msg.is_empty() {
        s.push_str(": ");
        s.push_str(msg);
    }
    s
}

/// Statuses where trying the next API key can help.
fn should_fallback(code: u16) -> bool {
    matches!(code, 401 | 402 | 403 | 429)
}

fn key_list(keys: &[String]) -> Vec<String> {
    if keys.is_empty() {
        vec![String::new()]
    } else {
        keys.to_vec()
    }
}

fn tag(err: String, i: usize, n: usize) -> String {
    if n > 1 {
        format!("key {} of {}: {err}", i + 1, n)
    } else {
        err
    }
}

/// POST a JSON body, trying each key in order until one is not rejected.
/// Returns the (possibly streaming) response of the first success.
pub fn post_json(
    url: &str,
    keys: &[String],
    anthropic: bool,
    body: &Value,
) -> Result<ureq::http::Response<ureq::Body>, String> {
    let keys = key_list(keys);
    let mut last = String::from("no request made");
    for (i, key) in keys.iter().enumerate() {
        let req = ureq::post(url)
            .header("Content-Type", "application/json")
            .header("X-Title", "luxon");
        let req = with_auth(req, key, anthropic)
            .config()
            .http_status_as_error(false)
            .build();
        let mut resp = req
            .send_json(body)
            .map_err(|e| format!("request failed: {e}"))?;
        let code = resp.status().as_u16();
        if code < 400 {
            return Ok(resp);
        }
        let text = resp.body_mut().read_to_string().unwrap_or_default();
        last = tag(http_error(code, &text), i, keys.len());
        if !should_fallback(code) {
            break;
        }
    }
    Err(last)
}

/// GET a JSON document with the same key-fallback rules (20 s timeout).
pub fn get_json(url: &str, keys: &[String], anthropic: bool) -> Result<Value, String> {
    let keys = key_list(keys);
    let mut last = String::from("no request made");
    for (i, key) in keys.iter().enumerate() {
        let req = with_auth(ureq::get(url).header("X-Title", "luxon"), key, anthropic)
            .config()
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(20)))
            .build();
        let mut resp = req.call().map_err(|e| format!("request failed: {e}"))?;
        let code = resp.status().as_u16();
        let text = resp.body_mut().read_to_string().unwrap_or_default();
        if code < 400 {
            return serde_json::from_str(&text)
                .map_err(|e| format!("not a JSON response ({e}); is the base URL right?"));
        }
        last = tag(http_error(code, &text), i, keys.len());
        if !should_fallback(code) {
            break;
        }
    }
    Err(last)
}

/// Pull model ids out of a `/models` response. Accepts the OpenAI/Anthropic
/// shape `{"data":[{"id":..}]}`, a bare array, or `{"models":[..]}`.
pub fn parse_model_ids(v: &Value) -> Result<Vec<String>, String> {
    let arr = v["data"]
        .as_array()
        .or_else(|| v.as_array())
        .or_else(|| v["models"].as_array())
        .ok_or("response has no model list (expected data[])")?;
    let mut ids: Vec<String> = arr
        .iter()
        .filter_map(|m| {
            m["id"]
                .as_str()
                .or_else(|| m["name"].as_str())
                .or_else(|| m.as_str())
                .map(|s| s.trim_start_matches("models/").to_string())
        })
        .filter(|s| !s.is_empty())
        .collect();
    ids.sort();
    ids.dedup();
    Ok(ids)
}

/// GET `{base}/models`. Returns every model id the provider lists.
pub fn list_models(base_url: &str, keys: &[String], anthropic: bool) -> Result<Vec<String>, String> {
    let base = base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        return Err("set a base URL first".into());
    }
    let url = if anthropic {
        format!("{base}/models?limit=1000")
    } else {
        format!("{base}/models")
    };
    let v = get_json(&url, keys, anthropic)?;
    parse_model_ids(&v)
}

/// Heuristic: hide ids that are clearly not chat models (embeddings, TTS,
/// image generation...) when importing a provider's catalog.
pub fn is_chat_model(id: &str) -> bool {
    let l = id.to_lowercase();
    ![
        "embed", "tts", "whisper", "dall-e", "moderation", "transcribe", "realtime",
        "rerank", "davinci", "babbage", "gpt-image", "-audio", "imagen", "veo-",
    ]
    .iter()
    .any(|bad| l.contains(bad))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serve(responses: Vec<(u16, &'static str)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let addr = server.server_addr().to_ip().unwrap();
        let base = format!("http://{}:{}/v1", addr.ip(), addr.port());
        let h = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for (code, body) in responses {
                let req = match server.recv() {
                    Ok(r) => r,
                    Err(_) => break,
                };
                let auth: Vec<String> = req
                    .headers()
                    .iter()
                    .filter(|h| {
                        let f = h.field.as_str().as_str().to_ascii_lowercase();
                        f == "authorization" || f == "x-api-key" || f == "anthropic-version"
                    })
                    .map(|h| format!("{}={}", h.field.as_str().as_str().to_ascii_lowercase(), h.value.as_str()))
                    .collect();
                seen.push(format!("{} {} {}", req.method(), req.url(), auth.join(",")));
                let _ = req.respond(tiny_http::Response::from_string(body).with_status_code(code));
            }
            seen
        });
        (base, h)
    }

    #[test]
    fn fetch_models_falls_back_to_second_key() {
        let (base, h) = serve(vec![
            (401, r#"{"error":{"message":"Incorrect API key provided"}}"#),
            (200, r#"{"data":[{"id":"gpt-b"},{"id":"gpt-a"},{"id":"text-embedding-3-small"}]}"#),
        ]);
        let keys = vec!["bad".to_string(), "good".to_string()];
        let ids = list_models(&base, &keys, false).unwrap();
        assert_eq!(ids, vec!["gpt-a", "gpt-b", "text-embedding-3-small"]);
        assert_eq!(ids.iter().filter(|i| is_chat_model(i)).count(), 2);
        let seen = h.join().unwrap();
        assert!(seen[0].contains("authorization=Bearer bad"), "{seen:?}");
        assert!(seen[1].contains("authorization=Bearer good"), "{seen:?}");
    }

    #[test]
    fn readable_error_when_all_keys_fail() {
        let (base, h) = serve(vec![(401, r#"{"error":{"message":"Incorrect API key provided"}}"#)]);
        let err = list_models(&base, &["bad".to_string()], false).unwrap_err();
        assert_eq!(err, "HTTP 401 (invalid or missing API key): Incorrect API key provided");
        h.join().unwrap();
    }

    #[test]
    fn anthropic_headers_and_404_stops_fallback() {
        let (base, h) = serve(vec![(404, r#"{"type":"error","error":{"type":"not_found_error","message":"Not found"}}"#)]);
        let keys = vec!["k1".to_string(), "k2".to_string()];
        let err = list_models(&base, &keys, true).unwrap_err();
        assert!(err.starts_with("key 1 of 2: HTTP 404"), "{err}");
        let seen = h.join().unwrap();
        assert_eq!(seen.len(), 1, "404 must not try the next key");
        assert!(seen[0].contains("/v1/models?limit=1000"), "{seen:?}");
        assert!(seen[0].contains("x-api-key=k1") && seen[0].contains("anthropic-version=2023-06-01"), "{seen:?}");
    }

    #[test]
    fn parses_gemini_style_ids() {
        let v: Value = serde_json::from_str(r#"{"data":[{"id":"models/gemini-2.5-flash"}]}"#).unwrap();
        assert_eq!(parse_model_ids(&v).unwrap(), vec!["gemini-2.5-flash"]);
    }
}
