//! Saved prompts, used as `/name` commands in the composer. Stored in
//! data/prompts.json. `{{input}}` in a template is replaced with whatever
//! follows the command; without it, the text is appended after a blank line.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Prompt {
    /// Command name without the slash, e.g. "summarize".
    pub name: String,
    pub text: String,
}

pub fn defaults() -> Vec<Prompt> {
    let p = |n: &str, t: &str| Prompt { name: n.into(), text: t.into() };
    vec![
        p("summarize", "Summarize the following in a few short bullet points:\n\n{{input}}"),
        p("fix-grammar", "Fix the grammar and spelling of the text below. Keep the meaning and tone. Reply with only the corrected text.\n\n{{input}}"),
        p("explain", "Explain this simply, like I'm new to the topic:\n\n{{input}}"),
        p("translate", "Translate the following into English (or into the language I name first):\n\n{{input}}"),
        p("code-review", "Review this code. List bugs first, then risky parts, then small improvements:\n\n{{input}}"),
    ]
}

fn path() -> std::path::PathBuf {
    crate::store::data_root().join("prompts.json")
}

pub fn load() -> Vec<Prompt> {
    std::fs::read_to_string(path())
        .ok()
        .and_then(|s| serde_json::from_str(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_else(defaults)
}

pub fn save(list: &[Prompt]) {
    let _ = std::fs::create_dir_all(crate::store::data_root());
    if let Ok(j) = serde_json::to_string_pretty(list) {
        let _ = std::fs::write(path(), j);
    }
}

/// Clean a user-typed command name: lowercase, letters/digits/dashes.
pub fn slug(name: &str) -> String {
    name.trim()
        .trim_start_matches('/')
        .to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .to_owned()
}

/// If `input` starts with `/name` for a saved prompt, return the expanded text.
pub fn expand(list: &[Prompt], input: &str) -> Option<String> {
    let s = input.trim_start();
    let rest = s.strip_prefix('/')?;
    let (cmd, arg) = match rest.find(char::is_whitespace) {
        Some(i) => (&rest[..i], rest[i..].trim()),
        None => (rest, ""),
    };
    let p = list.iter().find(|p| p.name.eq_ignore_ascii_case(cmd))?;
    Some(if p.text.contains("{{input}}") {
        p.text.replace("{{input}}", arg).trim().to_owned()
    } else if arg.is_empty() {
        p.text.clone()
    } else {
        format!("{}\n\n{}", p.text, arg)
    })
}

/// Prompts matching a partially typed `/command` (no space typed yet).
pub fn suggestions<'a>(list: &'a [Prompt], input: &str) -> Vec<&'a Prompt> {
    let Some(rest) = input.strip_prefix('/') else { return Vec::new() };
    if rest.contains(char::is_whitespace) {
        return Vec::new();
    }
    let q = rest.to_lowercase();
    list.iter().filter(|p| p.name.to_lowercase().starts_with(&q) || (q.len() > 1 && p.name.contains(&q))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_and_suggest() {
        let l = defaults();
        let e = expand(&l, "/summarize the cat sat").unwrap();
        assert!(e.starts_with("Summarize") && e.ends_with("the cat sat"));
        assert!(expand(&l, "/nope hi").is_none());
        assert!(expand(&l, "hello /summarize").is_none());
        let custom = vec![Prompt { name: "tldr".into(), text: "TL;DR please".into() }];
        assert_eq!(expand(&custom, "/tldr  abc").unwrap(), "TL;DR please\n\nabc");
        assert_eq!(expand(&custom, "/TLDR").unwrap(), "TL;DR please");
        assert_eq!(suggestions(&l, "/fi").len(), 1);
        assert!(suggestions(&l, "/fix-grammar x").is_empty());
        assert_eq!(suggestions(&l, "/").len(), l.len());
        assert_eq!(slug(" /My Prompt! "), "my-prompt");
    }
}
