//! Port of pocket-tts 4.0.1 `text_chunking.py` (MIT, Kyutai; see NOTICE) with the settings of the English config.
use anyhow::{anyhow, bail, Result};
use tokenizers::Tokenizer;

pub const MAX_TOKENS: usize = 50;

pub struct TextPrep {
    pub tok: Tokenizer,
    end_tokens: Vec<u32>,
    comma_tokens: Vec<u32>,
}

/// Normalised text and how many frames to keep after the end-of-speech signal.
pub fn prepare(text: &str) -> Result<(String, usize)> {
    let text: String = text.chars().map(|c| if matches!(c, '’' | '‘') { '\'' } else { c }).collect();
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut text = drop_mark_after_sentence_end(&text);
    let first = text.chars().next().ok_or_else(|| anyhow!("Text prompt cannot be empty"))?;
    let after_eos = if text.split_whitespace().count() <= 4 { 5 } else { 3 };
    if !first.is_uppercase() {
        text = first.to_uppercase().chain(text.chars().skip(1)).collect();
    }
    Ok((terminal_punctuation(text), after_eos))
}

/// `([.!?…])\s*[,;:]` -> `\1`
fn drop_mark_after_sentence_end(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let (mut out, mut i) = (String::with_capacity(s.len()), 0);
    while i < c.len() {
        out.push(c[i]);
        i += 1;
        if matches!(c[i - 1], '.' | '!' | '?' | '…') {
            let mut j = i;
            while j < c.len() && c[j].is_whitespace() {
                j += 1;
            }
            if j < c.len() && matches!(c[j], ',' | ';' | ':') {
                i = j + 1;
            }
        }
    }
    out
}

fn terminal_punctuation(text: String) -> String {
    const WEAK: &[char] = &[',', ';', ':', '-', '–', '—'];
    let core = text.trim_end_matches(['"', '\'', '”', '’', ')', ']', '»', ' ']);
    let Some(last) = core.chars().last() else { return text };
    if matches!(last, '.' | '!' | '?' | '…') {
        return text;
    }
    if WEAK.contains(&last) {
        let closers = text[core.len()..].trim();
        let core = core.trim_end_matches(|c| WEAK.contains(&c) || c == ' ');
        return format!("{core}.{closers}");
    }
    text + "."
}

impl TextPrep {
    pub fn new(tok: Tokenizer) -> Result<Self> {
        let mut p = Self { tok, end_tokens: vec![], comma_tokens: vec![] };
        p.end_tokens = p.encode(".!...?")?.split_off(1);
        p.comma_tokens = p.encode(",;:")?.split_off(1);
        Ok(p)
    }

    pub fn encode(&self, s: &str) -> Result<Vec<u32>> {
        Ok(self.tok.encode(s, true).map_err(|e| anyhow!("tokenizer: {e}"))?.get_ids().to_vec())
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tok.decode(ids, true).map_err(|e| anyhow!("tokenizer: {e}"))
    }

    fn segments(&self, ids: &[u32], marks: &[u32], skip_decimals: bool) -> Result<Vec<(usize, String)>> {
        let (mut cuts, mut after_mark) = (vec![0], false);
        for (i, id) in ids.iter().enumerate() {
            if marks.contains(id) {
                after_mark = true;
                continue;
            }
            if after_mark && !(skip_decimals && self.inside_decimal(ids, i)?) {
                cuts.push(i);
            }
            after_mark = false;
        }
        cuts.push(ids.len());
        cuts.windows(2).map(|w| Ok((w[1] - w[0], self.decode(&ids[w[0]..w[1]])?))).collect()
    }

    fn inside_decimal(&self, ids: &[u32], i: usize) -> Result<bool> {
        let (before, after) = (self.decode(&ids[..i])?, self.decode(&ids[i..])?);
        let mut b = before.chars().rev();
        Ok(b.next() == Some('.')
            && b.next().is_some_and(char::is_numeric)
            && after.chars().next().is_some_and(char::is_numeric))
    }

    /// Sentences regrouped into chunks of up to MAX_TOKENS, as the Python package does.
    pub fn chunks(&self, text: &str) -> Result<Vec<String>> {
        let (text, _) = prepare(text)?;
        let mut parts = vec![];
        for (n, s) in self.segments(&self.encode(text.trim())?, &self.end_tokens, true)? {
            if n > MAX_TOKENS {
                let sub = self.segments(&self.encode(s.trim())?, &self.comma_tokens, false)?;
                if sub.len() > 1 {
                    parts.extend(sub);
                    continue;
                }
            }
            parts.push((n, s));
        }
        let mut out: Vec<String> = vec![];
        let (mut cur, mut count) = (String::new(), 0);
        for (n, s) in parts {
            if cur.is_empty() {
                (cur, count) = (s, n);
            } else if count + n > MAX_TOKENS {
                out.push(cur.trim().to_string());
                (cur, count) = (s, n);
            } else {
                cur = cur + " " + &s;
                count += n;
            }
        }
        if !cur.is_empty() {
            out.push(cur.trim().to_string());
        }
        Ok(out)
    }

    /// Not in the Python package: the ONNX graph has 1000 positions, so a run-on chunk that cannot
    /// fit is cut between words instead of being generated truncated.
    pub fn split_to_fit(&self, chunk: String, limit: usize) -> Result<Vec<String>> {
        if self.encode(&chunk)?.len() <= limit {
            return Ok(vec![chunk]);
        }
        let (mut out, mut cur) = (vec![], String::new());
        for w in chunk.split_whitespace() {
            let next = if cur.is_empty() { w.to_string() } else { format!("{cur} {w}") };
            if !cur.is_empty() && self.encode(&next)?.len() > limit.min(MAX_TOKENS) {
                out.push(std::mem::replace(&mut cur, w.to_string()));
            } else {
                cur = next;
            }
            if self.encode(&cur)?.len() > limit {
                bail!("a single word is too long to speak");
            }
        }
        out.push(cur);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs the model (scripts/get_model.py). Fixture written by scripts/text_fixture.py from the installed pocket-tts package.
    #[test]
    fn matches_python_package() {
        let root = env!("CARGO_MANIFEST_DIR");
        let tok = Tokenizer::from_file(format!("{root}/models/english/tokenizer.json")).unwrap();
        let prep = TextPrep::new(tok).unwrap();
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(format!("{root}/tests/text_fixture.json")).unwrap()).unwrap();
        assert!(cases.len() > 10);
        for c in cases {
            let got: Vec<serde_json::Value> = prep
                .chunks(c["text"].as_str().unwrap())
                .unwrap()
                .iter()
                .map(|ch| {
                    let (p, after) = prepare(ch).unwrap();
                    serde_json::json!([p, after, prep.encode(&p).unwrap()])
                })
                .collect();
            assert_eq!(serde_json::Value::from(got), c["chunks"], "text: {}", c["text"]);
        }
    }

    #[test]
    fn long_run_on_is_split() {
        let root = env!("CARGO_MANIFEST_DIR");
        let tok = Tokenizer::from_file(format!("{root}/models/english/tokenizer.json")).unwrap();
        let prep = TextPrep::new(tok).unwrap();
        let text = "word ".repeat(300);
        let parts = prep.split_to_fit(text.trim().to_string(), 100).unwrap();
        assert!(parts.iter().all(|p| prep.encode(p).unwrap().len() <= 50));
        assert_eq!(parts.join(" "), text.trim());
    }
}
