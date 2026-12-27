//! Mood tags: "[tender] I missed you." picks a voice file by mood and is not spoken.
//!
//! A tag counts where a sentence starts. Several in a row: the last one wins. A mood holds until the next tag
//! or the end of the request. Unknown brackets, and tags in the middle of a sentence, stay in the text.

pub const MOODS: &[&str] = &["neutral", "tender", "angry", "sad", "excited"];

/// The file for `mood` in the voice `asked` for: azelma-tender.safetensors for azelma. A mood never changes who
/// is speaking.
pub fn voice_file(asked: &str, mood: &str) -> String {
    format!("{}-{mood}.safetensors", asked.trim_end_matches(".safetensors"))
}

/// The text in order with its mood (None: the voice that was asked for), tags removed.
pub fn split(text: &str) -> Vec<(Option<&'static str>, String)> {
    let c: Vec<char> = text.chars().collect();
    let (mut out, mut mood, mut start, mut i) = (vec![], None, 0, 0);
    let mut push = |mood, part: &[char]| {
        // A lone dash, bracket or emoji is not silence to the model: it babbles for about a second.
        if part.iter().any(|c| c.is_alphanumeric()) {
            out.push((mood, part.iter().collect::<String>().trim().to_string()));
        }
    };
    while i < c.len() {
        let from = if i == 0 && tags(&c, 0).is_some() {
            0
        } else if c[i] == '\n' || (c[i].is_whitespace() && i > 0 && matches!(c[i - 1], '.' | '!' | '?' | '…')) {
            i + 1
        } else {
            i += 1;
            continue;
        };
        match tags(&c, from) {
            Some((name, end)) => {
                push(mood, &c[start..i]);
                (mood, start, i) = (Some(name), end, end);
            }
            None => i += 1,
        }
    }
    push(mood, &c[start..]);
    out
}

/// One or more tags at `i`: the last mood and where the text goes on.
fn tags(c: &[char], mut i: usize) -> Option<(&'static str, usize)> {
    let mut found = None;
    while let Some((name, end)) = tag(c, i) {
        found = Some((name, end));
        i = end;
    }
    found
}

fn tag(c: &[char], i: usize) -> Option<(&'static str, usize)> {
    let skip = |mut i: usize, f: fn(&char) -> bool| {
        while c.get(i).is_some_and(f) {
            i += 1;
        }
        i
    };
    let space: fn(&char) -> bool = |c| c.is_whitespace();
    let i = skip(i, space);
    if c.get(i) != Some(&'[') {
        return None;
    }
    let from = skip(i + 1, space);
    let to = skip(from, char::is_ascii_alphabetic);
    let close = skip(to, space);
    if c.get(close) != Some(&']') {
        return None;
    }
    let word: String = c[from..to].iter().collect();
    let name = MOODS.iter().find(|m| m.eq_ignore_ascii_case(&word))?;
    // Hermes's text cleanup turns a tag on its own line into "[tender].", so that mark goes with the tag.
    let mark = skip(close + 1, |c| matches!(c, '.' | ',' | ':' | ';' | '!' | '?'));
    let end = if c.get(mark).is_none_or(|c| c.is_whitespace()) { mark } else { close + 1 };
    Some((name, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(text: &str, want: &[(Option<&str>, &str)]) {
        let got = split(text);
        let got: Vec<_> = got.iter().map(|(m, t)| (*m, t.as_str())).collect();
        assert_eq!(got, want, "text: {text:?}");
    }

    #[test]
    fn tags_pick_the_mood_and_are_not_spoken() {
        let t = Some("tender");
        for tag in ["[tender] ", "[TENDER]", "[ Tender ]", "  [tender]  ", "\n[tender]\n", "[tender]. ", "[sad] [tender] "] {
            check(&format!("{tag}I missed you."), &[(t, "I missed you.")]);
        }
        check("Hi. [tender] One. Two.\nThree. [angry] Four! Five.",
              &[(None, "Hi."), (t, "One. Two.\nThree."), (Some("angry"), "Four! Five.")]);
        check("[sad] ... I know.", &[(Some("sad"), "... I know.")]);
    }

    #[test]
    fn other_brackets_stay() {
        for s in ["[laughs] Stop it.", "[tenderly] Hi.", "Type [sad] to try it.", "[sad Hi.", "[] Hi."] {
            check(s, &[(None, s)]);
        }
        check("[tender] [laughs] Stop it.", &[(Some("tender"), "[laughs] Stop it.")]);
    }

    #[test]
    fn nothing_speakable_is_nothing() {
        for s in ["", "[tender]", "[tender].", "\u{2014}", ")", "\u{1F60A}", "..."] {
            check(s, &[]);
        }
    }
}
