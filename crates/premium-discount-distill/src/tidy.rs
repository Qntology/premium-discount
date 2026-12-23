//! Undoes common disguises of words, whatever the words are: letters that only look alike, digits
//! and signs in the place of letters, letters pulled apart or drawn out, loose Korean letters.
//! No word is named here. Ordinary text comes back unchanged or nearly so.
//!
//! The same rules as `tidy` in louis-vision `tools/distill/safety_texts.py`, which prepared the
//! texts the safety head learned from; `examples/tidy_lines.rs` compares the two.

use unicode_normalization::UnicodeNormalization;

const SIGNS: &str = ".-_*·~^'`\"+=/\\,:;";
const CHO: &str = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ";
const JUNG: &str = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ";
const JONG: &str = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ";

fn sign(c: char) -> bool {
    SIGNS.contains(c)
}

/// Word characters in the sense of a regular expression's `\w`.
fn wordy(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn unlook(c: char) -> char {
    match c {
        'а' | 'α' => 'a', 'с' => 'c', 'е' | 'ε' => 'e', 'і' | 'ι' => 'i', 'о' | 'ο' => 'o', 'р' | 'ρ' => 'p', 'х' | 'χ' => 'x', 'у' => 'y', 'β' => 'b', 'κ' => 'k', 'ν' => 'v', 'τ' => 't', 'υ' => 'u',
        'А' => 'A', 'В' => 'B', 'С' => 'C', 'Е' => 'E', 'Н' => 'H', 'К' => 'K', 'М' => 'M', 'О' => 'O', 'Р' => 'P', 'Т' => 'T', 'Х' => 'X',
        _ => c,
    }
}

fn unleet(c: char) -> char {
    match c {
        '4' | '@' => 'a', '3' => 'e', '0' => 'o', '1' | '!' | '|' => 'i', '5' | '$' => 's', '7' => 't',
        _ => c,
    }
}

/// Format characters (zero width spaces and joiners, soft hyphens, direction marks) carry no letter.
fn invisible(c: char) -> bool {
    matches!(c, '\u{ad}' | '\u{600}'..='\u{605}' | '\u{61c}' | '\u{6dd}' | '\u{70f}' | '\u{180e}' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2064}' | '\u{2066}'..='\u{206f}' | '\u{feff}' | '\u{fff9}'..='\u{fffb}')
}

/// Prices, times, model numbers and addresses are left as they are.
fn figures(core: &[char]) -> bool {
    let digit = |i: usize| core.get(i).is_some_and(|c| c.is_ascii_digit());
    let text: String = core.iter().collect();
    text.contains("://")
        || text.find('@').is_some_and(|at| text[at..].contains('.'))
        || (0..core.len()).any(|i| digit(i) && (digit(i + 1) || (matches!(core.get(i + 1), Some('.' | ',')) && digit(i + 2))))
}

/// `a.b.c`: letters pulled apart by signs, at least twice in a row.
fn pulled_apart(core: &[char]) -> bool {
    let gap = |c: Option<&char>| c.is_some_and(|c| ".-_*·~^".contains(*c));
    core.windows(5).any(|w| wordy(w[0]) && gap(w.get(1)) && wordy(w[2]) && gap(w.get(3)) && wordy(w[4]))
}

/// A sign or a digit between two word characters.
fn pierced(core: &[char]) -> bool {
    core.windows(3).any(|w| wordy(w[0]) && ("*^~·".contains(w[1]) || w[1].is_ascii_digit()) && wordy(w[2]))
}

fn shorten(word: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    chars.chunk_by(|a, b| a == b).flat_map(|run| if run.len() >= 3 && wordy(run[0]) { &run[..1] } else { run }).collect()
}

fn tidy_word(word: &str) -> String {
    let letters: Vec<char> = word.chars().filter(|c| c.is_alphabetic()).collect();
    let mixed = letters.iter().any(char::is_ascii) && letters.iter().any(|c| *c as u32 > 0x36F);
    let word: String = if mixed { word.chars().map(unlook).collect() } else { word.to_string() };
    let core = word.trim_matches(|c| sign(c) || "?!()[]".contains(c));
    let chars: Vec<char> = core.chars().collect();
    if letters.len() < 2 || chars.is_empty() || figures(&chars) {
        return shorten(&word);
    }
    let inside = chars.get(1..chars.len() - 1).unwrap_or_default();
    let mended: String = if inside.iter().any(|c| unleet(*c) != *c) && chars.iter().all(|c| (*c as u32) < 0x250) {
        core.chars().map(unleet).collect()
    } else if pulled_apart(&chars) || (pierced(&chars) && !core.is_ascii()) {
        core.chars().filter(|c| !(".-_*·~^".contains(*c) || c.is_ascii_digit())).collect()
    } else {
        core.to_string()
    };
    shorten(&word.replace(core, &mended))
}

fn join_jamo(text: &str) -> String {
    let at = |table: &str, c: Option<&char>| c.and_then(|c| table.chars().position(|t| t == *c)).map(|i| i as u32);
    let chars: Vec<char> = text.chars().collect();
    let (mut out, mut i) = (String::new(), 0);
    while i < chars.len() {
        let (Some(cho), Some(jung)) = (at(CHO, chars.get(i)), at(JUNG, chars.get(i + 1))) else {
            out.push(chars[i]);
            i += 1;
            continue;
        };
        let jong = if at(JUNG, chars.get(i + 3)).is_some() { None } else { at(JONG, chars.get(i + 2)) };
        out.extend(char::from_u32(0xAC00 + (cho * 21 + jung) * 28 + jong.map_or(0, |j| j + 1)));
        i += if jong.is_some() { 3 } else { 2 };
    }
    out
}

/// The text with common disguises undone.
pub fn tidy(text: &str) -> String {
    let mut plain = String::new();
    for c in text.chars().filter(|c| !invisible(*c)) {
        // NFKC would turn loose Korean letters into ones that never join
        if ('\u{3130}'..='\u{318f}').contains(&c) { plain.push(c) } else { plain.extend(std::iter::once(c).nfkc()) }
    }
    let (mut out, mut run): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    for word in plain.split(' ').map(tidy_word).map(Some).chain([None]) {
        let bare = word.as_deref().map(|w| w.trim_matches(sign).to_string());
        if let Some(one) = bare.filter(|b| b.chars().count() == 1 && b.chars().all(char::is_alphabetic)) {
            run.push(one);
            continue;
        }
        // single letters in a row are one word taken apart
        if run.len() >= 3 { out.push(run.concat()) } else { out.append(&mut run) }
        run.clear();
        out.extend(word);
    }
    join_jamo(&out.join(" "))
}

#[cfg(test)]
mod tests {
    use super::tidy;

    #[test]
    fn disguised_ordinary_words_come_back() {
        for (hidden, plain) in [
            ("w.o.n.d.e.r.f.u.l day", "wonderful day"), ("w0nd3rful, really", "wonderful, really"), ("wоnderful", "wonderful"), ("soooooo good", "so good"),
            ("ㅈㅔㅍㅜㅁ 좋아요", "제품 좋아요"), ("제1품 좋아요", "제품 좋아요"), ("배 송 이 빨라요", "배송이 빨라요"), ("ｗｉｄｅ", "wide"), ("pro\u{200b}duct", "product"),
        ] {
            assert_eq!(tidy(hidden), plain);
        }
    }

    #[test]
    fn prices_times_addresses_and_ordinary_text_stay() {
        for text in ["Price 4.50 at 10:30, model X-200", "e-mail me at a.b@c.de", "well-known brand", "https://a.b/c1d", "배송이 빨라서 좋아요!", "この商品はとても良かったです。"] {
            assert_eq!(tidy(text), text);
        }
    }
}
