//! Judges the answers that eyes gave about documents against what the documents print. Nothing here looks at a picture or knows the program that answered.
//!
//! One row for every field that a document could have: what it prints (`shown`, nothing if it does not print the field) and what was answered. A value written
//! another way is the same value (`5,700,000,000원` and `5700000000`, `2026년 1월 21일` and `2026-01-21`); one digit or letter off is another value.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct Row {
    pub case: String,
    pub field: String,
    /// What the scores are also given for on their own, for example the language of the document
    #[serde(default)]
    pub group: String,
    pub shown: Option<String>,
    pub answer: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Judged {
    Right,
    /// Another value than the printed one
    Wrong,
    /// The document prints it and nothing was answered
    Missed,
    /// The document does not print it, but there is an answer
    Invented,
}

#[derive(Debug, Clone, Serialize)]
pub struct Judgement {
    pub case: String,
    pub field: String,
    pub judged: Judged,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Counts {
    pub right: usize,
    pub wrong: usize,
    pub missed: usize,
    pub invented: usize,
}

impl Counts {
    fn add(&mut self, judged: Judged) {
        *match judged {
            Judged::Right => &mut self.right,
            Judged::Wrong => &mut self.wrong,
            Judged::Missed => &mut self.missed,
            Judged::Invented => &mut self.invented,
        } += 1;
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub rows: usize,
    pub all: Counts,
    pub by_group: BTreeMap<String, Counts>,
    pub judged: Vec<Judgement>,
}

pub fn judge_answers(rows: &[Row]) -> Report {
    let mut report = Report { rows: rows.len(), all: Counts::default(), by_group: BTreeMap::new(), judged: Vec::with_capacity(rows.len()) };
    for row in rows {
        let given = |value: &Option<String>| value.as_deref().map(str::trim).filter(|text| !text.is_empty()).map(str::to_string);
        let judged = match (given(&row.shown), given(&row.answer)) {
            (None, None) => Judged::Right,
            (Some(_), None) => Judged::Missed,
            (None, Some(_)) => Judged::Invented,
            (Some(shown), Some(answer)) => if same_value(&shown, &answer) { Judged::Right } else { Judged::Wrong },
        };
        report.all.add(judged);
        report.by_group.entry(row.group.clone()).or_default().add(judged);
        report.judged.push(Judgement { case: row.case.clone(), field: row.field.clone(), judged });
    }
    report
}

/// Whether two writings mean the same value.
pub fn same_value(one: &str, other: &str) -> bool {
    let (one, other) = (plain(one), plain(other));
    let close = |text: &str| text.replace(' ', "");
    // Korean may leave out a space without saying anything else
    if one == other || one.chars().any(|c| matches!(c, '가'..='힣')) && close(&one) == close(&other) {
        return true;
    }
    match (days(&one), days(&other)) {
        (Some(a), Some(b)) => return a == b,
        (None, None) => {}
        // A quarter and its first and last day are one time
        (a, b) => return matches!((a.or_else(|| months(&one)), b.or_else(|| months(&other))), (Some(a), Some(b)) if a == b),
    }
    match (months(&one), months(&other)) {
        (Some(a), Some(b)) => return a == b,
        (None, None) => {}
        _ => return false,
    }
    if let (Some(a), Some(b)) = (paper(&one), paper(&other)) {
        if a.named || b.named {
            return a.number == b.number && a.words == b.words;
        }
    }
    // 1.025 and 1,025: whoever wrote both means two numbers, and which one is a thousand times the other nobody can say here
    if matches!((lone_sign(&one), lone_sign(&other)), (Some(a), Some(b)) if a != b) {
        return false;
    }
    matches!((amount(&one), amount(&other)), (Some(a), Some(b)) if a.0 == b.0 && same_unit(&a.1, &b.1))
}

/// The one sign of a number that may stand for thousands or for the decimal point: three digits stand after it, one to three before it.
fn lone_sign(text: &str) -> Option<char> {
    let number: String = text.chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit() || matches!(c, ',' | '.')).collect();
    let (whole, rest) = number.split_once([',', '.'])?;
    ((1..=3).contains(&whole.len()) && whole != "0" && rest.len() == 3 && rest.chars().all(|c| c.is_ascii_digit())).then(|| number.chars().find(|c| matches!(c, ',' | '.')))?
}

/// Narrow signs for full-width ones, the digits 0 to 9 for the Arabic ones, one space for many, no difference between large and small letters, and none
/// between `Nr. 5` and `Nr 5`. Between signs of a script without spaces a space says nothing.
fn plain(text: &str) -> String {
    let signs: Vec<char> = text.chars().map(|c| match c {
        '\u{ff01}'..='\u{ff5e}' => char::from_u32(c as u32 - 0xfee0).unwrap_or(c),
        '\u{0660}'..='\u{0669}' => char::from(b'0' + (c as u32 - 0x0660) as u8),
        '\u{06f0}'..='\u{06f9}' => char::from(b'0' + (c as u32 - 0x06f0) as u8),
        '\u{066a}' => '%',
        '\u{066b}' => '.',
        '\u{066c}' => ',',
        '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
        '\u{301c}' => '~',
        '\u{2018}' | '\u{2019}' => '\'',
        '\u{ffe5}' => '¥',
        'º' | '°' => 'o',
        c if c.is_whitespace() => ' ',
        c => c,
    }).flat_map(char::to_lowercase).collect();
    let mut out = String::new();
    for (at, &c) in signs.iter().enumerate() {
        let (before, after) = (out.chars().last(), signs[at + 1..].iter().copied().find(|c| *c != ' '));
        match c {
            ' ' if before.is_none_or(|b| b == ' ' || unspaced(b)) || after.is_none_or(unspaced) => {}
            // The full stop of a short word (`Nr.`, `n.o`), not the one between digits
            '.' if before.is_some_and(|b| b.is_alphabetic() && !unspaced(b)) && signs.get(at + 1).is_none_or(|next| *next == ' ' || *next == 'o') => {}
            // "12, rue de la Paix": a comma beside a word parts the lines of an address and says nothing more. The one inside a number has no space behind it
            ',' if signs.get(at + 1) == Some(&' ') && (before.is_some_and(char::is_alphabetic) || after.is_some_and(char::is_alphabetic)) => {}
            c => out.push(c),
        }
    }
    out
}

/// The number of a paper apart from the words around it.
struct Paper {
    /// Sign for sign: 0417 is not 417, ST-8575 is not 8575
    number: String,
    words: Vec<String>,
    /// Whether it says itself that it is a number: "no.", "番号"
    named: bool,
}

/// Words that say "number" and nothing about the paper
const NUMBERS: &[&str] = &["no", "nr", "n", "nro", "num", "number", "numero", "número", "numéro", "nummer", "numer", "číslo", "č", "#", "№", "رقم", "رقمها", "番号", "编号", "編號", "号码", "号", "第", "번호", "번", "호", "제"];

/// "Invoice no. 88213", "88213 invoice" and "Invoice: 88213" name one paper, "Order 88213" another. `None` unless there is exactly one number.
fn paper(text: &str) -> Option<Paper> {
    let inside = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '/' | '.' | '_');
    let (mut words, mut numbers, mut now, mut named) = (Vec::new(), Vec::new(), String::new(), text.contains(['#', '№']));
    let mut close = |now: &mut String| {
        let mut run = std::mem::take(now);
        // no.88213: the word stands right before the number
        if let Some((word, rest)) = run.split_once('.').filter(|(word, rest)| NUMBERS.contains(word) && !rest.is_empty()) {
            (named, run) = (true, (rest.to_string(), word).0);
        }
        let run = run.trim_matches(['.', '-', '/', '_']).to_string();
        if run.is_empty() {
        } else if run.chars().any(|c| c.is_ascii_digit()) {
            numbers.push(run);
        } else {
            words.push(run);
        }
    };
    for c in text.chars() {
        // letters of another script end a number and begin a word: 注文7719
        if now.chars().next_back().is_some_and(|last| c.is_alphanumeric() && inside(c) != inside(last) && !(last.is_alphabetic() && c.is_alphabetic() && !unspaced(c) && !unspaced(last))) {
            close(&mut now);
        }
        if c.is_alphanumeric() || inside(c) { now.push(c) } else { close(&mut now) }
    }
    close(&mut now);
    let [number] = &numbers[..] else { return None };
    let mut kept = Vec::new();
    for word in words {
        let word = word.strip_prefix("ال").map_or(word.clone(), str::to_string);
        if NUMBERS.contains(&word.as_str()) {
            named = true;
            continue;
        }
        // Rechnungsnummer, 注文番号, 주문번호: the paper and the word for number in one
        let paper = ["snummer", "nummer", "番号", "编号", "編號", "번호", "号"].iter().find_map(|end| word.strip_suffix(end)).filter(|rest| !rest.is_empty());
        named |= paper.is_some();
        kept.push(paper.map_or(word.clone(), str::to_string));
    }
    kept.sort();
    Some(Paper { number: number.clone(), words: kept, named })
}

const QUARTERS: &[&str] = &["quarter", "quartal", "trimestre", "trim", "kwartaal", "čtvrtletí", "四半期", "季度", "분기", "ربع", "الربع"];
const FIRSTS: [&[&str]; 4] = [
    &["first", "erstes", "ersten", "primer", "premier", "primeiro", "primo", "eerste", "první", "一", "الأول", "i"],
    &["second", "zweites", "zweiten", "segundo", "deuxième", "secondo", "tweede", "druhé", "二", "الثاني", "ii"],
    &["third", "drittes", "dritten", "tercer", "troisième", "terceiro", "terzo", "derde", "třetí", "三", "الثالث", "iii"],
    &["fourth", "viertes", "vierten", "cuarto", "quatrième", "quarto", "vierde", "čtvrté", "四", "الرابع", "iv"],
];

/// The first and the last day of the months that a text names if it names nothing else: a quarter, one month, or one to another.
fn months(text: &str) -> Option<Vec<(u32, u32, u32)>> {
    let mut words: Vec<String> = Vec::new();
    let kind = |c: char| if c.is_ascii_digit() { 0 } else if unspaced(c) { 1 } else if c.is_alphabetic() { 2 } else { 3 };
    for c in text.chars() {
        match words.last_mut().filter(|word| word.chars().next_back().map(kind) == Some(kind(c))) {
            Some(word) => word.push(c),
            None => words.push(c.to_string()),
        }
    }
    let words: Vec<&str> = words.iter().map(String::as_str).filter(|w| w.chars().any(char::is_alphanumeric)).collect();
    let years: Vec<u32> = words.iter().filter(|w| w.len() == 4).filter_map(|w| w.parse().ok()).filter(|y| (1900..2200).contains(y)).collect();
    let small: Vec<u32> = words.iter().filter(|w| w.len() <= 2).filter_map(|w| w.parse().ok()).collect();
    if words.iter().filter(|w| w.starts_with(|c: char| c.is_ascii_digit())).count() != years.len() + small.len() || years.is_empty() || years.len() > 2 || words.iter().any(|w| ["日", "일"].contains(w)) {
        return None;
    }
    let last = |year: u32, month: u32| match month { 2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29, 2 => 28, 4 | 6 | 9 | 11 => 30, _ => 31 };
    let span = |from: (u32, u32), to: (u32, u32)| Some(vec![(from.0, from.1, 1), (to.0, to.1, last(to.0, to.1))]);
    let quarter = words.iter().any(|w| QUARTERS.iter().any(|q| w.contains(q)) || matches!(*w, "q" | "t"));
    let known = |w: &str| AROUND_DAYS.contains(&w) || w.chars().all(|c| "年月第度的至到からまで".contains(c)) || matches!(w, "in" | "im" | "o" | "e" | "th" | "st" | "nd" | "rd" | "º" | "ª" | "third" | "제" | "월" | "년" | "에서" | "~" | "through" | "till" | "a" | "à" | "l" | "عام" | "سنة" | "شهر" | "roku" | "rok");
    if quarter {
        let ordinal = words.iter().filter_map(|w| FIRSTS.iter().position(|names| names.contains(w) || w.chars().any(unspaced) && names.iter().any(|n| n.chars().all(unspaced) && w.contains(n) && !w.contains("四半期")))).map(|at| at as u32 + 1).next();
        let number = match (&small[..], ordinal) { ([n], None) => *n, ([], Some(n)) => n, _ => return None };
        let stray = words.iter().any(|w| !w.starts_with(|c: char| c.is_ascii_digit()) && !matches!(*w, "q" | "t") && !QUARTERS.iter().any(|q| w.contains(q)) && !FIRSTS.iter().any(|names| names.contains(w)) && !known(w));
        return (!stray && (1..=4).contains(&number) && years.len() == 1).then(|| span((years[0], number * 3 - 2), (years[0], number * 3))).flatten();
    }
    let mut named: Vec<u32> = Vec::new();
    for word in &words {
        if word.starts_with(|c: char| c.is_ascii_digit()) || known(word) {
            continue;
        }
        named.push(month(word)?);
    }
    // 2010.5 is an amount. Numbers alone are a month only as people write one: 06/2026, 2026-06, 2026年6月
    if named.is_empty() && !text.contains(['/', '-', '月', '월']) || named.is_empty() && text.contains('.') {
        return None;
    }
    let found = if named.is_empty() { small.clone() } else if small.is_empty() { named } else { return None };
    if found.iter().any(|m| !(1..=12).contains(m)) {
        return None;
    }
    match (&found[..], &years[..]) {
        ([one], [year]) => span((*year, *one), (*year, *one)),
        ([from, to], [year]) => span((*year, *from), (*year, *to)).filter(|_| from <= to),
        ([from, to], [first, second]) => span((*first, *from), (*second, *to)),
        _ => None,
    }
}

/// Chinese and Japanese signs. Korean is written with spaces, but one before a counting word says nothing either.
fn unspaced(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}')
}

/// The names of the twelve months in twelve languages; Chinese, Japanese and Korean count them. A name may be cut after three letters or more.
const MONTHS: [&[&str]; 9] = [
    &["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"],
    &["januar", "februar", "märz", "april", "mai", "juni", "juli", "august", "september", "oktober", "november", "dezember"],
    &["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"],
    &["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"],
    &["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"],
    &["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"],
    &["ledna", "února", "března", "dubna", "května", "června", "července", "srpna", "září", "října", "listopadu", "prosince"],
    &["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"],
    &["januari", "februari", "maart", "april", "mei", "juni", "juli", "augustus", "september", "oktober", "november", "december"],
];

/// What may stand around days without saying anything else about them.
const AROUND_DAYS: &[&str] = &["of", "the", "from", "to", "until", "vom", "bis", "zum", "de", "del", "al", "a", "au", "du", "le", "au", "en", "met", "em", "até", "od", "do", "dal", "van", "tot", "t", "m", "من", "إلى", "から", "まで", "至", "到", "부터", "까지", "일부터", "일까지", "st", "nd", "rd", "th", "er", "o", "年", "月", "日", "년", "월", "일"];

/// The month of a name, if all languages that know the name mean the same one.
fn month(word: &str) -> Option<u32> {
    let mut found = MONTHS.iter().flat_map(|names| (1u32..).zip(names.iter())).filter(|(_, name)| **name == word || word.chars().count() >= 3 && name.starts_with(word)).map(|(number, _)| number);
    let first = found.next()?;
    found.all(|other| other == first).then_some(first)
}

enum Part {
    Number(u32, usize),
    Month(u32),
}

/// The days that a text names if it names nothing else: one, or the two ends of a time. Of three numbers with the year at the end the first is the day, as
/// everywhere but in the United States; so 03/04/2026 is not 04/03/2026.
fn days(text: &str) -> Option<Vec<(u32, u32, u32)>> {
    // 2024年7月から9月まで names two months, not the ninth of July
    if text.contains(['月', '월']) && !text.contains(['日', '일']) {
        return None;
    }
    let text = counted(text);
    let mut parts: Vec<Part> = Vec::new();
    let mut signs = text.chars().peekable();
    while let Some(&c) = signs.peek() {
        let mut word = String::new();
        if c.is_ascii_digit() {
            while let Some(d) = signs.next_if(char::is_ascii_digit) {
                word.push(d);
            }
            parts.push(Part::Number(word.parse().ok()?, word.len()));
        } else if c.is_alphabetic() {
            while let Some(d) = signs.next_if(|d| d.is_alphabetic() && unspaced(*d) == unspaced(c)) {
                word.push(d);
            }
            match month(&word) {
                Some(number) => parts.push(Part::Month(number)),
                None if AROUND_DAYS.contains(&word.as_str()) => {}
                // 日から, 日至: signs that stand together
                None if unspaced(c) && word.chars().all(|sign| "年月日至到からまで".contains(sign)) => {}
                None => return None,
            }
        } else if matches!(c, ' ' | '-' | '.' | '/' | ',' | '~') {
            signs.next();
        } else {
            return None;
        }
    }
    use Part::{Month as M, Number as N};
    let days = match parts[..] {
        [_, _, _] => vec![day(&parts)?],
        [N(from, _), N(to, _), M(month), N(year, 4)] | [M(month), N(from, _), N(to, _), N(year, 4)] => vec![(year, month, from), (year, month, to)],
        [N(from, _), M(first), N(to, _), M(last), N(year, 4)] | [N(year, 4), N(first, _), N(from, _), N(last, _), N(to, _)] | [N(from, _), N(first, _), N(to, _), N(last, _), N(year, 4)] | [M(first), N(from, _), M(last), N(to, _), N(year, 4)] => vec![(year, first, from), (year, last, to)],
        [_, _, _, _, _, _] => vec![day(&parts[..3])?, day(&parts[3..])?],
        _ => return None,
    };
    let real = |days: &[(u32, u32, u32)]| days.iter().all(|&(year, month, day)| (1900..2200).contains(&year) && (1..=12).contains(&month) && (1..=31).contains(&day));
    if real(&days) {
        return Some(days);
    }
    // 03/31/2026 can only be read with the month first, so the whole text is
    let turned: Vec<_> = days.iter().map(|&(year, month, day)| (year, day, month)).collect();
    (parts.chunks(3).all(|part| matches!(part, [N(..), N(..), N(_, 4)])) && real(&turned)).then_some(turned)
}

fn day(parts: &[Part]) -> Option<(u32, u32, u32)> {
    use Part::{Month as M, Number as N};
    match *parts {
        [N(year, 4), N(month, 1..=2), N(day, 1..=2)] | [N(day, 1..=2), N(month, 1..=2), N(year, 4)] | [N(day, 1..=2), M(month), N(year, 4)] | [M(month), N(day, 1..=2), N(year, 4)] => Some((year, month, day)),
        _ => None,
    }
}

/// A day written with Chinese numbers, or in the years of an emperor, as one with digits.
fn counted(text: &str) -> String {
    if !["年", "月", "日"].iter().all(|sign| text.contains(sign)) {
        return text.to_string();
    }
    let digit = |c: char| "〇一二三四五六七八九".chars().position(|d| d == c);
    let (signs, mut out) = (text.chars().collect::<Vec<_>>(), String::new());
    for (at, &c) in signs.iter().enumerate() {
        let (before, after) = (at.checked_sub(1).and_then(|i| digit(signs[i])), signs.get(at + 1).and_then(|c| digit(*c)));
        match (c, digit(c)) {
            (_, Some(d)) => out.push_str(&d.to_string()),
            ('十', _) => out.push_str(match (before, after) { (None, None) => "10", (None, _) => "1", (_, None) => "0", _ => "" }),
            _ => out.push(c),
        }
    }
    for (era, begins) in [("令和", 2018), ("平成", 1988)] {
        if let Some((before, rest)) = out.split_once(era) {
            let rest = rest.replacen('元', "1", 1);
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if let Ok(year) = digits.parse::<u32>() {
                return format!("{before}{}{}", begins + year, &rest[digits.len()..]);
            }
        }
    }
    out
}

/// Names of one currency or unit. The first of a row stands for all.
const UNITS: &[&[&str]] = &[
    &["eur", "€", "euro", "euros", "유로", "ユーロ", "欧元", "يورو"], &["usd", "$", "us$", "ドル", "美元", "달러", "dollar", "dollars"], &["gbp", "£"], &["jpy", "円", "엔"], &["cny", "元", "rmb", "人民币", "위안"], &["krw", "₩", "원"],
    &["brl", "r$", "reais", "real"], &["czk", "kč"], &["sar", "ر.س", "ريال"], &["aed", "د.إ", "درهم"], &["%", "percent", "prozent", "por cento", "per cento", "procent", "por ciento", "pour cent", "퍼센트"],
    &["kg", "kilogram", "kilograms", "kilogramm", "kilogramme", "kilogrammes", "kilogramos", "kilogramas", "chilogrammi", "kilo", "킬로그램", "千克", "公斤", "キログラム", "كغ", "كجم"], &["dinar", "دينار"],
    &["l", "litre", "litres", "liter", "liters", "litro", "litros", "litri", "litrů", "リットル", "리터", "升", "لتر"],
    &["pcs", "pc", "pieces", "piece"], &["stk", "stück"], &["unidades", "uds", "un", "unidad", "unidade"], &["pièces", "pièce", "p"], &["pz", "pezzi"], &["st", "stuks"], &["ks", "kusů"],
];

fn unit(text: &str) -> &str {
    UNITS.iter().find(|names| names.contains(&text)).map_or(text, |names| names[0])
}

/// Words that make a number larger, and by how many zeros
const LARGER: &[(&str, i32)] = &[
    ("billion", 9), ("bn", 9), ("milliarden", 9), ("milliarde", 9), ("mrd", 9), ("mld", 9), ("mil millones", 9), ("mil milhões", 9), ("bilhões", 9), ("bilhão", 9), ("milliards", 9), ("milliard", 9), ("miliardi", 9), ("miliardo", 9), ("miljard", 9), ("miliardy", 9), ("miliard", 9), ("مليار", 9),
    ("million", 6), ("millions", 6), ("millionen", 6), ("mio", 6), ("millones", 6), ("milhões", 6), ("milioni", 6), ("miljoen", 6), ("milionů", 6), ("miliony", 6), ("مليون", 6), ("億", 8), ("亿", 8), ("억", 8), ("万", 4), ("만", 4),
];
const TONS: &[&str] = &["t", "ton", "tons", "tonne", "tonnes", "tonnen", "toneladas", "tonnellate", "tun", "톤", "吨", "トン", "طن"];

/// The yen and the yuan have one sign, a unit may have an ending, and a number without a unit is not another number.
fn same_unit(one: &str, other: &str) -> bool {
    let yen = |a: &str, b: &str| a == "¥" && matches!(b, "jpy" | "cny");
    let ending = |a: &str, b: &str| a.chars().count() >= 4 && b.starts_with(a);
    one.is_empty() || other.is_empty() || one == other || yen(one, other) || yen(other, one) || ending(one, other) || ending(other, one)
}

/// How many zeros the words after a number add, and what is left of them.
fn larger(after: &str) -> (i32, &str) {
    let found = LARGER.iter().filter_map(|&(word, zeros)| {
        let rest = after.strip_prefix(word)?;
        // A word of letters ends where the letters end; a sign like 억 may have the next one beside it
        let ends = !word.is_ascii() && word.chars().count() == 1 || !rest.starts_with(char::is_alphabetic);
        ends.then_some((word.len(), zeros, rest.trim_start()))
    });
    found.max_by_key(|(length, _, _)| *length).map_or((0, after), |(_, zeros, rest)| (zeros, ["de ", "di ", "d'"].iter().find_map(|word| rest.strip_prefix(word)).unwrap_or(rest)))
}

/// A number and what stands beside it (a currency, a unit). `None` if the text is no single number: marks and numbers of papers keep every sign.
/// The number is its digits without zeros at the end, and how many zeros follow (or, below 0, how many digits stand after the point).
fn amount(text: &str) -> Option<((bool, String, i32), String)> {
    let first = text.find(|c: char| c.is_ascii_digit())?;
    let end = text.rfind(|c: char| c.is_ascii_digit())? + 1;
    let (before, number, after) = (text[..first].trim(), &text[first..end], text[end..].trim());
    let (minus, before) = match before.strip_prefix('-').or_else(|| before.strip_suffix('-')) {
        Some(rest) => (true, rest.trim()),
        None => (false, before),
    };
    if !number.chars().all(|c| c.is_ascii_digit() || matches!(c, ',' | '.' | ' ' | '\'')) {
        return None;
    }
    let (mut zeros, after) = larger(after);
    let beside = match (unit(before), unit(after)) {
        (one, "") | ("", one) => one,
        (one, other) if one == other => one,
        _ => return None,
    };
    let beside = if TONS.contains(&beside) {
        zeros += 3;
        "kg"
    } else {
        beside
    };
    let known = UNITS.iter().any(|names| names[0] == beside);
    let short = beside.chars().count() <= 4 && !beside.chars().any(|c| matches!(c, '-' | '/' | '#' | ':' | '_'));
    let word = before.is_empty() && beside.chars().count() <= 14 && beside.chars().all(char::is_alphabetic);
    if !known && !short && !word {
        return None;
    }
    // The last sign is the decimal one, unless three digits stand after it (1.250 and 1,250 are one thousand two hundred and fifty; 0,050 is not) or it stands there twice.
    let point = number.rfind([',', '.']).filter(|&at| (number.len() - at - 1 != 3 || &number[..at] == "0") && number.matches(&number[at..=at]).count() == 1);
    let digits = |part: &str| part.chars().filter(char::is_ascii_digit).collect::<String>();
    let (whole, rest) = point.map_or((number, ""), |at| (&number[..at], &number[at + 1..]));
    let groups: Vec<&str> = whole.split([',', '.', ' ', '\'']).collect();
    if groups.len() > 1 && (groups[1..].iter().any(|group| group.len() != 3) || !(1..=3).contains(&groups[0].len())) {
        return None;
    }
    let (whole, rest) = (digits(whole), digits(rest));
    // A number that starts with 0 is a mark, not an amount: 0012 is not 12
    if whole.len() > 1 && whole.starts_with('0') {
        return None;
    }
    zeros -= rest.len() as i32;
    let all = format!("{whole}{rest}");
    let all = all.trim_start_matches('0');
    let short = all.trim_end_matches('0');
    zeros += (all.len() - short.len()) as i32;
    Some(((minus && !short.is_empty(), short.to_string(), if short.is_empty() { 0 } else { zeros }), beside.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_value_may_be_written_another_way() {
        for (one, other) in [
            ("5,700,000,000원", "5700000000"), ("1.250,00 €", "1,250.00"), ("1 250,5", "1250.50"), ("₩12,000", "12000"), ("2026년 1월 21일", "2026-01-21"), ("2026.01.21", "2026/1/21"),
            ("2026-02-02 ~ 2026-11-29", "2026-02-02~2026-11-29"), ("ＣＴ－ＨＢ－659", "CT-HB-659"), ("Copperleaf  Ltd", "copperleaf ltd"), ("-3,000", "-3000"),
            ("€75", "75,00 EUR"), ("R$ 980,00", "980,00 reais"), ("¥1,234", "1,234円"), ("人民币 1,200元", "1200"), ("١٬٢٣٤٬٥٠٠ ريال", "SAR 1,234,500"), ("12 Stück", "12 Stk."), ("15 percent", "15%"),
            ("4. März 2026", "04.03.2026"), ("March 4th, 2026", "2026-03-04"), ("令和8年3月4日", "2026-03-04"), ("二〇二六年十二月二十四日", "2026-12-24"), ("4 sept 2026", "4. 9. 2026"),
            ("January 1 to 31, 2026", "2026-01-01 - 2026-01-31"), ("2026年1月1日から1月31日まで", "2026/01/01～2026/01/31"), ("Nr. 88213", "nr 88213"),
            ("2.5억 원", "250,000,000원"), ("125만 원", "1,250,000원"), ("2,5 mld. Kč", "2 500 000 000 Kč"), ("2,5 miliardi di euro", "2.500.000.000 €"), ("12,5 t", "12.500 kg"), ("0,05 €", "0,050 €"),
            ("1. 7. – 30. 9. 2025", "od 1. července do 30. září 2025"), ("2025.07.01 ~ 2025.09.30", "2025년 7월 1일부터 9월 30일까지"), ("김민수", "김 민수"), ("1,025.50 USD", "1.025,50 USD"), ("1.025 €", "1025 EUR"), ("Jan 1 to Mar 31, 2025", "2025-01-01 to 2025-03-31"), ("240 litros", "240 L"), ("240 صندوق", "240 صندوقاً"), ("第 88213 号", "第88213号"),
            ("Invoice no. 4711", "Invoice 4711"), ("Rechnungsnummer: 4711", "Rechnung Nr. 4711"), ("n. ordine 312/2025", "ordine n. 312/2025"), ("注文番号 7719", "注文 No.7719"), ("주문번호 7719", "주문 7719번"),
            ("Q3 2024", "July to September 2024"), ("3. Quartal 2024", "2024-07-01 - 2024-09-30"), ("2024年第3四半期", "2024年7月から9月まで"), ("2024년 3분기", "2024년 7월 ~ 9월"), ("2º trimestre de 2023", "abril a junio de 2023"),
            ("06/2026", "June 2026"), ("01/01/2026 – 03/31/2026", "2026-01-01 - 2026-03-31"), ("7, avenue Foch, Paris", "7 avenue Foch Paris"), ("75,50 유로", "EUR 75.50"), ("2010.5", "2,010.50"), ("2024.1", "2,024.10"),
        ] {
            assert!(same_value(one, other) && same_value(other, one), "{one} is {other}");
        }
    }

    #[test]
    fn a_value_that_is_nearly_right_is_wrong() {
        for (one, other) in [
            ("5,700,000,000원", "5700000001"), ("125,000", "12500"), ("1.25", "125"), ("12.50 USD", "12.50 EUR"), ("CT-HB-2026-659", "CT-HB-2026-626"), ("KKS-10LAA10", "KKS-1OLAA10"),
            ("2026-01-21", "2026-01-12"), ("2026-02-02 ~ 2026-11-29", "2026-02-02"), ("03/04/2026", "04/03/2026"), ("Copperleaf", "Cupperleaf"), ("0012", "12"), ("3,000", "-3,000"),
            ("6205.20", "2026-06-20"), ("ST-8575", "8575"),
            ("1,234円", "1,234元"), ("$ 800", "€ 800"), ("4 mars 2026", "4 mai 2026"), ("04/03/2026", "03/04/2026"), ("2026年1月1日から1月31日まで", "2026年1月1日"), ("第0417号", "第417号"),
            ("12 kg", "12 pcs"), ("12.5 t", "12.5 kg"), ("2.5억 원", "2.5만 원"), ("2,5 mld. Kč", "2,5 mio Kč"), ("0.05", "0.5"), ("240 boxes", "240 bags"), ("5 m", "5 mm"), ("김민수", "김민주"), ("1.025 €", "1,025 €"), ("R$ 1.025", "R$ 1,025"), ("240 l", "240 kg"), ("二〇二六年十二月二十四日", "2026-12-14"), ("juin 2026", "juillet 2026"),
            ("Invoice no. 4711", "Order no. 4711"), ("Invoice no. 0417", "Invoice 417"), ("Invoice no. 4711", "Invoice no. 4712"), ("Q2 2023", "Q3 2023"), ("Q2 2023", "April to May 2023"), ("Q2 2023", "Q2 2024"),
            ("01/02/2026 – 03/31/2026", "2026-02-01 - 2026-03-31"), ("7, avenue Foch", "17, avenue Foch"), ("3 of 4", "3/4 2026"), ("June 2026", "2026-06-01"), ("12 kg", "no. 12"), ("2010.5", "2010-05"),
        ] {
            assert!(!same_value(one, other) && !same_value(other, one), "{one} is not {other}");
        }
    }

    #[test]
    fn what_is_missing_and_what_is_made_up_are_told_apart() {
        let row = |group: &str, shown: Option<&str>, answer: Option<&str>| Row { case: "a".into(), field: "f".into(), group: group.into(), shown: shown.map(Into::into), answer: answer.map(Into::into) };
        let report = judge_answers(&[row("ko", Some("1"), Some("1")), row("ko", None, None), row("ko", Some("1"), Some("2")), row("cs", Some("1"), None), row("cs", Some("1"), Some("  ")), row("cs", None, Some("7"))]);
        assert_eq!(report.judged.iter().map(|one| one.judged).collect::<Vec<_>>(), [Judged::Right, Judged::Right, Judged::Wrong, Judged::Missed, Judged::Missed, Judged::Invented]);
        assert_eq!((report.all.right, report.all.wrong, report.all.missed, report.all.invented), (2, 1, 2, 1));
        assert_eq!((report.by_group["cs"].missed, report.by_group["ko"].right), (2, 2));
    }
}
