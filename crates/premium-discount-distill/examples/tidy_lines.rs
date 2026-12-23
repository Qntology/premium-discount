//! `tidy` for one JSON string per input line; prints JSON strings.
use std::io::BufRead;

fn main() {
    for line in std::io::stdin().lock().lines() {
        let text: String = serde_json::from_str(&line.expect("UTF-8 input")).expect("a JSON string");
        println!("{}", serde_json::to_string(&premium_discount_distill::tidy::tidy(&text)).expect("a string"));
    }
}
