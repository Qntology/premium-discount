//! Judge one text per input line: prints 1 (profane) or 0 (clean).

use std::io::BufRead;

use premium_discount_filter::{LocalFilter, Verdict};

fn main() {
    let filter = LocalFilter::default();
    for line in std::io::stdin().lock().lines() {
        println!("{}", u8::from(filter.judge(&line.expect("UTF-8 input")) == Verdict::Profane));
    }
}
