//! How fast the packed weights are against the published ones, for the layers of the picture model (768 x 3072) and one processor.
//! Prints a mark of the answers as well: it is the same before and after a change that only makes them faster.
use std::time::Instant;

use premium_discount_cpu_kernels::{gemm, Blocking, Epilogue, PackedBF16W, PackedQ8W, PackedW};

fn main() {
    let (n, k, threads) = (3072usize, 768usize, std::thread::available_parallelism().map_or(1, |t| t.get()));
    let mut x = 7u32;
    let mut numbers = |count: usize| -> Vec<f32> {
        (0..count).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5 }).collect()
    };
    let w = numbers(n * k);
    let (whole, q8, b16) = (PackedW::pack(&w, n, k), PackedQ8W::pack_from_f32(&w, n, k), PackedBF16W::pack_from_f32(&w, n, k));
    for rows in [16usize, 256] {
        let a = numbers(rows * k);
        let mut out = vec![0.0f32; rows * n];
        let mut timed = |name: &str, run: &dyn Fn(&mut [f32])| {
            let best = (0..3).map(|_| { let t = Instant::now(); run(&mut out); t.elapsed().as_secs_f64() }).fold(f64::MAX, f64::min);
            let mark = out.iter().fold(0u32, |m, v| m.rotate_left(5) ^ v.to_bits());
            println!("{rows} rows {name}: {:.2} ms, {:.1} billion products a second, mark {mark:08x}", best * 1e3, (rows * n * k) as f64 / best / 1e9);
        };
        timed("whole", &|out| gemm(&a, rows, &whole, out, Blocking::default(), Epilogue::Store, threads));
        timed("q8", &|out| q8.gemm(&a, rows, out, Blocking::default(), threads));
        timed("bf16", &|out| b16.gemm(&a, rows, out, Blocking::default(), threads));
    }
}
