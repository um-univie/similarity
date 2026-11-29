//! Per-pair metrics on short and long vectors: similarity's SIMD functions
//! against a plain loop and a hand-written 8-lane loop (which LLVM
//! auto-vectorises), in ns per call. Prints a Markdown table.

use similarity::simd::{cosine_similarity_simd, dot_product_simd, squared_euclidean_distance_simd, Isa};
use std::hint::black_box;
use std::time::Instant;

fn plain_dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn lanes_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

fn lanes_cos(a: &[f32], b: &[f32]) -> f32 {
    let (mut d, mut na, mut nb) = ([0f32; 8], [0f32; 8], [0f32; 8]);
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            d[k] += x[k] * y[k];
            na[k] += x[k] * x[k];
            nb[k] += y[k] * y[k];
        }
    }
    let (mut d, mut na, mut nb) = (d.iter().sum::<f32>(), na.iter().sum::<f32>(), nb.iter().sum::<f32>());
    for (x, y) in ra.iter().zip(rb) {
        d += x * y;
        na += x * x;
        nb += y * y;
    }
    d / (na * nb).sqrt()
}

fn lanes_sq(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            let t = x[k] - y[k];
            acc[k] += t * t;
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        let t = x - y;
        s += t * t;
    }
    s
}

/// Median over 5 runs of the time per call, cycling through 64 vectors.
fn time(f: &dyn Fn(&[f32], &[f32]) -> f32, data: &[Vec<f32>], d: usize) -> f64 {
    let iters = (100_000_000 / d.max(16)).max(1000);
    let n = data.len();
    let mut runs: Vec<f64> = (0..5)
        .map(|_| {
            let t = Instant::now();
            let mut s = 0f32;
            for i in 0..iters {
                s += f(black_box(&data[i % n]), black_box(&data[(i + 1) % n]));
            }
            black_box(s);
            t.elapsed().as_nanos() as f64 / iters as f64
        })
        .collect();
    runs.sort_by(f64::total_cmp);
    runs[2]
}

fn main() {
    println!("**Per-pair f32 metrics, ns per call** (ISA `{:?}`; ratio = ours / best other)\n", Isa::detected());
    println!("| d | dot | plain | 8-lane | ratio | cosine | 8-lane | ratio | sq. Eucl. | 8-lane | ratio |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    let ours_dot = |a: &[f32], b: &[f32]| dot_product_simd(a, b).unwrap();
    let ours_cos = |a: &[f32], b: &[f32]| cosine_similarity_simd(a, b).unwrap();
    let ours_sq = |a: &[f32], b: &[f32]| squared_euclidean_distance_simd(a, b).unwrap();
    for d in [3usize, 4, 7, 8, 13, 16, 17, 24, 31, 32, 48, 63, 64, 100, 128, 255, 256, 1023, 1024, 4096] {
        let data: Vec<Vec<f32>> =
            (0..64).map(|r| (0..d).map(|i| ((r * 31 + i * 7) % 13) as f32 * 0.1 + 0.05).collect()).collect();
        let (dot, plain, ldot) = (time(&ours_dot, &data, d), time(&plain_dot, &data, d), time(&lanes_dot, &data, d));
        let (cos, lcos) = (time(&ours_cos, &data, d), time(&lanes_cos, &data, d));
        let (sq, lsq) = (time(&ours_sq, &data, d), time(&lanes_sq, &data, d));
        println!(
            "| {d} | {dot:.1} | {plain:.1} | {ldot:.1} | {:.2} | {cos:.1} | {lcos:.1} | {:.2} | {sq:.1} | {lsq:.1} | {:.2} |",
            dot / plain.min(ldot),
            cos / lcos,
            sq / lsq
        );
    }
}
