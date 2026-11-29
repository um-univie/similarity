//! GPU (`similarity::gpu`) against the CPU batch functions, in GFLOP/s of
//! the full product (2·n²·d), including copying results back to the host.

use similarity::batch::{self, Metric};
use similarity::gpu::Gpu;
use std::time::Instant;

fn median(mut f: impl FnMut()) -> f64 {
    f(); // warm-up (pipeline compilation, buffer allocation)
    let mut t: Vec<f64> = (0..3)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64()
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[1]
}

fn main() {
    let gpu = Gpu::new().expect("no GPU");
    println!(
        "GPU: {}, CPU backend: `{}`\n",
        gpu.name(),
        batch::dense_backend()
    );
    println!("| n | d | metric | GPU cdist | CPU cdist | GPU pdist | CPU pdist |");
    println!("|---|---|---|---|---|---|---|");
    let sizes: Vec<usize> = std::env::args()
        .nth(1)
        .map_or(vec![2000, 4000, 8000, 16000], |s| {
            s.split(',').map(|x| x.parse().unwrap()).collect()
        });
    for &n in &sizes {
        let mut full = vec![0f32; n * n];
        let mut cond = vec![0f32; n * (n - 1) / 2];
        for d in [32usize, 128, 768, 2048] {
            let flat: Vec<f32> = (0..n * d)
                .map(|i| ((i * 2654435761) % 1000) as f32 / 1000.0 - 0.5)
                .collect();
            let rows = batch::rows_from_flat(&flat, d).unwrap();
            let g = gpu.upload(&rows).unwrap();
            let flops = 2.0 * (n * n * d) as f64 / 1e9;
            for metric in [Metric::Dot, Metric::SquaredEuclidean] {
                let gc = median(|| gpu.cdist_into(&g, &g, metric, &mut full).unwrap());
                let cc = median(|| batch::cdist_into(&rows, &rows, metric, &mut full).unwrap());
                let gp = median(|| gpu.pdist_into(&g, metric, &mut cond).unwrap());
                let cp = median(|| batch::pdist_into(&rows, metric, &mut cond).unwrap());
                println!(
                    "| {n} | {d} | {metric:?} | {:.0} | {:.0} | {:.0} | {:.0} |",
                    flops / gc,
                    flops / cc,
                    flops / gp,
                    flops / cp
                );
            }
        }
    }
}
