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

fn top_k(gpu: &Gpu) {
    println!("**top_k_many, k = 10, queries per second**\n");
    println!("| library | queries | d | metric | GPU | CPU | speed-up |");
    println!("|---|---|---|---|---|---|---|");
    for (n, m) in [
        (100_000usize, 1000usize),
        (100_000, 10_000),
        (1_000_000, 1000),
    ] {
        for d in [128usize, 768] {
            let gen = |rows: usize, seed: usize| -> Vec<f32> {
                (0..rows * d)
                    .map(|i| (((i + seed) * 2654435761) % 1000) as f32 / 1000.0 - 0.5)
                    .collect()
            };
            let (lf, qf) = (gen(n, 1), gen(m, 7));
            let lib = batch::rows_from_flat(&lf, d).unwrap();
            let q = batch::rows_from_flat(&qf, d).unwrap();
            let (gl, gq) = (gpu.upload(&lib).unwrap(), gpu.upload(&q).unwrap());
            for metric in [Metric::Cosine, Metric::Euclidean] {
                let g = median(|| {
                    gpu.top_k_many(&gq, &gl, 10, metric).unwrap();
                });
                // The CPU path materialises m × n scores; skip it when that
                // would exceed ~16 GB.
                let c = if m * n <= 4_000_000_000 {
                    median(|| {
                        batch::top_k_many(&q, &lib, 10, metric).unwrap();
                    })
                } else {
                    f64::NAN
                };
                println!(
                    "| {n} | {m} | {d} | {metric:?} | {:.0} | {:.0} | {:.1}× |",
                    m as f64 / g,
                    m as f64 / c,
                    c / g
                );
            }
        }
    }
}

fn main() {
    let gpu = Gpu::new().expect("no GPU");
    if std::env::args().nth(1).as_deref() == Some("kernel") {
        println!(
            "GPU: {}\n\n**Kernel only (no readback), GFLOP/s, 2048 × 16384 outputs**\n",
            gpu.name()
        );
        println!("| d | Dot | Sq. Euclidean |");
        println!("|---|---|---|");
        for d in [32usize, 128, 768, 2048, 4096] {
            let gen = |rows: usize| -> Vec<f32> {
                (0..rows * d)
                    .map(|i| ((i * 2654435761) % 1000) as f32 / 1000.0 - 0.5)
                    .collect()
            };
            let nb: usize = std::env::var("NB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(16384);
            let (af, bf) = (gen(2048), gen(nb));
            let a = gpu.upload(&batch::rows_from_flat(&af, d).unwrap()).unwrap();
            let b = gpu.upload(&batch::rows_from_flat(&bf, d).unwrap()).unwrap();
            let reps = (4096 / d as u32).clamp(2, 64);
            let dot = gpu.kernel_gflops(&a, &b, Metric::Dot, reps).unwrap();
            let sq = gpu
                .kernel_gflops(&a, &b, Metric::SquaredEuclidean, reps)
                .unwrap();
            println!("| {d} | {dot:.0} | {sq:.0} |");
        }
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("topk") {
        println!("GPU: {}\n", gpu.name());
        top_k(&gpu);
        return;
    }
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
