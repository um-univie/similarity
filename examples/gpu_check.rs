//! Compares large GPU results with the CPU (manual check).
use similarity::batch::{self, Metric};
fn main() {
    let gpu = similarity::gpu::Gpu::new().unwrap();
    for (n, d) in [(4000usize, 2048usize), (8000, 128), (9000, 768)] {
        let flat: Vec<f32> = (0..n * d)
            .map(|i| ((i * 2654435761) % 1000) as f32 / 1000.0 - 0.5)
            .collect();
        let rows = batch::rows_from_flat(&flat, d).unwrap();
        let g = gpu.upload(&rows).unwrap();
        for metric in [Metric::Dot, Metric::Cosine, Metric::SquaredEuclidean] {
            let want = batch::cdist(&rows, &rows, metric).unwrap();
            let t = std::time::Instant::now();
            let got = gpu.cdist(&g, &g, metric).unwrap();
            let secs = t.elapsed().as_secs_f64();
            let (mut worst, mut zeros) = (0f32, 0usize);
            for (x, y) in got.data.iter().zip(&want.data) {
                worst = worst.max((x - y).abs() / (1.0 + y.abs()));
                zeros += (*x == 0.0 && *y != 0.0) as usize;
            }
            let wp = batch::pdist(&rows, metric).unwrap();
            let gp = gpu.pdist(&g, metric).unwrap();
            let pw = gp
                .iter()
                .zip(&wp)
                .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
                .fold(0f32, f32::max);
            println!("n={n} d={d} {metric:?}: cdist max rel err {worst:.1e}, wrong zeros {zeros}, {:.0} GFLOP/s; pdist max rel err {pw:.1e}", 2.0 * (n * n * d) as f64 / secs / 1e9);
        }
    }
}
