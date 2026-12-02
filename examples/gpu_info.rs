//! Prints the GPU adapter `similarity::gpu` would use; `--tune` runs
//! `Gpu::autotune` and caches the result.
fn main() {
    match similarity::gpu::Gpu::new() {
        Ok(g) => {
            println!(
                "{} (cooperative matrices: {})",
                g.name(),
                g.uses_cooperative_matrices()
            );
            if std::env::args().any(|a| a == "--tune") {
                match g.autotune() {
                    Ok(t) => println!("tuned: {t}"),
                    Err(e) => println!("tuning failed: {e}"),
                }
            }
        }
        Err(e) => println!("no GPU: {e}"),
    }
}
