//! Prints the GPU adapter `similarity::gpu` would use.
fn main() {
    match similarity::gpu::Gpu::new() {
        Ok(g) => println!("{}", g.name()),
        Err(e) => println!("no GPU: {e}"),
    }
}
