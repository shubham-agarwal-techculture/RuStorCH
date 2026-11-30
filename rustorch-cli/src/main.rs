//! `RuStorCH` command-line status tool.

fn main() {
    println!(
        "RuStorCH {} - status: {}",
        env!("CARGO_PKG_VERSION"),
        rustorch::status()
    );
}
