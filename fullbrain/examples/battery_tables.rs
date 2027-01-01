use std::path::Path;
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "usage: battery_tables <results-dir> <reference-dir>");
    fruitfly_fullbrain::battery::write_tables(Path::new(&args[1]), Some(Path::new(&args[2])))
}
