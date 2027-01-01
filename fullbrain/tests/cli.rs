use std::path::{Path, PathBuf};
use std::process::Command;

#[test]
fn cli_stats_reach_simulation_outputs_and_unknown_ids() {
    let bin = env!("CARGO_BIN_EXE_ffb");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let stats = Command::new(bin)
        .args(["--threads", "1", "stats", "--data"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert!(stats.status.success());
    let stats: serde_json::Value = serde_json::from_slice(&stats.stdout).unwrap();
    assert_eq!(stats["total_synapses"], 20);
    let reach = Command::new(bin)
        .args(["--threads", "1", "reach", "--data"])
        .arg(&fixture)
        .args(["--from", "sensory", "--to", "descending,motor"])
        .output()
        .unwrap();
    assert!(reach.status.success());
    let reach: serde_json::Value = serde_json::from_slice(&reach.stdout).unwrap();
    assert_eq!(reach["reachable_targets"], 1);

    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let temp = Temp(std::env::temp_dir().join(format!("ffb_cli_{}", std::process::id())));
    std::fs::create_dir(&temp.0).unwrap();
    let json_out = temp.0.join("rates.json");
    let raster_out = temp.0.join("raster.tsv");
    let counts_out = temp.0.join("counts.tsv");
    let run = |out: &Path| {
        Command::new(bin)
            .args(["--threads", "1", "sim", "--data"])
            .arg(&fixture)
            .arg("--stim-root-ids")
            .arg(fixture.join("stim.txt"))
            .args([
                "--rate", "10000", "--t-ms", "1", "--trials", "2", "--seed", "7", "--out",
            ])
            .arg(out)
            .arg("--raster-root-ids")
            .arg(fixture.join("stim.txt"))
            .arg("--raster-out")
            .arg(&raster_out)
            .arg("--trial-counts-out")
            .arg(&counts_out)
            .output()
            .unwrap()
    };
    let result = run(&json_out);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let result: serde_json::Value = serde_json::from_slice(&std::fs::read(&json_out).unwrap()).unwrap();
    assert_eq!(result["neurons"][0]["mean_rate_hz"], 5000.0);
    assert_eq!(result["neurons"][0]["total_spikes"], 10);
    assert_eq!(result["neurons"][0]["sample_sd_rate_hz"], 0.0);
    assert_eq!(result["neurons"][0]["root_id"], "100");
    assert_eq!(std::fs::read_to_string(&raster_out).unwrap().lines().count(), 11);
    assert_eq!(std::fs::read_to_string(&counts_out).unwrap().lines().count(), 13);
    let tsv_out = temp.0.join("rates.tsv");
    assert!(run(&tsv_out).status.success());
    assert!(temp.0.join("rates.metadata.json").exists());
    assert_eq!(std::fs::read_to_string(&tsv_out).unwrap().lines().count(), 7);

    let bad = temp.0.join("bad_ids.txt");
    std::fs::write(&bad, "99999999\n").unwrap();
    let bad_out = temp.0.join("bad.json");
    let failed = Command::new(bin)
        .args(["--threads", "1", "sim", "--data"])
        .arg(&fixture)
        .arg("--stim-root-ids")
        .arg(bad)
        .arg("--out")
        .arg(&bad_out)
        .output()
        .unwrap();
    assert!(!failed.status.success());
    assert!(!bad_out.exists());
}
