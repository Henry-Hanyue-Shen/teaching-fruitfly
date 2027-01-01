use fruitfly_fullbrain::connectome::Connectome;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempFixture(std::path::PathBuf);
impl TempFixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "ffb_fixture_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir(&path).unwrap();
        for name in ["neurons.tsv", "edges.bin", "manifest.json"] {
            std::fs::copy(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/tiny")
                    .join(name),
                path.join(name),
            )
            .unwrap();
        }
        Self(path)
    }
}
impl Drop for TempFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fixture() -> Connectome {
    Connectome::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")).unwrap()
}

#[test]
fn fixture_csr_csc_and_degrees() {
    let graph = fixture();
    assert_eq!(graph.out_offsets, [0, 1, 2, 4, 4, 5, 5]);
    assert_eq!(graph.in_offsets, [0, 0, 2, 3, 4, 5, 5]);
    assert_eq!(graph.outgoing(2).iter().map(|e| e.post).collect::<Vec<_>>(), [1, 3]);
    assert_eq!(graph.incoming(1).iter().map(|e| e.pre).collect::<Vec<_>>(), [0, 2]);
    for i in 0..graph.neurons.len() {
        for incoming in graph.incoming(i) {
            assert_eq!(graph.edges[incoming.edge_index as usize].post as usize, i);
        }
    }
    let stats = graph.stats();
    assert_eq!((stats.n, stats.e, stats.total_synapses), (6, 5, 20));
    assert_eq!(stats.inhibitory_synapses, 3);
    assert_eq!(stats.excitatory_synapse_fraction, Some(0.85));
    assert_eq!(stats.in_degree.histogram.get(&0), Some(&2));
    assert_eq!(stats.out_degree.max, 2);
    assert_eq!(stats.counts_per_super_class["motor"], 2);
    assert_eq!((stats.weak_components.count, stats.weak_components.largest), (3, 4));
    assert_eq!((stats.strong_components.count, stats.strong_components.largest), (5, 2));
}

#[test]
fn directed_multisource_bfs_and_selectors() {
    let graph = fixture();
    let from = graph.select(&["sensory".into()]).unwrap();
    let to = graph.select(&["descending".into(), "motor".into()]).unwrap();
    let reach = graph.reach(&from, &to).unwrap();
    assert_eq!(reach.target_count, 3);
    assert_eq!(reach.reachable_targets, 1);
    assert_eq!(reach.targets[0].hops, Some(3));
    assert_eq!(reach.targets[1].hops, None);
    assert_eq!(graph.select(&["cell_type:source".into()]).unwrap(), [0]);
    assert!(graph.select(&["absent".into()]).is_err());
    assert_eq!(
        graph.reach(&[0, 2], &[3, 3, 0]).unwrap().hop_histogram.get(&1),
        Some(&1)
    );
    assert_eq!(graph.reach(&[], &[3]).unwrap().unreachable_targets, 1);
    assert!(graph.reach(&[999], &[3]).is_err());
}

#[test]
fn additional_named_columns_are_accepted() {
    let temp = TempFixture::new();
    let path = temp.0.join("neurons.tsv");
    let text = std::fs::read_to_string(&path).unwrap();
    let extended = text
        .lines()
        .enumerate()
        .map(|(i, line)| {
            if i == 0 {
                format!("{line}\tpos_x\tpos_y\tpos_z\n")
            } else {
                format!("{line}\t1.0\t2.0\t3.0\n")
            }
        })
        .collect::<String>();
    std::fs::write(path, extended).unwrap();
    assert_eq!(Connectome::load(&temp.0).unwrap().neurons.len(), 6);
}

#[test]
fn malformed_edge_files_and_manifest_counts_are_rejected() {
    for mutation in ["magic", "short", "endpoint", "sign", "zero", "unsorted", "manifest"] {
        let temp = TempFixture::new();
        let path = temp.0.join("edges.bin");
        let mut data = std::fs::read(&path).unwrap();
        match mutation {
            "magic" => data[0] = 0,
            "short" => {
                data.pop();
            }
            "endpoint" => data[24..28].copy_from_slice(&999u32.to_le_bytes()),
            "sign" => data[36..40].copy_from_slice(&0i32.to_le_bytes()),
            "zero" => data[32..36].copy_from_slice(&0u32.to_le_bytes()),
            "unsorted" => data[40..44].copy_from_slice(&0u32.to_le_bytes()),
            "manifest" => std::fs::write(temp.0.join("manifest.json"), r#"{"N":7,"E":5}"#).unwrap(),
            _ => unreachable!(),
        }
        if mutation == "unsorted" {
            data[44..48].copy_from_slice(&0u32.to_le_bytes());
        }
        std::fs::write(path, data).unwrap();
        assert!(Connectome::load(&temp.0).is_err(), "accepted {mutation}");
    }
}
