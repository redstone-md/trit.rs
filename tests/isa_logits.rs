//! A packed model gives the same logits, bit for bit, on every x86-64 SIMD
//! instruction set `TRIT_ISA` can name.
#![cfg(target_arch = "x86_64")]

use std::path::Path;
use std::process::Command;

use trit::data::Tokens;
use trit::dtype::DType;
use trit::io::{export_trit, load_model, ExportOptions, LoadOptions};
use trit::kernels::ternary::Isa;
use trit::prelude::*;
use trit::testing::TempDir;

/// Names the model file in a child process of this test.
const MODEL: &str = "TRIT_TEST_ISA_MODEL";

/// Prints the bits of the logits of a prompt over a KV cache and of one more token.
fn print_logits(path: &Path) {
    let model = load_model(path, &LoadOptions::default()).unwrap().model;
    let ids: Vec<u32> = (0..23).map(|i| (i * 13 + 5) % 50).collect();
    let mut cache = model.new_cache(1, 32, DType::F16).unwrap();
    let logits: Vec<f32> = no_grad(|| {
        let prompt = model.forward(&Tokens::single(&ids), Some(&mut cache)).to_vec();
        let next = model.forward(&Tokens::single(&[7]), Some(&mut cache)).to_vec();
        [prompt, next].concat()
    });
    assert!(logits.iter().all(|v| v.is_finite()));
    println!("\nisa: {:?}", trit::kernels::ternary::isa());
    println!("bits: {:x?}", logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn logits_do_not_depend_on_the_simd_isa() {
    // The instruction set is chosen once per process, so each runs in its own.
    if let Some(path) = std::env::var_os(MODEL) {
        return print_logits(Path::new(&path));
    }
    let dir = TempDir::new("isa-logits");
    for (name, blocks) in [("token", false), ("block", true)] {
        manual_seed(11);
        let mut cfg = TransformerConfig::new(50, 256, 2, 4, 2, 64);
        cfg.intermediate_size = 1024;
        cfg.activation_blocks = blocks;
        let path = dir.file(&format!("{name}.trit"));
        export_trit(&path, &Transformer::new(cfg).unwrap(), None, &ExportOptions::default()).unwrap();
        let run = |isa: Isa| {
            let out = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "logits_do_not_depend_on_the_simd_isa", "--nocapture"])
                .env(MODEL, &path)
                .env("TRIT_ISA", format!("{isa:?}").to_lowercase())
                .output()
                .unwrap();
            let text = String::from_utf8(out.stdout).unwrap();
            let line =
                |key: &str| text.lines().find_map(|l| l.strip_prefix(key)).unwrap_or_else(|| panic!("no {key} in {text}")).to_string();
            assert_eq!(line("isa: "), format!("{isa:?}"));
            line("bits: ")
        };
        let simd: Vec<Isa> = Isa::available().into_iter().filter(|&isa| isa != Isa::Scalar).collect();
        let bits: Vec<String> = simd.iter().map(|&isa| run(isa)).collect();
        assert!(bits.windows(2).all(|b| b[0] == b[1]), "{simd:?} differ with a scale per {name}");
    }
}
