//! Parse a HuggingFace config.json through trit's importer and print the
//! resolved transformer configuration — a quick check for new model families.
fn main() {
    let path = std::env::args().nth(1).expect("usage: parse_cfg <config.json>");
    let text = std::fs::read_to_string(path).expect("read");
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    match trit::io::hf::config_from_hf(&v, true) {
        Ok(cfg) => {
            println!("hidden {} layers {} heads {}", cfg.hidden_size, cfg.num_layers, cfg.num_heads);
            println!("mla: {:?}", cfg.mla);
            println!("moe: {:?}", cfg.moe.as_ref().map(|m| (m.num_experts, m.experts_per_token, m.n_group, m.topk_group)));
            println!("rope scaling: {:?}", cfg.rope_scaling);
        }
        Err(e) => println!("ERROR: {e}"),
    }
}
