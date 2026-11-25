//! `trit plan`: the largest model that can be trained in a memory budget.

use clap::Args;

use trit::memory::{format_bytes, parse_bytes, MemoryBudget, TrainingFootprint, TrainingShape};
use trit::models::TransformerConfig;
use trit::optim::{AdamWConfig, UpdateRule};
use trit::{bail, Result};

#[derive(Args)]
pub struct PlanArgs {
    /// Memory budget, e.g. `12G` or `11.5GiB` (default: available RAM).
    #[arg(long)]
    pub memory: Option<String>,
    /// Micro-batch size.
    #[arg(short, long, default_value_t = 1)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 1024)]
    pub seq_len: usize,
    #[arg(long, default_value_t = 32000)]
    pub vocab: usize,
    #[arg(long, default_value_t = 64, value_parser = positive)]
    pub head_dim: usize,
    /// Query heads per key/value head.
    #[arg(long, default_value_t = 2, value_parser = positive)]
    pub kv_ratio: usize,
    /// Smallest allowed hidden size per layer (limits depth).
    #[arg(long, default_value_t = 32, value_parser = positive)]
    pub min_aspect: usize,
    /// Largest allowed hidden size per layer (limits width; Llama 7B uses 128).
    #[arg(long, default_value_t = 128, value_parser = positive)]
    pub max_aspect: usize,
    /// Number of configurations to list.
    #[arg(long, default_value_t = 8)]
    pub top: usize,
}

/// Parse a strictly positive integer flag.
fn positive(text: &str) -> std::result::Result<usize, String> {
    match text.parse::<usize>() {
        Ok(0) => Err("must be at least 1".into()),
        Ok(v) => Ok(v),
        Err(e) => Err(e.to_string()),
    }
}

const WIDTH_STEP: usize = 128;
const MAX_WIDTH: usize = 16384;
const MAX_LAYERS: usize = 512;

/// A candidate architecture and its training footprint.
struct Candidate {
    cfg: TransformerConfig,
    footprint: TrainingFootprint,
}

impl PlanArgs {
    fn config(&self, hidden: usize, layers: usize) -> Option<TransformerConfig> {
        let heads = hidden / self.head_dim;
        let cfg = TransformerConfig::new(self.vocab, hidden, layers, heads, heads / self.kv_ratio, self.seq_len);
        (hidden.is_multiple_of(self.head_dim) && cfg.validate().is_ok()).then_some(cfg)
    }

    fn footprint(&self, cfg: &TransformerConfig) -> TrainingFootprint {
        let shape = TrainingShape { batch: self.batch_size, seq: self.seq_len };
        TrainingFootprint::estimate(cfg, shape, cfg.num_params(), true, AdamWConfig::SLOTS.len())
    }

    /// Deepest model of width `hidden` that fits `budget` (memory grows with depth).
    fn deepest(&self, hidden: usize, budget: u64) -> Option<Candidate> {
        let fits = |l: usize| self.config(hidden, l).map(|c| self.footprint(&c)).filter(|f| f.total() <= budget);
        fits(1)?;
        let (mut lo, mut hi) = (1, MAX_LAYERS);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if fits(mid).is_some() {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        // Keep a sensible width/depth ratio: not shallower than hidden/max_aspect,
        // not deeper than hidden/min_aspect.
        if lo < hidden.div_ceil(self.max_aspect) {
            return None;
        }
        let cfg = self.config(hidden, lo.min(hidden / self.min_aspect).max(1))?;
        let footprint = self.footprint(&cfg);
        Some(Candidate { cfg, footprint })
    }
}

pub fn plan(a: PlanArgs) -> Result<()> {
    let budget = match &a.memory {
        Some(m) => parse_bytes(m)?,
        None => MemoryBudget::detect().available,
    };
    let mut found: Vec<Candidate> =
        (WIDTH_STEP..=MAX_WIDTH).step_by(WIDTH_STEP).filter_map(|h| a.deepest(h, budget)).filter(|c| c.cfg.num_layers >= 2).collect();
    if found.is_empty() {
        bail!(Config, "no model fits in {} with batch {}×{}", format_bytes(budget), a.batch_size, a.seq_len);
    }
    found.sort_by_key(|c| std::cmp::Reverse(c.cfg.num_params()));
    println!(
        "trit CPU training (f32 latent weights, AdamW), budget {}, micro-batch {}×{}, vocab {}",
        format_bytes(budget),
        a.batch_size,
        a.seq_len,
        a.vocab
    );
    println!("{:>9} {:>7} {:>7} {:>9} {:>7}  footprint", "params", "layers", "hidden", "heads/kv", "ffn");
    for c in found.iter().take(a.top) {
        let cfg = &c.cfg;
        println!(
            "{:>8.1}M {:>7} {:>7} {:>9} {:>7}  {}",
            cfg.num_params() as f64 / 1e6,
            cfg.num_layers,
            cfg.hidden_size,
            format!("{}/{}", cfg.num_heads, cfg.num_kv_heads),
            cfg.intermediate_size,
            c.footprint.summary()
        );
    }
    Ok(())
}
