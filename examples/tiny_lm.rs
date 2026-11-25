//! Train a tiny ternary language model on a text file, export it to `.trit`
//! and sample from the packed model.
//!
//! `cargo run --release --example tiny_lm -- path/to/text.txt`

use trit::nn::Module;
use trit::prelude::*;

fn main() -> trit::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "README.md".into());
    let text = std::fs::read_to_string(&path)?;
    manual_seed(42);

    let tokenizer: AnyTokenizer = BpeTokenizer::train([text.as_str()], 512, 2).into();
    let tokens = tokenizer.encode(&text);
    println!("{path}: {} bytes → {} tokens (vocab {})", text.len(), tokens.len(), tokenizer.vocab_size());

    let config = TransformerConfig::preset("nano", tokenizer.vocab_size())?;
    let model = Transformer::new(config)?;
    println!("{:.2} M parameters", model.num_parameters() as f64 / 1e6);

    let (train, val) = TokenDataset::from_tokens(tokens, 64).with_stride(32).split(0.1);
    let mut train = DataLoader::new(train, 8).shuffle(0);
    let mut val = DataLoader::new(val, 8);

    let steps = 300;
    let optimizer = AdamW::new(ParamGroup::split_decay(model.named_parameters(), 0.1), AdamWConfig { lr: 3e-3, ..Default::default() });
    let schedule = CosineWithWarmup { max_lr: 3e-3, min_lr: 3e-4, warmup_steps: 30, total_steps: steps };
    let cfg = TrainerConfig { max_steps: steps, log_every: 50, eval_every: 100, ..Default::default() };
    let mut trainer = Trainer::new(&model, Box::new(optimizer), Box::new(schedule), cfg);
    trainer.fit(&mut train, Some(&mut val), |event| match event {
        TrainEvent::Log(s) => println!("step {:>4}  loss {:.3}  {:.0} tok/s", s.step, s.loss, s.tokens_per_sec()),
        TrainEvent::Eval(e) => println!("eval       loss {:.3}  ppl {:.1}", e.loss, e.perplexity()),
        TrainEvent::Save { .. } => {}
    });

    let out = std::env::temp_dir().join("tiny_lm.trit");
    export_trit(&out, &model, Some(&tokenizer), &ExportOptions::default())?;
    let packed = load_model(&out, &LoadOptions::default())?.model;
    println!("exported {} ({} bytes)", out.display(), std::fs::metadata(&out)?.len());

    let mut generator = Generator::new(&packed, 256)?;
    let gen = GenerationConfig { max_new_tokens: 80, eos_id: tokenizer.eos_id(), ..Default::default() };
    let result = generator.generate(&tokenizer.encode("The "), &gen, |_| true)?;
    println!("---\nThe {}\n---\n{:.1} tok/s", tokenizer.decode(&result.tokens), result.stats.decode_tokens_per_sec());
    Ok(())
}
