//! Cancelled prompts: how often the hook is asked, and that a prompt sent
//! again goes on from the tokens processed, with the results of a fresh run.

use std::sync::{Arc, Mutex};

use crate::dtype::DType;
use crate::inference::{
    Drafter, GenerationConfig, Generator, MtpDrafter, MultimodalPrompt, SamplingConfig, SpeculationConfig, Speculator, PREFILL_CHUNK,
};
use crate::models::{Transformer, TransformerConfig};
use crate::testing::{png, tiny_hybrid_config, tiny_vision_config};
use crate::TritError;

const CONTEXT: usize = 1200;
const MARKER: u32 = 19;

fn model(hybrid: bool, seed: u64) -> Transformer {
    let dense = TransformerConfig::new(20, 32, 2, 4, 2, CONTEXT);
    let config = if hybrid { tiny_hybrid_config(20, CONTEXT) } else { dense };
    crate::rng::manual_seed(seed);
    Transformer::new(TransformerConfig { mtp_layers: 1, ..config }).unwrap()
}

fn generator(m: &Transformer) -> Generator<'_> {
    Generator::with_cache(m, CONTEXT, DType::F32).unwrap()
}

fn prompt(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| (i * i + i / 7) % 18 + 1).collect()
}

fn greedy() -> GenerationConfig {
    GenerationConfig { max_new_tokens: 4, sampling: SamplingConfig::greedy(), ..Default::default() }
}

type Reports = Arc<Mutex<Vec<(usize, usize)>>>;

/// Have `g` report its progress to the list returned, going on `times` times.
fn watch(g: &mut Generator<'_>, times: usize) -> Reports {
    let reports = Reports::default();
    let seen = Arc::clone(&reports);
    g.set_prefill_hook(Box::new(move |done, total| {
        let mut seen = seen.lock().unwrap();
        seen.push((done, total));
        seen.len() <= times
    }));
    reports
}

fn cancelled<T>(result: crate::Result<T>) {
    assert!(matches!(result, Err(TritError::Cancelled)));
}

#[test]
fn the_hook_is_asked_only_while_more_follows() {
    let m = model(false, 1);
    let mut g = generator(&m);
    let reports = watch(&mut g, usize::MAX);
    g.feed(&prompt(PREFILL_CHUNK)).unwrap();
    assert!(reports.lock().unwrap().is_empty());
    g.feed(&prompt(2 * PREFILL_CHUNK + 1)).unwrap();
    assert_eq!(*reports.lock().unwrap(), [(256, 513), (512, 513)]);
    // The pieces of a prompt between checkpoints count as one prompt.
    g.reset();
    let mut ids = prompt(700);
    ids[300] = MARKER;
    reports.lock().unwrap().clear();
    g.feed_prompt(&ids, Some(MARKER)).unwrap();
    assert_eq!(*reports.lock().unwrap(), [(256, 700), (300, 700), (556, 700)]);
    // Decoding, whose passes are short, never asks.
    reports.lock().unwrap().clear();
    g.generate(&[3], &greedy(), |_| true).unwrap();
    assert!(reports.lock().unwrap().is_empty());
    assert!(g.take_prefill_hook().is_some() && g.take_prefill_hook().is_none());
}

#[test]
fn a_cancelled_prompt_goes_on_from_the_tokens_fed() {
    for hybrid in [false, true] {
        let m = model(hybrid, 2);
        let ids = prompt(900);
        let want = generator(&m).feed_prompt(&ids, None).unwrap();
        for (times, fed) in [(0, 256), (1, 512), (2, 768), (3, 899)] {
            let mut g = generator(&m);
            let reports = watch(&mut g, times);
            cancelled(g.feed_prompt(&ids, None));
            assert_eq!(reports.lock().unwrap().len(), times + 1);
            assert_eq!(g.history(), &ids[..fed]);
            assert!(g.feed(&[]).is_err(), "no logits after a cancelled prompt");
            g.take_prefill_hook();
            // The passes of the resumed prompt are cut elsewhere: equal up to rounding.
            assert_eq!(g.resume_from(&ids), fed, "hybrid {hybrid}");
            let got = g.feed_prompt(&ids[fed..], None).unwrap();
            assert!(crate::stats::all_close(&got, &want, 1e-4, 1e-4), "hybrid {hybrid}, {fed} tokens fed");
        }
    }
}

#[test]
fn cancelling_keeps_the_checkpoint_resumed_from() {
    let m = model(true, 3);
    let mut g = generator(&m);
    let mut ids = prompt(1100);
    for at in [100, 120, 140, 160, 600, 1050, 1080] {
        ids[at] = MARKER;
    }
    g.feed_prompt(&ids[..165], Some(MARKER)).unwrap();
    assert_eq!(g.cache.checkpoints().collect::<Vec<_>>(), [100, 120, 140, 160]);
    let edited = [&ids[..160], &ids[161..]].concat();
    assert_eq!(g.resume_from(&edited), 160);
    // Cancelled past a checkpoint of its own.
    watch(&mut g, 2);
    cancelled(g.feed_prompt(&edited[160..], Some(MARKER)));
    assert_eq!(g.cache.checkpoints().collect::<Vec<_>>(), [100, 160, 599, 855]);
    // Cancelled again and again.
    for last in [1049, 1079] {
        let n = g.resume_from(&edited);
        watch(&mut g, 0);
        cancelled(g.feed_prompt(&edited[n..], Some(MARKER)));
        let checkpoints: Vec<usize> = g.cache.checkpoints().collect();
        assert_eq!((checkpoints.len(), checkpoints[1], checkpoints[3]), (4, 160, last));
    }
    g.cut_back(160);
    assert_eq!(g.history(), &edited[..160]);
}

#[test]
fn speculative_generators_can_be_cancelled_too() {
    for hybrid in [false, true] {
        let (m, d) = (model(hybrid, 4), model(hybrid, 5));
        let ids = prompt(700);
        let want = generator(&m).generate(&ids, &greedy(), |_| true).unwrap().tokens;
        for head in [false, true] {
            let drafter = match head {
                false => Drafter::Model(generator(&d)),
                true => Drafter::Mtp(MtpDrafter::new(&m, CONTEXT, DType::F32).unwrap()),
            };
            let mut g = generator(&m);
            g.set_speculator(Some(Speculator::new(SpeculationConfig::default(), Some(drafter)).unwrap())).unwrap();
            // While this model, then while the draft model processes the prompt.
            for (times, fed, of_draft) in [(1, 512, 0), (2, 700, 512)] {
                if head && of_draft > 0 {
                    continue;
                }
                watch(&mut g, times);
                let n = g.resume_from(&ids);
                cancelled(g.generate(&ids[n..], &greedy(), |_| true));
                assert_eq!((g.history().len(), g.speculator().unwrap().draft().map_or(0, |d| d.history().len())), (fed, of_draft));
            }
            assert!(g.take_prefill_hook().is_some());
            let n = g.resume_from(&ids);
            assert_eq!(g.generate(&ids[n..], &greedy(), |_| true).unwrap().tokens, want, "hybrid {hybrid}, head {head}");
        }
    }
}

#[test]
fn cancelled_prompts_with_images_go_back_to_the_start_of_the_feed() {
    for hybrid in [false, true] {
        crate::rng::manual_seed(6);
        let m = Transformer::new(TransformerConfig { max_seq_len: CONTEXT, ..tiny_vision_config(hybrid) }).unwrap();
        let v = m.vision().unwrap().config();
        let images: Vec<_> = [3u8, 90]
            .iter()
            .map(|&seed| Arc::new(v.processor(None).load(&png(30, 20, |x, y| [x as u8 ^ seed, y as u8, seed])).unwrap()))
            .collect();
        let mut ids: Vec<u32> = (0..600).map(|i| i % 100).collect();
        (ids[100], ids[400]) = (v.image_token_id, v.image_token_id);
        let p = MultimodalPrompt::expand(&ids, &images, v.image_token_id).unwrap();
        let fresh = |ids: &[u32], images| {
            let mut g = generator(&m);
            g.resume_with_images(ids, images);
            g.generate(ids, &greedy(), |_| true).unwrap().tokens
        };
        let want = fresh(&p.ids, &p.images);
        // After the first image, the second one and the first pass.
        for times in 0..3 {
            let mut g = generator(&m);
            g.feed_prompt(&p.ids[..50], None).unwrap();
            // The recurrent layers return to the checkpoint before the last token.
            let kept = if hybrid && times == 2 { 49 } else { 50 };
            let n = g.resume_with_images(&p.ids, &p.images);
            assert_eq!(n, 50);
            let reports = watch(&mut g, times);
            cancelled(g.generate(&p.ids[n..], &greedy(), |_| true));
            let total = p.ids.len() - n;
            assert_eq!(*reports.lock().unwrap(), [(0, total), (0, total), (256, total)][..=times]);
            assert_eq!(g.history(), &p.ids[..kept], "hybrid {hybrid}");
            g.take_prefill_hook();
            let n = g.resume_with_images(&p.ids, &p.images);
            assert_eq!(n, kept);
            assert_eq!(g.generate(&p.ids[n..], &greedy(), |_| true).unwrap().tokens, want, "hybrid {hybrid}");
        }
    }
}
