//! `trit chat`.

use std::io::{BufRead, Write};
use std::sync::Arc;

use clap::Args;

use super::common::{
    chat_context, describe, describe_speculation, print_stats, CacheArgs, ModelArgs, SamplingArgs, SpeculationArgs, TemplateArgs,
};
use super::images::{with_images, ImageArgs};
use super::parse::positive;
use super::run::stream;
use trit::image::ImagePatches;
use trit::inference::{ChatTemplate, Generation, GenerationConfig, Generator, MultimodalPrompt, StopReason};
use trit::tokenizer::{AnyTokenizer, Tokenizer};
use trit::{bail, Result};

#[derive(Args)]
pub struct ChatArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub sampling: SamplingArgs,
    #[command(flatten)]
    pub cache: CacheArgs,
    #[command(flatten)]
    pub speculation: SpeculationArgs,
    /// Maximum tokens per reply.
    #[arg(short = 'n', long = "n-predict", default_value_t = 256)]
    pub n_predict: usize,
    /// Context size (default: the model's maximum, at most 8192).
    #[arg(short = 'c', long, value_parser = positive)]
    pub ctx: Option<usize>,
    /// Text placed before the conversation.
    #[arg(long, default_value = "")]
    pub system: String,
    #[command(flatten)]
    pub template: TemplateArgs,
    /// `--image` files are shown with the first message; `/image <path>`
    /// attaches one to the next message.
    #[command(flatten)]
    pub images: ImageArgs,
}

pub fn chat(a: ChatArgs) -> Result<()> {
    let sampling = a.sampling.config()?;
    let (model, tok, draft) = a.speculation.load_with(&a.model)?;
    let template = a.template.resolve(&tok);
    let context = chat_context(a.ctx, &model);
    check_context(context, &tok, &template, &a.system)?;
    let mut gen = a.cache.generator(&model, context)?;
    a.speculation.attach(&mut gen, draft.as_ref(), a.cache.cache_type)?;
    let mut cfg = GenerationConfig::for_tokenizer(a.n_predict, sampling, &tok, false);
    cfg.stop_tokens = template.stop_tokens(&tok);
    let stops = template.stop_strings();
    let commands = if model.vision().is_some() { "/image <path>, /reset, /exit" } else { "/reset, /exit" };
    eprintln!("model: {}\ncontext: {} tokens. Commands: {commands}", describe(&model), gen.context_capacity());
    if let Some(line) = describe_speculation(&gen) {
        eprintln!("{line}");
    }
    let images = a.images.load_all(&model)?;
    let mut chat = Conversation { gen, tok: &tok, template, system: &a.system, cfg, stops, images, first: true, after_reply: false };
    let mut input = std::io::stdin().lock();
    loop {
        print!("\n> ");
        std::io::stdout().flush()?;
        let Some(line) = read_message(&mut input)? else { break };
        match line.as_str() {
            "/exit" | "/quit" => break,
            "/reset" => {
                chat.reset();
                eprintln!("(context cleared)");
            }
            "" => {}
            line => match line.strip_prefix("/image ") {
                Some(path) => match a.images.load(&model, path.trim().as_ref()) {
                    Ok(img) => chat.images.push(img),
                    Err(e) => eprintln!("({e})"),
                },
                None => {
                    if let Some(out) = chat.send(line) {
                        print_stats(&out.stats);
                    }
                }
            },
        }
    }
    Ok(())
}

/// Fails when a context of `capacity` tokens cannot hold the shortest
/// exchange: a first turn with a one-token message, and one token of reply.
fn check_context(capacity: usize, tok: &AnyTokenizer, template: &ChatTemplate, system: &str) -> Result<()> {
    let needed = tok.encode_prompt(&template.turn(system, true, false, ""))?.len() + 2;
    if capacity < needed {
        let layout = if system.is_empty() { "chat template" } else { "chat template and system prompt" };
        bail!(Config, "a context of {capacity} tokens cannot hold a chat turn, which takes {needed} with this {layout}; raise --ctx");
    }
    Ok(())
}

/// The next line of `input` without surrounding whitespace, `None` at its
/// end; a line that is not UTF-8 is reported on stderr and read as empty.
fn read_message(input: &mut impl BufRead) -> Result<Option<String>> {
    let mut bytes = Vec::new();
    if input.read_until(b'\n', &mut bytes)? == 0 {
        return Ok(None);
    }
    match String::from_utf8(bytes) {
        Ok(line) => Ok(Some(line.trim().to_string())),
        Err(_) => {
            eprintln!("(the message is not valid UTF-8; not sent)");
            Ok(Some(String::new()))
        }
    }
}

/// A conversation kept in the context of a generator.
struct Conversation<'a, 'm> {
    gen: Generator<'m>,
    tok: &'a AnyTokenizer,
    template: ChatTemplate,
    system: &'a str,
    cfg: GenerationConfig,
    stops: Vec<String>,
    /// Images shown with the next message.
    images: Vec<Arc<ImagePatches>>,
    /// No turn was sent since the start or the last reset.
    first: bool,
    /// The last reply still needs its end-of-turn marker.
    after_reply: bool,
}

impl Conversation<'_, '_> {
    fn reset(&mut self) {
        self.gen.reset();
        (self.first, self.after_reply) = (true, false);
    }

    /// Send `message` with the attached images (detaching them) and stream
    /// the reply. Reports on stderr why the message could not be sent (the
    /// conversation and the images are kept) or why generating failed (the
    /// conversation is cleared).
    fn send(&mut self, message: &str) -> Option<Generation> {
        let images = std::mem::take(&mut self.images);
        let prompt = match self.next_turn(message, &images) {
            Ok(prompt) => prompt,
            Err(e) => {
                self.images = images;
                eprintln!("({e})");
                return None;
            }
        };
        self.first = false;
        self.gen.attach_images(&prompt.images);
        match stream(&mut self.gen, self.tok, &prompt.ids, &self.cfg, &self.stops) {
            Ok(out) => {
                // Every reply that was not cut by a full context still needs its end-of-turn marker.
                self.after_reply = out.stop != StopReason::ContextFull;
                Some(out)
            }
            Err(e) => {
                self.reset();
                eprintln!("({e}; context cleared)");
                None
            }
        }
    }

    /// The turn of `message`: after the conversation when there is room for
    /// it and a token of reply, else as the first turn of a new conversation
    /// (the context is reset); fails, changing nothing, when it does not fit
    /// even an empty context.
    fn next_turn(&mut self, message: &str, images: &[Arc<ImagePatches>]) -> Result<MultimodalPrompt> {
        let vision = self.gen.vision_config();
        let render = |first: bool, after_reply: bool| {
            let text = self.template.turn(self.system, first, after_reply, &with_images(images.len(), message));
            MultimodalPrompt::from_text(self.tok, &text, images, vision)
        };
        let capacity = self.gen.context_capacity();
        let prompt = render(self.first, self.after_reply)?;
        if prompt.ids.len() < capacity - self.gen.history().len() {
            return Ok(prompt);
        }
        let fresh = render(true, false)?;
        if fresh.ids.len() >= capacity {
            bail!(Config, "message of {} tokens does not fit the context of {capacity} tokens; not sent", fresh.ids.len());
        }
        eprintln!("(context full — resetting)");
        self.reset();
        Ok(fresh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trit::dtype::DType;
    use trit::inference::SamplingConfig;
    use trit::models::{Transformer, TransformerConfig};
    use trit::tokenizer::CharTokenizer;

    fn tokenizer() -> AnyTokenizer {
        CharTokenizer::from_text("abcdefghijklmnopqrstuvwxyz ?:\n").into()
    }

    fn model(tok: &AnyTokenizer) -> Transformer {
        trit::manual_seed(3);
        Transformer::new(TransformerConfig::new(tok.vocab_size(), 16, 1, 2, 1, 64)).unwrap()
    }

    fn plain() -> ChatTemplate {
        ChatTemplate::Plain { user: "u: ".into(), assistant: "a:".into() }
    }

    fn conversation<'a, 'm>(model: &'m Transformer, tok: &'a AnyTokenizer, context: usize) -> Conversation<'a, 'm> {
        let cfg = GenerationConfig { max_new_tokens: 3, sampling: SamplingConfig::greedy(), ..Default::default() };
        let gen = Generator::with_cache(model, context, DType::F32).unwrap();
        Conversation {
            gen,
            tok,
            template: plain(),
            system: "",
            cfg,
            stops: Vec::new(),
            images: Vec::new(),
            first: true,
            after_reply: false,
        }
    }

    #[test]
    fn a_message_too_long_for_the_context_is_skipped_and_the_conversation_kept() {
        let tok = tokenizer();
        let model = model(&tok);
        let mut chat = conversation(&model, &tok, 40);
        assert!(chat.send("hi").is_some());
        let history = chat.gen.history().to_vec();
        assert!(chat.send(&"word ".repeat(20)).is_none());
        assert_eq!(chat.gen.history(), history);
        assert!(!chat.first);
        // The next message continues the conversation.
        assert!(chat.send("still there?").is_some());
        assert!(chat.gen.history().starts_with(&history));
        // One that fits only an empty context starts a new conversation.
        assert!(chat.send(&"z".repeat(30)).is_some());
        assert!(!chat.gen.history().starts_with(&history));
    }

    #[test]
    fn images_stay_attached_to_a_message_that_is_not_sent() {
        use trit::testing::{png, qwen_like_tokenizer_json, tiny_vision_config};
        use trit::tokenizer::HfBpeTokenizer;
        let tok: AnyTokenizer = HfBpeTokenizer::from_tokenizer_json(&qwen_like_tokenizer_json()).unwrap().into();
        trit::manual_seed(5);
        let model = Transformer::new(tiny_vision_config(false)).unwrap();
        let file = png(8, 8, |x, y| [(x * 30) as u8, (y * 30) as u8, 90]);
        let image = Arc::new(model.vision().unwrap().config().processor(None).load(&file).unwrap());
        let mut chat = conversation(&model, &tok, 48);
        chat.images.push(image);
        assert!(chat.send(&"word ".repeat(20)).is_none());
        assert_eq!(chat.images.len(), 1);
        assert!(chat.send("hi").is_some());
        assert!(chat.images.is_empty());
        assert!(chat.gen.history().contains(&model.vision().unwrap().config().image_token_id));
    }

    #[test]
    fn the_context_must_hold_a_chat_turn() {
        let tok = tokenizer();
        let turn = tok.encode("u: \na:").len();
        assert!(check_context(turn + 2, &tok, &plain(), "").is_ok());
        let err = check_context(turn + 1, &tok, &plain(), "").unwrap_err().to_string();
        assert!(err.contains("cannot hold a chat turn"), "{err}");
        assert!(check_context(turn + 2, &tok, &plain(), "be brief").is_err());
        assert!(check_context(0, &tok, &plain(), "").is_err());
    }

    #[test]
    fn lines_that_are_not_utf8_are_skipped() {
        let mut input: &[u8] = b"Hi \xff\xfe there\n  second \nthird";
        let lines: Vec<_> = std::iter::from_fn(|| read_message(&mut input).unwrap()).collect();
        assert_eq!(lines, ["", "second", "third"]);
    }
}
