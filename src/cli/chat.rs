//! `trit chat`.

use std::io::IsTerminal;
use std::sync::Arc;

use clap::Args;

use super::common::{chat_context, describe, describe_speculation, print_stats, CacheArgs, ModelArgs, SamplingArgs, SpeculationArgs};
use super::images::{with_images, ImageArgs};
use super::input::{ChatInput, Input};
use super::parse::positive;
use super::run::print_piece;
use super::signals::Interrupt;
use super::template::TemplateArgs;
use trit::image::ImagePatches;
use trit::inference::{ChatSession, Generation, GenerationConfig, Generator, MultimodalPrompt};
use trit::tokenizer::AnyTokenizer;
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
    let context = chat_context(a.ctx, &model, &template, &tok, &a.system)?;
    let mut gen = a.cache.generator(&model, context)?;
    a.speculation.attach(&mut gen, draft.as_ref(), a.cache.cache_type)?;
    let mut cfg = GenerationConfig::for_tokenizer(a.n_predict, sampling, &tok, false);
    cfg.stop_tokens = template.stop_tokens(&tok);
    eprintln!("model: {}\ncontext: {} tokens. /help lists the commands", describe(&model), gen.context_capacity());
    if let Some(line) = describe_speculation(&gen) {
        eprintln!("{line}");
    }
    let images = a.images.load_all(&model)?;
    let mut chat = Conversation { gen, tok: &tok, session: ChatSession::new(template, a.system.clone()), cfg, images };
    let stdin = std::io::stdin();
    let mut input = ChatInput::new(stdin.lock(), stdin.is_terminal() && std::io::stdout().is_terminal());
    while let Some(next) = input.next()? {
        match next {
            Input::Exit => break,
            Input::Reset => {
                chat.reset();
                eprintln!("(context cleared)");
            }
            Input::Help => eprintln!("{HELP}"),
            Input::Image(path) => match a.images.load(&model, path.as_ref()) {
                Ok(img) => chat.images.push(img),
                Err(e) => eprintln!("({e})"),
            },
            Input::Message(message) => {
                if let Some((out, stopped)) = chat.send(&message) {
                    if !input.terminal {
                        // On a terminal the line ends with the next marker.
                        println!();
                    }
                    if stopped {
                        eprintln!("\n(reply stopped; the conversation goes on from it)");
                    }
                    print_stats(&out.stats);
                }
            }
            Input::Refused(why) => eprintln!("({why})"),
            Input::Nothing => {}
        }
    }
    Ok(())
}

const HELP: &str = "\
/reset         forget the conversation
/image <path>  attach an image to the next message (vision-language models)
/help          show this list
/exit, /quit   end the chat
Every other line is a message; one that starts with / may need a second one: //reset
sends \"/reset\". A message of several lines stands between a line \"\"\" and another.
Ctrl-C stops a reply (pressed again, or while no reply is written, it ends the chat).";

/// A conversation kept in the context of a generator.
struct Conversation<'a, 'm> {
    gen: Generator<'m>,
    tok: &'a AnyTokenizer,
    /// The turns the context holds.
    session: ChatSession,
    cfg: GenerationConfig,
    /// Images shown with the next message.
    images: Vec<Arc<ImagePatches>>,
}

impl Conversation<'_, '_> {
    fn reset(&mut self) {
        self.gen.reset();
        self.session.reset();
    }

    /// Send `message` with the attached images (detaching them) and stream
    /// the reply, which Ctrl-C ends (the second value tells whether it was
    /// pressed; during the prefill it counts at the first piece). Reports on stderr why the message could not be sent (the
    /// conversation and the images are kept) or why generating failed (the
    /// conversation is cleared).
    fn send(&mut self, message: &str) -> Option<(Generation, bool)> {
        let images = std::mem::take(&mut self.images);
        let prompt = match self.next_turn(message, &images) {
            Ok(prompt) => prompt,
            Err(e) => {
                self.images = images;
                eprintln!("({e})");
                return None;
            }
        };
        self.gen.attach_images(&prompt.images);
        let interrupt = Interrupt::watch();
        let print = |piece: &str| {
            print_piece(piece);
            !interrupt.pressed()
        };
        match self.session.reply_while(&mut self.gen, self.tok, &prompt.ids, &self.cfg, print) {
            Ok(out) => Some((out.generation, interrupt.pressed())),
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
        let message = with_images(images.len(), message);
        let render = |session: &ChatSession| MultimodalPrompt::from_text(self.tok, &session.turn(&message), images, vision);
        let capacity = self.gen.context_capacity();
        let prompt = render(&self.session)?;
        if prompt.ids.len() < capacity - self.gen.history().len() {
            return Ok(prompt);
        }
        let mut restart = self.session.clone();
        restart.reset();
        let fresh = render(&restart)?;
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
    use crate::cli::common::check_context;
    use trit::dtype::DType;
    use trit::inference::{ChatTemplate, SamplingConfig};
    use trit::models::{Transformer, TransformerConfig};
    use trit::tokenizer::CharTokenizer;
    use trit::tokenizer::Tokenizer;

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
        Conversation { gen, tok, session: ChatSession::new(plain(), ""), cfg, images: Vec::new() }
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
}
