//! Stop strings in and around calls.

use super::*;

/// What came of a model that wants to write `script` and then to end: the
/// text up to the stop string that ended it, if one did. Where the script may
/// not go on, a line break comes before it, if that may.
fn written(spec: &ReplySpec, script: &str) -> (String, bool) {
    let (mut c, mut text) = (ReplyConstraint::new(spec.clone()), spec.prefill());
    let (from, mut spare) = (text.len(), 20);
    c.advance_prefill(&text);
    let mut rest = script.strip_prefix(text.as_str()).unwrap().chars().peekable();
    while let Some(&next) = rest.peek() {
        let b = [next, '\n'].into_iter().find(|b| c.allows(b.to_string().as_bytes()));
        let Some(b) = b.filter(|_| spare > 0) else { return (text, false) };
        c.advance(b.to_string().as_bytes());
        text.push(b);
        if b == next {
            rest.next();
        } else {
            spare -= 1;
        }
        if let Some(stop) = spec.stops.iter().find(|s| text[from..].ends_with(s.as_str())) {
            assert!(c.can_end(), "{stop:?} after {text:?}");
            text.truncate(text.len() - stop.len());
            return (text, true);
        }
    }
    (text, c.can_end())
}

fn with_stop(choice: &ToolChoice, reasoning: bool, stop: &str) -> Result<ReplySpec> {
    let format = ResponseFormat::Text;
    ReplySpec::new(&tools()[1..2], choice, true, &format, CallFormat::QwenXml, reasoning, vec![stop.into()]).map(Option::unwrap)
}

/// Whichever part of a reply is a stop string: it is refused, or every call
/// that the reply holds is whole.
#[test]
fn no_stop_string_cuts_a_call() {
    let now = call("now", &[]);
    let mut script = format!("{now}\n{now}\n");
    let ends = (now.find("</function>").unwrap(), now.find("\n</tool_call>").unwrap());
    let (mut refused, mut whole) = (0, 0);
    for choice in [ToolChoice::Auto, ToolChoice::Required, ToolChoice::Function("now".into())] {
        for (from, to) in (0..script.len()).flat_map(|from| (from + 1..=script.len()).map(move |to| (from, to))) {
            let stop = &script[from..to];
            let Ok(spec) = with_stop(&choice, false, stop) else {
                refused += 1;
                continue;
            };
            let (text, ended) = written(&spec, &script);
            let reply = ParsedReply::parse(ReplyParser::new(ReasoningSplitter::new(false), true).reading(spec.calls.as_ref()), &text);
            // Only the text of a call that was cut off by nothing but the end of the script is not whole.
            assert!(!ended || reply.calls.iter().all(|(_, _, args)| args == "{}"), "{choice:?} {stop:?}: {text:?}");
            // Those that start in the call are not left to chance as long as they are written as usual.
            assert!(!(ends.0..ends.1).contains(&from) || to > now.len(), "{stop:?}");
            assert!(choice == ToolChoice::Auto || !reply.calls.is_empty() && reply.calls[0].2 == "{}", "{choice:?} {stop:?}: {text:?}");
            whole += usize::from(ended && !reply.calls.is_empty());
        }
    }
    assert!(refused > 1000 && whole > 1000, "{refused} refused, {whole} whole");
    // One in the text before a call ends the reply there.
    script.insert_str(0, "Well");
    let spec = with_stop(&ToolChoice::Auto, false, "ll<tool").unwrap();
    assert_eq!(written(&spec, &script), ("We".into(), true));
}

#[test]
fn stop_strings_in_the_opening_tag_leave_required_calls_alone() {
    let now = call("now", &[]);
    for stop in ["<tool_call>", "call>", "<"] {
        for choice in [ToolChoice::Required, ToolChoice::Function("now".into())] {
            let refused = with_stop(&choice, true, stop).unwrap_err().to_string();
            assert!(refused.contains(&format!("the stop string {stop:?} is part of")), "{refused}");
            // In the prompt it is no text of the reply. The next call is.
            if stop != "<" {
                let spec = with_stop(&choice, false, stop).unwrap();
                let (text, ended) = written(&spec, &format!("{now}\n{now}"));
                assert!(
                    ended && text.starts_with(&now[..now.find("\n</tool_call>").unwrap()]) && text.matches("<function").count() == 1,
                    "{text:?}"
                );
            }
        }
    }
    // Nor could the reasoning end.
    for (stop, tag) in [("</think>", "</think>"), ("think", "</think>"), ("hi", "</think>")] {
        let refused = with_stop(&ToolChoice::Required, true, stop).unwrap_err().to_string();
        assert!(refused.contains(&format!("the stop string {stop:?} is part of '{tag}'")), "{refused}");
    }
    assert!(with_stop(&ToolChoice::Required, false, "</think>").is_ok());
    for stop in ["<tool_call>", "</think>"] {
        assert!(with_stop(&ToolChoice::Auto, true, stop).is_ok());
    }
}
