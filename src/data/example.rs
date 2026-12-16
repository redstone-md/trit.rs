//! Supervised fine-tuning examples: a prompt the model reads and a
//! completion it learns to write.

/// Target of a position that does not count towards the loss: the next
/// token is part of a prompt, or the position is padding.
pub const IGNORE_TARGET: u32 = u32::MAX;

/// Input of padding positions, right of the shorter sequences of a batch
/// (their targets are [`IGNORE_TARGET`]).
pub const PAD_INPUT: u32 = 0;

/// A token sequence whose first `prompt_len` tokens (at most all of them)
/// are a prompt: the model is only trained to predict the tokens after it
/// (the completion), each from all tokens before it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Example {
    pub ids: Vec<u32>,
    pub prompt_len: usize,
}

impl Example {
    /// `prompt` followed by `completion`.
    pub fn new(prompt: &[u32], completion: &[u32]) -> Self {
        Self { ids: [prompt, completion].concat(), prompt_len: prompt.len() }
    }

    /// The tokens the model reads but does not learn.
    pub fn prompt(&self) -> &[u32] {
        &self.ids[..self.prompt_len]
    }

    /// The tokens the model learns to write.
    pub fn completion(&self) -> &[u32] {
        &self.ids[self.prompt_len..]
    }

    /// Positions the model reads: every token but the last.
    pub fn inputs(&self) -> &[u32] {
        &self.ids[..self.ids.len().saturating_sub(1)]
    }

    /// Next-token target of every input position: the following token, or
    /// [`IGNORE_TARGET`] where that token belongs to the prompt.
    pub fn targets(&self) -> impl Iterator<Item = u32> + '_ {
        self.ids.iter().enumerate().skip(1).map(|(i, &t)| if i < self.prompt_len { IGNORE_TARGET } else { t })
    }

    /// Targets that count towards the loss: the completion tokens (but the
    /// first token of the sequence, which nothing precedes).
    pub fn num_supervised(&self) -> usize {
        self.ids.len().saturating_sub(self.prompt_len.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Batch, Collate};

    #[test]
    fn prompt_targets_are_ignored() {
        let e = Example::new(&[5, 6, 7], &[8, 9]);
        assert_eq!((e.prompt(), e.completion(), e.inputs()), (&[5, 6, 7][..], &[8, 9][..], &[5, 6, 7, 8][..]));
        assert_eq!(e.targets().collect::<Vec<_>>(), [IGNORE_TARGET, IGNORE_TARGET, 8, 9]);
        assert_eq!(e.num_supervised(), 2);
        // Without a prompt every token but the first is a target.
        let e = Example::new(&[], &[1, 2, 3]);
        assert_eq!((e.targets().collect::<Vec<_>>(), e.num_supervised()), (vec![2, 3], 2));
        assert_eq!(Example::new(&[], &[]).num_supervised(), 0);
    }

    #[test]
    fn examples_are_padded_on_the_right() {
        let b = Batch::collate(vec![Example::new(&[1, 2], &[3]), Example::new(&[4], &[5, 6, 7])]);
        let x = IGNORE_TARGET;
        assert_eq!(b.inputs.dims(), [2, 3]);
        assert_eq!(b.inputs.ids, [1, 2, PAD_INPUT, 4, 5, 6]);
        assert_eq!(b.targets.ids, [x, 3, x, 5, 6, 7]);
        assert_eq!(b.num_tokens(), 4);
        assert_eq!(b.supervised_span(), Some(0..3));
        assert_eq!(b.targets.columns(1..3).ids, [3, x, 6, 7]);
        let one = Batch::collate(vec![Example::new(&[1, 2, 3], &[4, 5])]);
        assert_eq!(one.supervised_span(), Some(2..4));
        assert_eq!(Batch::collate(vec![Example::new(&[1, 2, 3], &[])]).supervised_span(), None);
        // Windows count every target, as before.
        let w = Batch::from_windows(&[vec![1, 2, 3], vec![4, 5, 6]]);
        assert_eq!((w.num_tokens(), w.supervised_span()), (4, Some(0..2)));
    }
}
