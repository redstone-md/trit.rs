//! A brute-force solver of countdown tasks, an oracle for the tests: it
//! finds solutions other than the generator's witness, often in another
//! order or through fractions and negative values on the way, which the
//! verifier must accept as well.

use super::expr::{Op, Ratio};

/// An expression using each of `numbers` once that equals `target`, found
/// by trying every pair, every operation and both orders over exact
/// fractions; `None` if there is none.
pub(super) fn solve(numbers: &[u32], target: u32) -> Option<String> {
    let pool = numbers.iter().map(|&n| (Ratio::integer(n.into()), n.to_string())).collect();
    search(pool, Ratio::integer(target.into()))
}

fn search(pool: Vec<(Ratio, String)>, target: Ratio) -> Option<String> {
    if let [(value, text)] = &pool[..] {
        return (*value == target).then(|| text.clone());
    }
    // A number stands alone; anything else is parenthesised.
    let operand = |text: &str| if text.contains(' ') { format!("({text})") } else { text.to_string() };
    for i in 0..pool.len() {
        for j in 0..pool.len() {
            for op in [Op::Add, Op::Sub, Op::Mul, Op::Div] {
                // Sums and products in one order only.
                if i == j || (i > j && matches!(op, Op::Add | Op::Mul)) {
                    continue;
                }
                let Ok(value) = pool[i].0.apply(op, pool[j].0) else { continue };
                let text = format!("{} {} {}", operand(&pool[i].1), op.symbol(), operand(&pool[j].1));
                let rest = pool.iter().enumerate().filter(|&(k, _)| k != i && k != j).map(|(_, e)| e.clone());
                if let Some(found) = search(rest.chain([(value, text)]).collect(), target) {
                    return Some(found);
                }
            }
        }
    }
    None
}
