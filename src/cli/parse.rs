//! Value parsers of flags that refuse values with no meaning.

use trit::dtype::DType;
use trit::Result;

/// Parse a dtype flag whose value `check` accepts.
pub fn dtype_with(text: &str, check: impl FnOnce(DType) -> Result<()>) -> Result<DType> {
    let dtype: DType = text.parse()?;
    check(dtype)?;
    Ok(dtype)
}
