//! Data preparation utilities.
//!
//! Handles tokenization and conversion of text datasets to binary format.

use std::path::{Path, PathBuf};
use std::fs::File;
use std::io::{Read, Write, BufWriter};

use crate::{Result, TritError};

/// Simple tokenizer for testing (no external dependencies)
pub struct SimpleTokenizer {
    vocab: Vec<String>,
    vocab_rev: std::collections::HashMap<String, u32>,
}

impl SimpleTokenizer {
    /// Create a simple tokenizer from text
    pub fn from_text(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort();
        chars.dedup();

        let mut vocab = vec!["[PAD]".to_string(), "[UNK]".to_string()];
        for c in chars {
            vocab.push(c.to_string());
        }

        let mut vocab_rev = std::collections::HashMap::new();
        for (i, token) in vocab.iter().enumerate() {
            vocab_rev.insert(token.clone(), i as u32);
        }

        Self { vocab, vocab_rev }
    }

    /// Tokenize text
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        text.chars()
            .map(|c| {
                self.vocab_rev
                    .get(&c.to_string())
                    .copied()
                    .unwrap_or(1) // UNK
            })
            .collect()
    }

    /// Decode tokens
    pub fn decode(&self, tokens: &[u32]) -> String {
        tokens
            .iter()
            .filter_map(|&t| self.vocab.get(t as usize))
            .cloned()
            .collect()
    }

    /// Save tokenizer to file
    pub fn save(&self, path: &Path) -> Result<()> {
        let json = serde_json::json!({
            "vocab": self.vocab,
        });

        let mut file = File::create(path)?;
        file.write_all(json.to_string().as_bytes())?;

        Ok(())
    }

    /// Load tokenizer from file
    pub fn load(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut contents = String::new();
        file.read_to_string(&mut contents)?;

        let json: serde_json::Value = serde_json::from_str(&contents)
            .map_err(|e| TritError::InvalidModelFormat(format!("JSON parse error: {}", e)))?;

        let vocab: Vec<String> = json["vocab"]
            .as_array()
            .unwrap_or(&vec![])
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect();

        let mut vocab_rev = std::collections::HashMap::new();
        for (i, token) in vocab.iter().enumerate() {
            vocab_rev.insert(token.clone(), i as u32);
        }

        Ok(Self { vocab, vocab_rev })
    }

    /// Get vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Get character for a token ID
    pub fn get_char(&self, id: u32) -> Option<char> {
        self.vocab.get(id as usize).and_then(|s| s.chars().next())
    }
}

/// Dataset converter - reads text files and converts to binary token format
pub struct DatasetConverter {
    /// Source directory with text files
    source_dir: PathBuf,
    /// Output directory
    output_dir: PathBuf,
    /// Tokenizer
    tokenizer: SimpleTokenizer,
}

impl DatasetConverter {
    /// Create a new converter
    pub fn new(
        source_dir: impl AsRef<Path>,
        output_dir: impl AsRef<Path>,
        tokenizer: SimpleTokenizer,
    ) -> Self {
        Self {
            source_dir: source_dir.as_ref().to_path_buf(),
            output_dir: output_dir.as_ref().to_path_buf(),
            tokenizer,
        }
    }

    /// Convert dataset to binary format
    pub fn convert(&self) -> Result<()> {
        println!("Converting dataset...");
        println!("  Source: {}", self.source_dir.display());
        println!("  Output: {}", self.output_dir.display());

        // Create output directory
        std::fs::create_dir_all(&self.output_dir)?;

        // Find text files
        let text_files = self.find_text_files()?;
        println!("  Found {} text files", text_files.len());

        // Process each file
        let mut all_tokens = Vec::new();

        for (i, path) in text_files.iter().enumerate() {
            println!("  Processing file {}/{}: {}", i + 1, text_files.len(), path.display());

            match self.process_text_file(path) {
                Ok(tokens) => {
                    all_tokens.extend(tokens);
                    println!("    Total tokens so far: {}", all_tokens.len());
                }
                Err(e) => {
                    println!("    Warning: Failed to process file: {}", e);
                }
            }
        }

        // Save tokens
        self.save_tokens(&all_tokens)?;

        // Save tokenizer
        let tokenizer_path = self.output_dir.join("tokenizer.json");
        self.tokenizer.save(&tokenizer_path)?;

        println!("Conversion complete!");
        println!("  Total tokens: {}", all_tokens.len());
        println!("  Tokenizer saved to: {}", tokenizer_path.display());

        Ok(())
    }

    /// Find all text files in source directory
    fn find_text_files(&self) -> Result<Vec<PathBuf>> {
        let mut files = Vec::new();

        for entry in std::fs::read_dir(&self.source_dir)
            .map_err(|e| TritError::Io(format!("Failed to read directory: {}", e)))?
        {
            let entry = entry.map_err(|e| TritError::Io(format!("Failed to read entry: {}", e)))?;
            let path = entry.path();

            if path.is_file() {
                if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                    match ext.to_lowercase().as_str() {
                        "txt" | "md" | "json" | "jsonl" | "csv" => {
                            files.push(path);
                        }
                        _ => {}
                    }
                }
            }
        }

        files.sort();
        Ok(files)
    }

    /// Process a single text file
    fn process_text_file(&self, path: &Path) -> Result<Vec<u32>> {
        let mut file = File::open(path)?;
        let mut contents = String::new();
        file.read_to_string(&mut contents)?;

        let tokens = self.tokenizer.tokenize(&contents);
        Ok(tokens)
    }

    /// Save tokens to binary file
    fn save_tokens(&self, tokens: &[u32]) -> Result<()> {
        let output_path = self.output_dir.join("tokens.bin");

        let mut file = BufWriter::new(File::create(&output_path)?);

        for &token in tokens {
            file.write_all(&token.to_le_bytes())?;
        }

        println!("  Saved {} tokens to {}", tokens.len(), output_path.display());

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_tokenizer() {
        let text = "hello world";
        let tokenizer = SimpleTokenizer::from_text(text);

        let tokens = tokenizer.tokenize("hello");
        assert!(!tokens.is_empty());

        let decoded = tokenizer.decode(&tokens);
        assert!(decoded.contains("hello"));
    }

    #[test]
    fn test_tokenizer_save_load() {
        let text = "test data";
        let tokenizer = SimpleTokenizer::from_text(text);

        let path = Path::new("/tmp/test_tokenizer.json");
        tokenizer.save(path).unwrap();

        let loaded = SimpleTokenizer::load(path).unwrap();
        assert_eq!(loaded.vocab.len(), tokenizer.vocab.len());

        std::fs::remove_file(path).ok();
    }
}
