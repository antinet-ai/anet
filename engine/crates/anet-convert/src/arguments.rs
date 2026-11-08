use crate::errors::ConvertError;
use crate::quantize::QuantizationType;
use std::num::NonZeroU32;
use std::path::PathBuf;

pub const USAGE: &str = "usage:
  anet-convert quantize <in.gguf> <out.gguf> --type <Q4_0|Q4_K_M|Q5_K_M|Q6_K|Q8_0> [--threads <n>]
  anet-convert tokenize <model.gguf> <texts.json> <out.json>
  anet-convert logits <model.gguf> <tokens.json> <out.bin> [--threads <n>]
  anet-convert --version

quantize writes <out.gguf> with the runtime's lm_model_quantize and never
overwrites it. tokenize reads a JSON array of strings and writes the token ids
of each, without special tokens. logits reads a JSON array of token id arrays
and writes every position's logits as little-endian f32 to <out.bin>, with
the vocabulary size and the positions per sequence in <out.bin>.json.";

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    Quantize {
        input: PathBuf,
        output: PathBuf,
        quantization: QuantizationType,
        threads: Option<NonZeroU32>,
    },
    Tokenize {
        model: PathBuf,
        texts: PathBuf,
        output: PathBuf,
    },
    Logits {
        model: PathBuf,
        tokens: PathBuf,
        output: PathBuf,
        threads: Option<NonZeroU32>,
    },
    Version,
}

/// The `--name value` options after a command's positional arguments.
#[derive(Default)]
struct Options {
    quantization: Option<QuantizationType>,
    threads: Option<NonZeroU32>,
}

pub fn parse(arguments: &[String]) -> Result<Command, ConvertError> {
    match arguments {
        [flag] if flag == "--version" => Ok(Command::Version),
        [command, input, output, rest @ ..] if command == "quantize" => {
            let options = parse_options(rest, &["--type", "--threads"])?;
            Ok(Command::Quantize {
                input: PathBuf::from(input),
                output: PathBuf::from(output),
                quantization: options
                    .quantization
                    .ok_or_else(|| ConvertError::Usage("quantize needs --type".to_string()))?,
                threads: options.threads,
            })
        }
        [command, model, texts, output] if command == "tokenize" => Ok(Command::Tokenize {
            model: PathBuf::from(model),
            texts: PathBuf::from(texts),
            output: PathBuf::from(output),
        }),
        [command, model, tokens, output, rest @ ..] if command == "logits" => {
            let options = parse_options(rest, &["--threads"])?;
            Ok(Command::Logits {
                model: PathBuf::from(model),
                tokens: PathBuf::from(tokens),
                output: PathBuf::from(output),
                threads: options.threads,
            })
        }
        _ => Err(ConvertError::Usage(
            "unknown command or wrong arguments".to_string(),
        )),
    }
}

fn parse_options(arguments: &[String], accepted: &[&str]) -> Result<Options, ConvertError> {
    let mut options = Options::default();
    let mut remaining = arguments.iter();
    while let Some(name) = remaining.next() {
        if !accepted.contains(&name.as_str()) {
            return Err(ConvertError::Usage(format!(
                "{name} is not an option of this command"
            )));
        }
        let value = remaining
            .next()
            .ok_or_else(|| ConvertError::Usage(format!("{name} needs a value")))?;
        let duplicate = || ConvertError::Usage(format!("{name} is given twice"));
        match name.as_str() {
            "--type" => {
                if options.quantization.is_some() {
                    return Err(duplicate());
                }
                options.quantization = Some(QuantizationType::from_name(value)?);
            }
            "--threads" => {
                if options.threads.is_some() {
                    return Err(duplicate());
                }
                let threads = value.parse::<NonZeroU32>().map_err(|_| {
                    ConvertError::Usage(format!("--threads {value:?} is not a positive number"))
                })?;
                options.threads = Some(threads);
            }
            other => {
                return Err(ConvertError::Usage(format!(
                    "{other} is accepted but not handled"
                )));
            }
        }
    }
    Ok(options)
}

/// The thread count the runtime gets: the one asked for, at most the
/// machine's cores, or all of them.
pub fn resolve_threads(requested: Option<NonZeroU32>) -> Result<i32, ConvertError> {
    let available = std::thread::available_parallelism()
        .map_err(ConvertError::CoreCountUnavailable)?
        .get();
    let threads = match requested {
        Some(requested) => {
            let exceeds = ConvertError::ThreadsExceedCores {
                requested: requested.get(),
                available,
            };
            if usize::try_from(requested.get()).map_or(true, |requested| requested > available) {
                return Err(exceeds);
            }
            requested.get()
        }
        None => u32::try_from(available).unwrap_or(u32::MAX),
    };
    Ok(i32::try_from(threads).unwrap_or(i32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(arguments: &[&str]) -> Vec<String> {
        arguments
            .iter()
            .map(|argument| argument.to_string())
            .collect()
    }

    #[test]
    fn parses_every_command() {
        assert_eq!(
            parse(&strings(&[
                "quantize",
                "in.gguf",
                "out.gguf",
                "--type",
                "Q4_K_M",
                "--threads",
                "2"
            ]))
            .unwrap(),
            Command::Quantize {
                input: PathBuf::from("in.gguf"),
                output: PathBuf::from("out.gguf"),
                quantization: QuantizationType::Q4KM,
                threads: NonZeroU32::new(2),
            }
        );
        assert_eq!(
            parse(&strings(&["tokenize", "m.gguf", "texts.json", "out.json"])).unwrap(),
            Command::Tokenize {
                model: PathBuf::from("m.gguf"),
                texts: PathBuf::from("texts.json"),
                output: PathBuf::from("out.json"),
            }
        );
        assert_eq!(
            parse(&strings(&["logits", "m.gguf", "tokens.json", "out.bin"])).unwrap(),
            Command::Logits {
                model: PathBuf::from("m.gguf"),
                tokens: PathBuf::from("tokens.json"),
                output: PathBuf::from("out.bin"),
                threads: None,
            }
        );
        assert_eq!(parse(&strings(&["--version"])).unwrap(), Command::Version);
    }

    #[test]
    fn refuses_wrong_arguments() {
        let refused = [
            vec!["quantize", "in.gguf", "out.gguf"],
            vec!["quantize", "in.gguf", "out.gguf", "--type"],
            vec![
                "quantize", "in.gguf", "out.gguf", "--type", "Q8_0", "--type", "Q8_0",
            ],
            vec![
                "quantize",
                "in.gguf",
                "out.gguf",
                "--type",
                "Q8_0",
                "--threads",
                "0",
            ],
            vec![
                "tokenize",
                "m.gguf",
                "texts.json",
                "out.json",
                "--threads",
                "2",
            ],
            vec![
                "logits",
                "m.gguf",
                "tokens.json",
                "out.bin",
                "--type",
                "Q8_0",
            ],
            vec!["logits", "m.gguf", "tokens.json"],
            vec!["convert", "a", "b", "c"],
            vec![],
        ];
        for arguments in refused {
            let error = parse(&strings(&arguments)).unwrap_err();
            assert!(
                matches!(error, ConvertError::Usage(_)),
                "{arguments:?} gave {error}"
            );
        }
    }

    #[test]
    fn refuses_importance_matrix_types_by_name() {
        let error = parse(&strings(&[
            "quantize", "in.gguf", "out.gguf", "--type", "IQ2_XS",
        ]))
        .unwrap_err();
        assert!(matches!(
            error,
            ConvertError::ImportanceMatrixRequired { ref name } if name == "IQ2_XS"
        ));
        assert!(error.to_string().contains("importance matrix"));
    }

    #[test]
    fn refuses_more_threads_than_cores() {
        let error = resolve_threads(NonZeroU32::new(u32::MAX)).unwrap_err();
        assert!(matches!(error, ConvertError::ThreadsExceedCores { .. }));
        assert!(resolve_threads(None).unwrap() >= 1);
        assert_eq!(resolve_threads(NonZeroU32::new(1)).unwrap(), 1);
    }
}
