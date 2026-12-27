use std::io::Cursor;
use std::path::PathBuf;

use anet_media::{AudioBounds, DecodedAudio, MediaError, decode_audio, resample_mono};

const SAMPLE_RATE: u32 = 16_000;
const BOUNDS: AudioBounds = AudioBounds {
    max_seconds: 30.0,
    max_samples: u64::MAX,
};
/// The rate and tone of the clips in `tests/fixtures`, made by ffmpeg 8.1.1's encoders
/// from a one-second 440 Hz sine.
const FIXTURE_RATE: u32 = 22_050;
const FIXTURE_TONE_HZ: f64 = 440.0;

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn wav_spec(channels: u16, sample_rate: u32, bits: u16, float: bool) -> hound::WavSpec {
    hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: bits,
        sample_format: if float {
            hound::SampleFormat::Float
        } else {
            hound::SampleFormat::Int
        },
    }
}

fn encode_wav<S: hound::Sample + Copy>(spec: hound::WavSpec, samples: &[S]) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut cursor, spec).expect("WAV header");
    for sample in samples {
        writer.write_sample(*sample).expect("WAV sample");
    }
    writer.finalize().expect("WAV finalize");
    cursor.into_inner()
}

fn pcm_16_samples(count: usize) -> Vec<i16> {
    (0..count)
        .map(|index| ((index % 64) as i16 - 32) * 500)
        .collect()
}

fn wav_16_mono() -> Vec<u8> {
    encode_wav(wav_spec(1, SAMPLE_RATE, 16, false), &pcm_16_samples(16))
}

fn wav_16_stereo() -> Vec<u8> {
    encode_wav(wav_spec(2, SAMPLE_RATE, 16, false), &pcm_16_samples(32))
}

fn float_ramp() -> Vec<f32> {
    (0..16).map(|index| (index as f32 - 8.0) / 8.0).collect()
}

fn wav_f32_mono() -> Vec<u8> {
    encode_wav(wav_spec(1, SAMPLE_RATE, 32, true), &float_ramp())
}

fn sine(frequency: f64, sample_rate: u32, seconds: f64) -> Vec<f32> {
    let count = (f64::from(sample_rate) * seconds) as usize;
    (0..count)
        .map(|index| {
            let time = index as f64 / f64::from(sample_rate);
            (0.5 * (2.0 * std::f64::consts::PI * frequency * time).sin()) as f32
        })
        .collect()
}

/// The tone's frequency from its rising zero crossings over the middle half of the clip, away
/// from the encoders' and the resampler's edges.
fn tone_frequency(samples: &[f32], sample_rate: u32) -> f64 {
    let start = samples.len() / 4;
    let end = samples.len() * 3 / 4;
    let rising = samples[start..end]
        .windows(2)
        .filter(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
        .count();
    rising as f64 * f64::from(sample_rate) / (end - start) as f64
}

fn assert_samples_equal(decoded: &DecodedAudio, expected: &[f32]) {
    assert_eq!(decoded.sample_rate, SAMPLE_RATE);
    assert_eq!(decoded.samples.len(), expected.len());
    for (index, (found, wanted)) in decoded.samples.iter().zip(expected).enumerate() {
        assert!(
            (found - wanted).abs() < 1e-6,
            "sample {index}: {found} against {wanted}"
        );
    }
}

#[test]
fn decodes_16_bit_mono_wav() {
    let decoded = decode_audio(&wav_16_mono(), &BOUNDS).expect("16-bit mono");
    let expected: Vec<f32> = pcm_16_samples(16)
        .iter()
        .map(|sample| f32::from(*sample) / 32768.0)
        .collect();
    assert_samples_equal(&decoded, &expected);
}

#[test]
fn decodes_16_bit_stereo_wav_by_averaging() {
    let decoded = decode_audio(&wav_16_stereo(), &BOUNDS).expect("16-bit stereo");
    let expected: Vec<f32> = pcm_16_samples(32)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[left, right]| (f32::from(*left) / 32768.0 + f32::from(*right) / 32768.0) / 2.0)
        .collect();
    assert_samples_equal(&decoded, &expected);
}

#[test]
fn decodes_32_bit_float_wav() {
    let decoded = decode_audio(&wav_f32_mono(), &BOUNDS).expect("32-bit float");
    assert_samples_equal(&decoded, &float_ramp());
}

#[test]
fn decodes_8_and_24_bit_wav() {
    let eight: Vec<i8> = (0..16).map(|index| (index as i8 - 8) * 10).collect();
    let decoded = decode_audio(
        &encode_wav(wav_spec(1, SAMPLE_RATE, 8, false), &eight),
        &BOUNDS,
    )
    .expect("8-bit");
    let expected: Vec<f32> = eight
        .iter()
        .map(|sample| f32::from(*sample) / 128.0)
        .collect();
    assert_samples_equal(&decoded, &expected);

    let twenty_four: Vec<i32> = (0..16).map(|index| (index - 8) * 400_000).collect();
    let decoded = decode_audio(
        &encode_wav(wav_spec(1, SAMPLE_RATE, 24, false), &twenty_four),
        &BOUNDS,
    )
    .expect("24-bit");
    let expected: Vec<f32> = twenty_four
        .iter()
        .map(|sample| *sample as f32 / 8_388_608.0)
        .collect();
    assert_samples_equal(&decoded, &expected);
}

#[test]
fn decodes_each_compressed_format_keeping_the_tone() {
    for name in [
        "tone-440.flac",
        "tone-440.mp3",
        "tone-440.m4a",
        "tone-440.ogg",
    ] {
        let decoded = decode_audio(&fixture(name), &BOUNDS).unwrap_or_else(|error| {
            panic!("{name}: {error}");
        });
        assert_eq!(decoded.sample_rate, FIXTURE_RATE, "{name}");
        let seconds = decoded.samples.len() as f64 / f64::from(FIXTURE_RATE);
        assert!((0.95..=1.15).contains(&seconds), "{name} lasts {seconds} s");
        let frequency = tone_frequency(&decoded.samples, FIXTURE_RATE);
        assert!(
            (frequency - FIXTURE_TONE_HZ).abs() < 5.0,
            "{name} holds {frequency} Hz"
        );
    }
}

/// specs/0104, CFU-5: Opus in Ogg (mono, as Firefox records) and in WebM (stereo, as Chrome
/// records), both one second of a 440 Hz sine made by ffmpeg 8.1.1's libopus encoder, decode at
/// 48 kHz with the encoder's pre-skip dropped.
#[test]
fn decodes_opus_in_ogg_and_webm() {
    for name in ["tone-440.opus", "tone-440-stereo.webm"] {
        let decoded = decode_audio(&fixture(name), &BOUNDS)
            .unwrap_or_else(|error| panic!("{name} did not decode: {error}"));
        assert_eq!(decoded.sample_rate, 48_000, "{name}");
        let seconds = decoded.samples.len() as f64 / 48_000.0;
        assert!((0.95..=1.05).contains(&seconds), "{name} lasts {seconds} s");
        let frequency = tone_frequency(&decoded.samples, 48_000);
        assert!(
            (frequency - FIXTURE_TONE_HZ).abs() < 5.0,
            "{name} holds {frequency} Hz"
        );
        assert!(
            decoded
                .samples
                .iter()
                .all(|sample| (-1.0..=1.0).contains(sample))
        );
    }
}

#[test]
fn refuses_an_opus_clip_longer_than_the_bound() {
    let short = AudioBounds {
        max_seconds: 0.5,
        max_samples: u64::MAX,
    };
    let error = decode_audio(&fixture("tone-440-stereo.webm"), &short).expect_err("too long");
    assert!(matches!(error, MediaError::AudioTooLong { .. }), "{error}");
}

#[test]
fn refuses_bytes_of_no_audio_format() {
    let text = b"This is a shift note typed instead of recorded.".repeat(20);
    for bytes in [text.as_slice(), &[]] {
        let error = decode_audio(bytes, &BOUNDS).expect_err("not audio");
        assert!(
            matches!(
                error,
                MediaError::UnknownAudioFormat { .. } | MediaError::Audio { .. }
            ),
            "{error}"
        );
    }
    let error = decode_audio(&text, &BOUNDS).expect_err("text");
    assert!(error.to_string().contains("WAV, FLAC, MP3"), "{error}");
}

/// A 16-bit PCM WAV stating nine channels; hound writes at most two without a channel mask, so
/// the header of a stereo file is rewritten.
fn wav_16_nine_channels() -> Vec<u8> {
    const CHANNELS: u16 = 9;
    let mut wav = encode_wav(wav_spec(2, SAMPLE_RATE, 16, false), &pcm_16_samples(144));
    let block_align = CHANNELS * 2;
    wav[22..24].copy_from_slice(&CHANNELS.to_le_bytes());
    wav[28..32].copy_from_slice(&(SAMPLE_RATE * u32::from(block_align)).to_le_bytes());
    wav[32..34].copy_from_slice(&block_align.to_le_bytes());
    wav
}

#[test]
fn refuses_nine_channels() {
    let wav = wav_16_nine_channels();
    let error = decode_audio(&wav, &BOUNDS).expect_err("9 channels");
    assert!(
        matches!(
            error,
            MediaError::UnsupportedChannels {
                channels: 9,
                max: 8
            }
        ),
        "{error}"
    );
}

/// The crafted header the fuzz target found overflowing symphonia's WAV parser (2026-11-24).
#[test]
fn refuses_a_wav_header_whose_channels_overflow_the_parser() {
    let error = decode_audio(&fixture("wav-channel-overflow.wav"), &BOUNDS).expect_err("crafted");
    assert!(
        matches!(
            error,
            MediaError::UnsupportedChannels {
                channels: 65_289,
                max: 8
            }
        ),
        "{error}"
    );
    // The same header two bytes into the clip, where the probe still finds it.
    let error = decode_audio(&fixture("wav-channel-overflow-after-junk.wav"), &BOUNDS)
        .expect_err("crafted after junk");
    assert!(
        matches!(
            error,
            MediaError::UnsupportedChannels {
                channels: 32_768,
                max: 8
            }
        ),
        "{error}"
    );
}

#[test]
fn refuses_a_float_sample_outside_the_unit_range() {
    let wav = encode_wav(
        wav_spec(1, SAMPLE_RATE, 32, true),
        &[0.0f32, 0.5, 1.5, -0.25],
    );
    let error = decode_audio(&wav, &BOUNDS).expect_err("1.5");
    assert!(matches!(error, MediaError::Audio { .. }), "{error}");
    assert!(error.to_string().contains("1.5"), "{error}");
}

#[test]
fn refuses_a_wav_over_the_bound_from_its_header() {
    let bounds = AudioBounds {
        max_seconds: 0.5,
        max_samples: u64::MAX,
    };
    let wav = encode_wav(
        wav_spec(1, SAMPLE_RATE, 16, false),
        &vec![0i16; SAMPLE_RATE as usize],
    );
    let error = decode_audio(&wav, &bounds).expect_err("one second over half");
    assert!(
        matches!(error, MediaError::AudioTooLong { seconds, max_seconds } if seconds == 1.0 && max_seconds == 0.5),
        "{error}"
    );
}

#[test]
fn refuses_an_mp3_without_a_length_header_over_the_bound() {
    let bounds = AudioBounds {
        max_seconds: 2.0,
        max_samples: u64::MAX,
    };
    let error = decode_audio(&fixture("tone-440-3s-no-header.mp3"), &bounds)
        .expect_err("three seconds over two");
    assert!(
        matches!(error, MediaError::AudioTooLong { seconds, .. } if seconds > 2.0 && seconds < 3.2),
        "{error}"
    );
}

#[test]
fn refuses_a_wav_cut_inside_its_header() {
    let wav = wav_16_mono();
    let error = decode_audio(&wav[..20], &BOUNDS).expect_err("header cut");
    assert!(
        matches!(
            error,
            MediaError::UnknownAudioFormat { .. } | MediaError::Audio { .. }
        ),
        "{error}"
    );
}

#[test]
fn resamples_to_the_speech_rate_keeping_the_tone() {
    for (rate, tone) in [(44_100, 1_000.0), (8_000, 440.0), (48_000, 6_500.0)] {
        let input = sine(tone, rate, 1.0);
        let output = resample_mono(&input, rate, SAMPLE_RATE).expect("resample");
        let expected = (input.len() as f64 * f64::from(SAMPLE_RATE) / f64::from(rate)).ceil();
        assert!(
            (output.len() as f64 - expected).abs() <= 1.0,
            "{rate} Hz: {} samples, {expected} expected",
            output.len()
        );
        let frequency = tone_frequency(&output, SAMPLE_RATE);
        assert!((frequency - tone).abs() < 5.0, "{rate} Hz: {frequency} Hz");
    }
}

#[test]
fn resampling_at_the_same_rate_returns_the_samples() {
    let input = sine(440.0, SAMPLE_RATE, 0.1);
    assert_eq!(
        resample_mono(&input, SAMPLE_RATE, SAMPLE_RATE).expect("same"),
        input
    );
}

/// Writes the WAV fixtures above into the fuzz seed corpus when asked, beside the compressed
/// fixtures copied from `tests/fixtures`. Run with
/// `ANET_MEDIA_WRITE_SEEDS=1 cargo test -p anet-media --test audio write_fuzz_seeds`.
#[test]
fn write_fuzz_seeds() {
    if std::env::var_os("ANET_MEDIA_WRITE_SEEDS").is_none() {
        return;
    }
    let seeds = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/decode_audio");
    let wav_seeds: [(&str, Vec<u8>); 5] = [
        ("pcm16_mono.wav", wav_16_mono()),
        ("pcm16_stereo.wav", wav_16_stereo()),
        ("float32_mono.wav", wav_f32_mono()),
        (
            "pcm16_44100.wav",
            encode_wav(wav_spec(1, 44_100, 16, false), &pcm_16_samples(16)),
        ),
        ("pcm16_nine_channels.wav", wav_16_nine_channels()),
    ];
    for (name, bytes) in wav_seeds {
        std::fs::write(seeds.join(name), bytes).expect("write audio seed");
    }
}

#[test]
fn a_clip_with_more_samples_than_allowed_is_refused() {
    let bounds = AudioBounds {
        max_seconds: 30.0,
        max_samples: 100,
    };
    let clip = encode_wav(wav_spec(1, SAMPLE_RATE, 16, false), &pcm_16_samples(101));
    assert!(matches!(
        decode_audio(&clip, &bounds),
        Err(MediaError::AudioTooManySamples { .. })
    ));
}
