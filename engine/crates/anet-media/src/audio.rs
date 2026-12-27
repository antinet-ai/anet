//! Audio clips (specs/0026, specs/0099 SPL-1 and SPL-2): WAV, FLAC, MP3, AAC in MP4 or M4A,
//! Vorbis in Ogg, and Opus in Ogg or WebM (specs/0104, CFU-5), recognised from the bytes, decoded
//! by `symphonia` (Opus by `anet-opus`) into mono f32 samples, and resampled by `rubato` to the
//! rate a model takes (SPL-3).

use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

use crate::{AudioBounds, DecodedAudio, MediaError};

const MAX_CHANNELS: usize = 8;
const MAX_SAMPLE_RATE: u32 = 384_000;
const SUPPORTED_FORMATS: &str =
    "WAV, FLAC, MP3, AAC in MP4 or M4A, Vorbis in Ogg, or Opus in Ogg or WebM";
/// Frames per block the resampler works in; it rounds this to a size that suits the two rates.
const RESAMPLER_CHUNK_FRAMES: usize = 1024;

/// Decodes a clip into mono f32 samples in `[-1, 1]` at the clip's own rate, averaging its
/// channels. The duration is checked from the container's header before any packet is decoded
/// where the header states it, and while decoding otherwise.
pub fn decode_audio(bytes: &[u8], bounds: &AudioBounds) -> Result<DecodedAudio, MediaError> {
    // symphonia rates several of its decoders "Great" rather than "Excellent", meaning some crafted
    // streams may panic; a panic on outside bytes must be a refusal, not a dropped connection.
    catch_unwind(AssertUnwindSafe(|| decode_unguarded(bytes, bounds))).unwrap_or_else(|_| {
        Err(MediaError::Audio {
            reason: "the decoder stopped on malformed data".to_owned(),
        })
    })
}

fn decode_unguarded(bytes: &[u8], bounds: &AudioBounds) -> Result<DecodedAudio, MediaError> {
    check_wav_format_chunks(bytes)?;
    let mut reader = open_container(bytes)?;
    let track = reader
        .default_track(TrackType::Audio)
        .ok_or_else(|| MediaError::Audio {
            reason: "the file holds no audio track".to_owned(),
        })?;
    let track_id = track.id;
    let Some(CodecParameters::Audio(parameters)) = track.codec_params.clone() else {
        return Err(MediaError::Audio {
            reason: "the audio track states no codec".to_owned(),
        });
    };
    if parameters.codec == CODEC_ID_OPUS {
        return crate::opus::decode_opus_track(
            reader.as_mut(),
            track_id,
            parameters.extra_data.as_deref(),
            bounds,
        );
    }
    let stated_rate = parameters.sample_rate;
    if let Some(rate) = stated_rate {
        check_sample_rate(rate)?;
    }
    if let Some(channels) = &parameters.channels {
        check_channels(channels.count())?;
    }
    if let (Some(rate), Some(frames)) = (stated_rate, track.num_frames) {
        check_duration(frames, rate, bounds)?;
    }

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&parameters, &AudioDecoderOptions::default())
        .map_err(|error| match error {
            SymphoniaError::Unsupported(what) => MediaError::UnsupportedAudioCodec {
                codec: what.to_owned(),
            },
            other => audio_error(other),
        })?;

    let mut samples = Vec::new();
    let mut sample_rate: Option<u32> = None;
    let mut interleaved: Vec<f32> = Vec::new();
    while let Some(packet) = reader.next_packet().map_err(audio_error)? {
        if packet.track_id != track_id {
            continue;
        }
        let decoded = decoder.decode(&packet).map_err(audio_error)?;
        let rate = decoded.spec().rate();
        check_sample_rate(rate)?;
        match sample_rate {
            None => sample_rate = Some(rate),
            Some(first) if first != rate => {
                return Err(MediaError::Audio {
                    reason: format!("the sample rate changes from {first} Hz to {rate} Hz"),
                });
            }
            Some(_) => {}
        }
        let channels = decoded.spec().channels().count();
        check_channels(channels)?;
        decoded.copy_to_vec_interleaved(&mut interleaved);
        append_mono(&interleaved, channels, &mut samples)?;
        check_duration(samples.len() as u64, rate, bounds)?;
    }
    let Some(sample_rate) = sample_rate else {
        return Err(MediaError::Audio {
            reason: "the clip holds no audio samples".to_owned(),
        });
    };
    Ok(DecodedAudio {
        sample_rate,
        samples,
    })
}

/// symphonia-format-riff 0.6.1 multiplies a WAV header's channel count by its sample width in
/// 16 bits before checking either (`wave/chunks.rs`, found by this crate's fuzz target on
/// 2026-11-24), so a WAV's channels, sample width and rate are checked here before it parses them.
/// The probe scans past leading bytes for a container's signature, so every `RIFF` followed by
/// `WAVE` in the clip is checked, not only one at its start.
fn check_wav_format_chunks(bytes: &[u8]) -> Result<(), MediaError> {
    let mut search_from = 0;
    while let Some(found) = find(&bytes[search_from..], b"RIFF") {
        let start = search_from + found;
        if bytes.get(start + 8..start + 12) == Some(b"WAVE".as_slice()) {
            check_wav_format_chunk(&bytes[start..])?;
        }
        search_from = start + 1;
    }
    Ok(())
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Checks the format chunk of the WAV that starts at `riff[0]`.
fn check_wav_format_chunk(riff: &[u8]) -> Result<(), MediaError> {
    const RIFF_HEADER_BYTES: usize = 12;
    const CHUNK_HEADER_BYTES: usize = 8;
    const MAX_BITS_PER_SAMPLE: u16 = 64;
    let mut at = RIFF_HEADER_BYTES;
    while let Some(header) = riff.get(at..at + CHUNK_HEADER_BYTES) {
        let length = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        let body = at + CHUNK_HEADER_BYTES;
        if &header[0..4] == b"fmt " {
            let Some(format) = riff.get(body..body + 16) else {
                return Err(MediaError::Audio {
                    reason: "the WAV format chunk is cut short".to_owned(),
                });
            };
            let channels = u16::from_le_bytes([format[2], format[3]]);
            let rate = u32::from_le_bytes([format[4], format[5], format[6], format[7]]);
            let bits = u16::from_le_bytes([format[14], format[15]]);
            check_channels(usize::from(channels))?;
            check_sample_rate(rate)?;
            if bits > MAX_BITS_PER_SAMPLE {
                return Err(MediaError::Audio {
                    reason: format!("the WAV states {bits} bits per sample"),
                });
            }
            return Ok(());
        }
        // Chunks are padded to an even length.
        at = body.saturating_add(length).saturating_add(length & 1);
    }
    Ok(())
}

fn open_container(bytes: &[u8]) -> Result<Box<dyn FormatReader + 'static>, MediaError> {
    let source = MediaSourceStream::new(
        Box::new(Cursor::new(bytes.to_vec())),
        MediaSourceStreamOptions::default(),
    );
    symphonia::default::get_probe()
        .probe(
            &Hint::new(),
            source,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|error| match error {
            SymphoniaError::Unsupported(_) => MediaError::UnknownAudioFormat {
                supported: SUPPORTED_FORMATS,
            },
            other => audio_error(other),
        })
}

/// Averages each frame's channels into one sample, refusing a sample that is not a number or lies
/// outside `[-1, 1]`, which only a float stream can hold.
fn append_mono(
    interleaved: &[f32],
    channels: usize,
    mono: &mut Vec<f32>,
) -> Result<(), MediaError> {
    for frame in interleaved.chunks_exact(channels) {
        let mut sum = 0.0;
        for &sample in frame {
            if !sample.is_finite() || !(-1.0..=1.0).contains(&sample) {
                return Err(MediaError::Audio {
                    reason: format!("a sample is {sample}, outside [-1, 1]"),
                });
            }
            sum += sample;
        }
        mono.push(sum / channels as f32);
    }
    Ok(())
}

fn check_sample_rate(rate: u32) -> Result<(), MediaError> {
    if rate == 0 || rate > MAX_SAMPLE_RATE {
        return Err(MediaError::UnsupportedSampleRate {
            rate,
            max: MAX_SAMPLE_RATE,
        });
    }
    Ok(())
}

fn check_channels(channels: usize) -> Result<(), MediaError> {
    if channels == 0 || channels > MAX_CHANNELS {
        return Err(MediaError::UnsupportedChannels {
            channels,
            max: MAX_CHANNELS,
        });
    }
    Ok(())
}

pub(crate) fn check_duration(
    frames: u64,
    rate: u32,
    bounds: &AudioBounds,
) -> Result<(), MediaError> {
    let seconds = frames as f64 / f64::from(rate);
    if seconds > bounds.max_seconds {
        return Err(MediaError::AudioTooLong {
            seconds,
            max_seconds: bounds.max_seconds,
        });
    }
    if frames > bounds.max_samples {
        return Err(MediaError::AudioTooManySamples {
            samples: frames,
            max_samples: bounds.max_samples,
        });
    }
    Ok(())
}

fn audio_error(error: SymphoniaError) -> MediaError {
    MediaError::Audio {
        reason: error.to_string(),
    }
}

/// Resamples mono samples from `from_rate` to `to_rate` with band-limited (windowed sinc)
/// filtering, returning exactly the frames the ratio gives, rounded up.
pub fn resample_mono(
    samples: &[f32],
    from_rate: u32,
    to_rate: u32,
) -> Result<Vec<f32>, MediaError> {
    check_sample_rate(from_rate)?;
    check_sample_rate(to_rate)?;
    if from_rate == to_rate || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let mut resampler = Fft::<f32>::new(
        from_rate as usize,
        to_rate as usize,
        RESAMPLER_CHUNK_FRAMES,
        1,
        FixedSync::Both,
    )
    .map_err(resample_error)?;
    let input = InterleavedSlice::new(samples, 1, samples.len()).map_err(resample_error)?;
    let output = resampler
        .process_all(&input, samples.len(), None)
        .map_err(resample_error)?;
    Ok(output.take_data())
}

fn resample_error(error: impl std::fmt::Display) -> MediaError {
    MediaError::Resample {
        reason: error.to_string(),
    }
}
