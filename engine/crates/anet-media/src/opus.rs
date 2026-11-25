//! Opus in Ogg and WebM (specs/0104, CFU-5): the container is read by `symphonia`, which hands
//! over the Opus identification header and the packets, and the packets are decoded by
//! `opus-decoder`, a decoder in safe Rust.
//!
//! The decoder always decodes two channels. Its stereo output passed the 12 RFC 8251 test vectors
//! under the reference `opus_compare` check, with the range coder's final state equal to the
//! encoder's after every packet, while its own one-channel downmix failed six of them (measured
//! 2026-11-25, specs/0104 status log). The two channels are averaged here, as every other format's
//! channels are.

use opus_decoder::OpusDecoder;
use symphonia::core::formats::FormatReader;

use crate::audio::check_duration;
use crate::{AudioBounds, DecodedAudio, MediaError};

/// Opus always decodes at 48 kHz; the header's input rate is informational only (RFC 7845 5.1).
const OPUS_SAMPLE_RATE: u32 = 48_000;
const DECODED_CHANNELS: usize = 2;
const IDENTIFICATION_MAGIC: &[u8; 8] = b"OpusHead";
const IDENTIFICATION_HEADER_BYTES: usize = 19;
/// Mapping family 0 is one stream of one or two channels; the others are multistream layouts.
const SINGLE_STREAM_MAPPING: u8 = 0;

/// What the identification header says about the stream (RFC 7845 5.1).
#[derive(Debug, Clone, Copy, PartialEq)]
struct IdentificationHeader {
    channels: u8,
    pre_skip_frames: usize,
    output_gain: f32,
}

fn parse_identification_header(header: &[u8]) -> Result<IdentificationHeader, MediaError> {
    let malformed = |reason: &str| MediaError::Audio {
        reason: format!("the Opus identification header {reason}"),
    };
    if header.len() < IDENTIFICATION_HEADER_BYTES {
        return Err(malformed("is cut short"));
    }
    if &header[0..8] != IDENTIFICATION_MAGIC {
        return Err(malformed("does not start with OpusHead"));
    }
    // The upper four bits are the major version; only version 0 exists, and a later major version
    // is not backwards compatible (RFC 7845 5.1).
    if header[8] >> 4 != 0 {
        return Err(malformed(&format!("has version {}", header[8])));
    }
    let channels = header[9];
    let pre_skip_frames = usize::from(u16::from_le_bytes([header[10], header[11]]));
    let gain_q8_db = i16::from_le_bytes([header[16], header[17]]);
    let mapping_family = header[18];
    if mapping_family != SINGLE_STREAM_MAPPING || !(1..=2).contains(&channels) {
        return Err(MediaError::UnsupportedAudioCodec {
            codec: format!("Opus with {channels} channels in mapping family {mapping_family}"),
        });
    }
    // The gain is in Q7.8 decibels and is applied to the decoded output (RFC 7845 5.1).
    let output_gain = 10f32.powf(f32::from(gain_q8_db) / (20.0 * 256.0));
    Ok(IdentificationHeader {
        channels,
        pre_skip_frames,
        output_gain,
    })
}

/// Decodes the Opus track `track_id` of `reader` into mono samples at 48 kHz.
pub(crate) fn decode_opus_track(
    reader: &mut dyn FormatReader,
    track_id: u32,
    identification_header: Option<&[u8]>,
    bounds: &AudioBounds,
) -> Result<DecodedAudio, MediaError> {
    let header =
        parse_identification_header(identification_header.ok_or_else(|| MediaError::Audio {
            reason: "the Opus track carries no identification header".to_owned(),
        })?)?;
    let mut decoder = OpusDecoder::new(OPUS_SAMPLE_RATE, DECODED_CHANNELS).map_err(|error| {
        MediaError::Audio {
            reason: format!("the Opus decoder did not start: {error}"),
        }
    })?;
    let mut pcm = vec![0i16; OpusDecoder::MAX_FRAME_SIZE_48K * DECODED_CHANNELS];
    let mut samples = Vec::new();
    let mut frames_to_skip = header.pre_skip_frames;
    while let Some(packet) = reader.next_packet().map_err(|error| MediaError::Audio {
        reason: error.to_string(),
    })? {
        if packet.track_id != track_id {
            continue;
        }
        let frames = decoder
            .decode(&packet.data, &mut pcm, false)
            .map_err(|error| MediaError::Audio {
                reason: format!("an Opus packet could not be decoded: {error}"),
            })?;
        let skipped = frames.min(frames_to_skip);
        frames_to_skip -= skipped;
        let (decoded_frames, _) = pcm[skipped * DECODED_CHANNELS..frames * DECODED_CHANNELS]
            .as_chunks::<DECODED_CHANNELS>();
        for frame in decoded_frames {
            let left = f32::from(frame[0]) / 32_768.0;
            let right = f32::from(frame[1]) / 32_768.0;
            let mono = (left + right) / 2.0 * header.output_gain;
            samples.push(mono.clamp(-1.0, 1.0));
        }
        check_duration(samples.len() as u64, OPUS_SAMPLE_RATE, bounds)?;
    }
    if samples.is_empty() {
        return Err(MediaError::Audio {
            reason: "the clip holds no audio samples".to_owned(),
        });
    }
    Ok(DecodedAudio {
        sample_rate: OPUS_SAMPLE_RATE,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(channels: u8, pre_skip: u16, gain: i16, family: u8) -> Vec<u8> {
        let mut bytes = IDENTIFICATION_MAGIC.to_vec();
        bytes.push(1);
        bytes.push(channels);
        bytes.extend_from_slice(&pre_skip.to_le_bytes());
        bytes.extend_from_slice(&48_000u32.to_le_bytes());
        bytes.extend_from_slice(&gain.to_le_bytes());
        bytes.push(family);
        bytes
    }

    #[test]
    fn a_stereo_header_gives_its_pre_skip_and_unit_gain() {
        let parsed = parse_identification_header(&header(2, 312, 0, 0)).unwrap();
        assert_eq!(parsed.channels, 2);
        assert_eq!(parsed.pre_skip_frames, 312);
        assert!((parsed.output_gain - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn a_gain_of_six_decibels_doubles_the_output() {
        let parsed = parse_identification_header(&header(1, 0, 6 * 256, 0)).unwrap();
        assert!((parsed.output_gain - 1.995).abs() < 0.01);
    }

    #[test]
    fn multistream_and_wide_streams_are_refused_by_name() {
        for (channels, family) in [(6, 1), (3, 0), (0, 0), (2, 255)] {
            let error = parse_identification_header(&header(channels, 0, 0, family)).unwrap_err();
            assert!(
                matches!(error, MediaError::UnsupportedAudioCodec { .. }),
                "{channels} channels in family {family} gave {error}"
            );
        }
    }

    #[test]
    fn a_short_or_foreign_header_is_refused() {
        assert!(parse_identification_header(b"OpusHead").is_err());
        let mut foreign = header(2, 0, 0, 0);
        foreign[0] = b'X';
        assert!(parse_identification_header(&foreign).is_err());
        let mut future = header(2, 0, 0, 0);
        future[8] = 0x10;
        assert!(parse_identification_header(&future).is_err());
    }
}
