use std::io::Cursor;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anet_media::{
    AudioBounds, DecodedAudio, DecodedImage, ImageBounds, ImageFormat, MediaError, decode_image,
    decode_wav, detect_image_format,
};

const SAMPLE_RATE: u32 = 16_000;
const IMAGE_BOUNDS: ImageBounds = ImageBounds {
    max_pixels: 4_000_000,
};
const AUDIO_BOUNDS: AudioBounds = AudioBounds {
    max_seconds: 30.0,
    required_sample_rate: Some(SAMPLE_RATE),
};
const JPEG_TOLERANCE: u8 = 8;

fn pattern_pixel(x: u32, y: u32) -> [u8; 3] {
    [(x * 30) as u8, (y * 40) as u8, 7]
}

fn encode_png(width: u32, height: u32, color_type: png::ColorType, pixels: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, width, height);
    encoder.set_color(color_type);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().expect("PNG header");
    writer.write_image_data(pixels).expect("PNG image data");
    writer.finish().expect("PNG finish");
    bytes
}

fn rgb_png_8x6() -> Vec<u8> {
    let pixels: Vec<u8> = (0..6)
        .flat_map(|y| (0..8).flat_map(move |x| pattern_pixel(x, y)))
        .collect();
    encode_png(8, 6, png::ColorType::Rgb, &pixels)
}

fn rgba_png_5x4() -> Vec<u8> {
    let pixels: Vec<u8> = (0..4)
        .flat_map(|y| {
            (0..5).flat_map(move |x| {
                let [r, g, b] = pattern_pixel(x, y);
                [r, g, b, (x * 50) as u8]
            })
        })
        .collect();
    encode_png(5, 4, png::ColorType::Rgba, &pixels)
}

fn gray_png_4x4() -> Vec<u8> {
    let pixels: Vec<u8> = (0..16u8).map(|index| index * 16).collect();
    encode_png(4, 4, png::ColorType::Grayscale, &pixels)
}

fn jpeg_8x8() -> Vec<u8> {
    let pixels: Vec<u8> = (0..8)
        .flat_map(|y| (0..8).flat_map(move |x| pattern_pixel(x, y)))
        .collect();
    let mut bytes = Vec::new();
    let mut encoder = jpeg_encoder::Encoder::new(&mut bytes, 100);
    encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::F_1_1);
    encoder
        .encode(&pixels, 8, 8, jpeg_encoder::ColorType::Rgb)
        .expect("JPEG encode");
    bytes
}

fn gray_jpeg_8x8() -> Vec<u8> {
    let pixels: Vec<u8> = (0..64u8).map(|index| index * 4).collect();
    let mut bytes = Vec::new();
    let encoder = jpeg_encoder::Encoder::new(&mut bytes, 100);
    encoder
        .encode(&pixels, 8, 8, jpeg_encoder::ColorType::Luma)
        .expect("JPEG encode");
    bytes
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

fn pcm_16_samples(count: usize) -> Vec<i16> {
    (0..count).map(|index| (index as i16 - 8) * 500).collect()
}

fn encode_wav_i16(spec: hound::WavSpec, samples: &[i16]) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut cursor, spec).expect("WAV header");
    for sample in samples {
        writer.write_sample(*sample).expect("WAV sample");
    }
    writer.finalize().expect("WAV finalize");
    cursor.into_inner()
}

fn encode_wav_f32(spec: hound::WavSpec, samples: &[f32]) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut cursor, spec).expect("WAV header");
    for sample in samples {
        writer.write_sample(*sample).expect("WAV sample");
    }
    writer.finalize().expect("WAV finalize");
    cursor.into_inner()
}

fn wav_16_mono() -> Vec<u8> {
    encode_wav_i16(wav_spec(1, SAMPLE_RATE, 16, false), &pcm_16_samples(16))
}

fn wav_16_stereo() -> Vec<u8> {
    encode_wav_i16(wav_spec(2, SAMPLE_RATE, 16, false), &pcm_16_samples(32))
}

fn wav_f32_mono() -> Vec<u8> {
    let samples: Vec<f32> = (0..16).map(|index| (index as f32 - 8.0) / 8.0).collect();
    encode_wav_f32(wav_spec(1, SAMPLE_RATE, 32, true), &samples)
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn png_chunk(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut chunk = Vec::new();
    chunk.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let mut body = kind.to_vec();
    body.extend_from_slice(payload);
    chunk.extend_from_slice(&body);
    chunk.extend_from_slice(&crc32(&body).to_be_bytes());
    chunk
}

/// A PNG signature and IHDR stating the given size, with no image data
/// behind it: everything a decoder sees before deciding whether to allocate.
fn png_header_only(width: u32, height: u32) -> Vec<u8> {
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut bytes = vec![0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
    bytes.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    bytes
}

/// Rewrites the height and width of the first SOF0 marker of a baseline
/// JPEG, so its header claims a size its scan data never fills.
fn jpeg_with_frame_size(mut jpeg: Vec<u8>, width: u16, height: u16) -> Vec<u8> {
    let sof_position = jpeg
        .windows(2)
        .position(|pair| pair == [0xff, 0xc0])
        .expect("SOF0 marker");
    let height_offset = sof_position + 5;
    jpeg[height_offset..height_offset + 2].copy_from_slice(&height.to_be_bytes());
    jpeg[height_offset + 2..height_offset + 4].copy_from_slice(&width.to_be_bytes());
    jpeg
}

fn pixel_at(image: &DecodedImage, x: u32, y: u32) -> [u8; 3] {
    let offset = ((y * image.width + x) * 3) as usize;
    [
        image.rgb[offset],
        image.rgb[offset + 1],
        image.rgb[offset + 2],
    ]
}

fn assert_pixel_within(found: [u8; 3], expected: [u8; 3], tolerance: u8) {
    for channel in 0..3 {
        let difference = found[channel].abs_diff(expected[channel]);
        assert!(
            difference <= tolerance,
            "channel {channel}: found {} expected {} (tolerance {tolerance})",
            found[channel],
            expected[channel]
        );
    }
}

fn assert_samples_equal(decoded: &DecodedAudio, expected: &[f32]) {
    assert_eq!(decoded.sample_rate, SAMPLE_RATE);
    assert_eq!(decoded.samples.len(), expected.len());
    for (index, (found, wanted)) in decoded.samples.iter().zip(expected).enumerate() {
        assert_eq!(found, wanted, "sample {index}");
    }
}

#[test]
fn detects_png_and_jpeg_by_magic_bytes() {
    assert!(matches!(
        detect_image_format(&rgb_png_8x6()),
        Ok(ImageFormat::Png)
    ));
    assert!(matches!(
        detect_image_format(&jpeg_8x8()),
        Ok(ImageFormat::Jpeg)
    ));
    assert!(matches!(
        detect_image_format(b"GIF89a"),
        Err(MediaError::UnknownImageFormat)
    ));
}

#[test]
fn decodes_rgb_png() {
    let image = decode_image(&rgb_png_8x6(), &IMAGE_BOUNDS).expect("RGB PNG");
    assert_eq!((image.width, image.height), (8, 6));
    assert_eq!(image.rgb.len(), 8 * 6 * 3);
    assert_eq!(pixel_at(&image, 3, 5), pattern_pixel(3, 5));
    assert_eq!(pixel_at(&image, 7, 0), pattern_pixel(7, 0));
}

#[test]
fn decodes_rgba_png_dropping_alpha() {
    let image = decode_image(&rgba_png_5x4(), &IMAGE_BOUNDS).expect("RGBA PNG");
    assert_eq!((image.width, image.height), (5, 4));
    assert_eq!(image.rgb.len(), 5 * 4 * 3);
    assert_eq!(pixel_at(&image, 4, 3), pattern_pixel(4, 3));
}

#[test]
fn decodes_grayscale_png_as_rgb() {
    let image = decode_image(&gray_png_4x4(), &IMAGE_BOUNDS).expect("grayscale PNG");
    assert_eq!((image.width, image.height), (4, 4));
    assert_eq!(image.rgb.len(), 4 * 4 * 3);
    assert_eq!(pixel_at(&image, 1, 2), [9 * 16, 9 * 16, 9 * 16]);
}

#[test]
fn decodes_jpeg_within_tolerance() {
    let image = decode_image(&jpeg_8x8(), &IMAGE_BOUNDS).expect("JPEG");
    assert_eq!((image.width, image.height), (8, 8));
    assert_eq!(image.rgb.len(), 8 * 8 * 3);
    assert_pixel_within(pixel_at(&image, 2, 3), pattern_pixel(2, 3), JPEG_TOLERANCE);
    assert_pixel_within(pixel_at(&image, 7, 7), pattern_pixel(7, 7), JPEG_TOLERANCE);
}

#[test]
fn decodes_grayscale_jpeg_as_rgb() {
    let image = decode_image(&gray_jpeg_8x8(), &IMAGE_BOUNDS).expect("grayscale JPEG");
    assert_eq!((image.width, image.height), (8, 8));
    assert_eq!(image.rgb.len(), 8 * 8 * 3);
    let gray = (8 * 3 + 5) * 4;
    assert_pixel_within(pixel_at(&image, 5, 3), [gray, gray, gray], JPEG_TOLERANCE);
}

#[test]
fn decodes_16_bit_mono_wav() {
    let decoded = decode_wav(&wav_16_mono(), &AUDIO_BOUNDS).expect("16-bit mono");
    let expected: Vec<f32> = pcm_16_samples(16)
        .iter()
        .map(|sample| f32::from(*sample) / 32768.0)
        .collect();
    assert_samples_equal(&decoded, &expected);
}

#[test]
fn decodes_16_bit_stereo_wav_by_averaging() {
    let decoded = decode_wav(&wav_16_stereo(), &AUDIO_BOUNDS).expect("16-bit stereo");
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
    let decoded = decode_wav(&wav_f32_mono(), &AUDIO_BOUNDS).expect("32-bit float");
    let expected: Vec<f32> = (0..16).map(|index| (index as f32 - 8.0) / 8.0).collect();
    assert_samples_equal(&decoded, &expected);
}

#[test]
fn decodes_16_bit_rgba_png_at_the_pixel_bound() {
    let width = 1000u32;
    let height = 1000u32;
    let pixels: Vec<u8> = (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                let [red, green, blue] = pattern_pixel(x % 8, y % 6);
                [red, red, green, green, blue, blue, 0xff, 0x00]
            })
        })
        .collect();
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Sixteen);
    let mut writer = encoder.write_header().expect("PNG header");
    writer.write_image_data(&pixels).expect("PNG image data");
    writer.finish().expect("PNG finish");

    let bounds = ImageBounds {
        max_pixels: u64::from(width) * u64::from(height),
    };
    let image = decode_image(&bytes, &bounds).expect("16-bit RGBA PNG at the bound");
    assert_eq!((image.width, image.height), (width, height));
    assert_eq!(image.rgb.len(), (width * height * 3) as usize);
    assert_eq!(pixel_at(&image, 11, 7), pattern_pixel(3, 1));
}

#[test]
fn refuses_png_header_above_pixel_bound_without_decoding() {
    let started = Instant::now();
    let error = decode_image(&png_header_only(100_000, 100_000), &IMAGE_BOUNDS)
        .expect_err("100000 by 100000");
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "the refusal took {:?}",
        started.elapsed()
    );
    assert!(matches!(
        error,
        MediaError::ImageTooLarge {
            width: 100_000,
            height: 100_000,
            max_pixels: 4_000_000
        }
    ));
}

#[test]
fn refuses_png_above_pixel_bound_by_exactly_one_pixel() {
    let bounds = ImageBounds { max_pixels: 47 };
    let error = decode_image(&rgb_png_8x6(), &bounds).expect_err("48 pixels over 47");
    assert!(matches!(
        error,
        MediaError::ImageTooLarge {
            width: 8,
            height: 6,
            max_pixels: 47
        }
    ));
    let bounds = ImageBounds { max_pixels: 48 };
    decode_image(&rgb_png_8x6(), &bounds).expect("48 pixels at 48");
}

#[test]
fn refuses_jpeg_header_above_pixel_bound_without_decoding() {
    let patched = jpeg_with_frame_size(jpeg_8x8(), 60_000, 60_000);
    let started = Instant::now();
    let error = decode_image(&patched, &IMAGE_BOUNDS).expect_err("60000 by 60000");
    assert!(started.elapsed() < Duration::from_secs(1));
    assert!(matches!(
        error,
        MediaError::ImageTooLarge {
            width: 60_000,
            height: 60_000,
            max_pixels: 4_000_000
        }
    ));
}

#[test]
fn refuses_png_with_zero_width() {
    let error = decode_image(&png_header_only(0, 10), &IMAGE_BOUNDS).expect_err("zero width");
    assert!(matches!(error, MediaError::Image { .. }), "{error}");
}

#[test]
fn refuses_jpeg_with_zero_width() {
    let patched = jpeg_with_frame_size(jpeg_8x8(), 0, 8);
    let error = decode_image(&patched, &IMAGE_BOUNDS).expect_err("zero width");
    assert!(matches!(error, MediaError::Image { .. }), "{error}");
}

#[test]
fn refuses_truncated_png() {
    let png = rgb_png_8x6();
    let error = decode_image(&png[..png.len() / 2], &IMAGE_BOUNDS).expect_err("truncated PNG");
    assert!(matches!(error, MediaError::Image { .. }), "{error}");
}

#[test]
fn refuses_truncated_jpeg() {
    let jpeg = jpeg_8x8();
    let error = decode_image(&jpeg[..jpeg.len() / 2], &IMAGE_BOUNDS).expect_err("truncated JPEG");
    assert!(matches!(error, MediaError::Image { .. }), "{error}");
}

#[test]
fn refuses_bytes_of_no_known_image_format() {
    let random: Vec<u8> = (0..256u32)
        .map(|index| (index.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect();
    assert!(matches!(
        decode_image(&random, &IMAGE_BOUNDS),
        Err(MediaError::UnknownImageFormat)
    ));
    assert!(matches!(
        decode_image(&[], &IMAGE_BOUNDS),
        Err(MediaError::UnknownImageFormat)
    ));
}

#[test]
fn refuses_24_bit_wav() {
    let samples: Vec<i32> = (0..16).map(|index| index * 1000).collect();
    let mut cursor = Cursor::new(Vec::new());
    let mut writer =
        hound::WavWriter::new(&mut cursor, wav_spec(1, SAMPLE_RATE, 24, false)).expect("header");
    for sample in samples {
        writer.write_sample(sample).expect("sample");
    }
    writer.finalize().expect("finalize");
    let error = decode_wav(&cursor.into_inner(), &AUDIO_BOUNDS).expect_err("24-bit");
    assert!(matches!(
        error,
        MediaError::UnsupportedWavEncoding {
            bits: 24,
            float: false
        }
    ));
}

#[test]
fn refuses_three_channel_wav() {
    let wav = encode_wav_i16(wav_spec(3, SAMPLE_RATE, 16, false), &pcm_16_samples(48));
    let error = decode_wav(&wav, &AUDIO_BOUNDS).expect_err("3 channels");
    assert!(matches!(
        error,
        MediaError::UnsupportedChannels { channels: 3 }
    ));
}

#[test]
fn refuses_wav_at_another_sample_rate() {
    let wav = encode_wav_i16(wav_spec(1, 44_100, 16, false), &pcm_16_samples(16));
    let error = decode_wav(&wav, &AUDIO_BOUNDS).expect_err("44100 Hz");
    assert!(matches!(
        error,
        MediaError::WrongSampleRate {
            found: 44_100,
            required: 16_000
        }
    ));
}

#[test]
fn refuses_wav_above_seconds_bound_without_reading_samples() {
    let bounds = AudioBounds {
        max_seconds: 0.5,
        required_sample_rate: Some(SAMPLE_RATE),
    };
    let one_second = vec![0i16; SAMPLE_RATE as usize];
    let wav = encode_wav_i16(wav_spec(1, SAMPLE_RATE, 16, false), &one_second);
    let error = decode_wav(&wav, &bounds).expect_err("one second over half");
    assert!(matches!(
        error,
        MediaError::AudioTooLong {
            seconds,
            max_seconds
        } if seconds == 1.0 && max_seconds == 0.5
    ));
}

#[test]
fn refuses_float_wav_sample_outside_unit_range() {
    let wav = encode_wav_f32(wav_spec(1, SAMPLE_RATE, 32, true), &[0.0, 0.5, 1.5, -0.25]);
    let error = decode_wav(&wav, &AUDIO_BOUNDS).expect_err("1.5");
    assert!(matches!(error, MediaError::Wav { .. }), "{error}");
}

#[test]
fn refuses_truncated_wav() {
    let wav = wav_16_mono();
    let error = decode_wav(&wav[..wav.len() - 7], &AUDIO_BOUNDS).expect_err("truncated WAV");
    assert!(matches!(error, MediaError::Wav { .. }), "{error}");
    let error = decode_wav(&wav[..20], &AUDIO_BOUNDS).expect_err("header cut");
    assert!(matches!(error, MediaError::Wav { .. }), "{error}");
}

#[test]
fn refuses_bytes_that_are_not_wav() {
    let random: Vec<u8> = (0..256u32)
        .map(|index| (index.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect();
    assert!(matches!(
        decode_wav(&random, &AUDIO_BOUNDS),
        Err(MediaError::Wav { .. })
    ));
    assert!(matches!(
        decode_wav(&[], &AUDIO_BOUNDS),
        Err(MediaError::Wav { .. })
    ));
}

/// Writes the fixtures above into the fuzz seed corpus when asked, so the
/// seeds in version control are exactly what these tests decode. Run with
/// `ANET_MEDIA_WRITE_SEEDS=1 cargo test -p anet-media write_fuzz_seeds`.
#[test]
fn write_fuzz_seeds() {
    if std::env::var_os("ANET_MEDIA_WRITE_SEEDS").is_none() {
        return;
    }
    let seeds = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds");
    let image_seeds: [(&str, Vec<u8>); 7] = [
        ("rgb_8x6.png", rgb_png_8x6()),
        ("rgba_5x4.png", rgba_png_5x4()),
        ("gray_4x4.png", gray_png_4x4()),
        ("rgb_8x8.jpg", jpeg_8x8()),
        ("gray_8x8.jpg", gray_jpeg_8x8()),
        ("header_only_100000.png", png_header_only(100_000, 100_000)),
        (
            "frame_60000.jpg",
            jpeg_with_frame_size(jpeg_8x8(), 60_000, 60_000),
        ),
    ];
    for (name, bytes) in image_seeds {
        std::fs::write(seeds.join("decode_image").join(name), bytes).expect("write image seed");
    }
    let wav_seeds: [(&str, Vec<u8>); 5] = [
        ("pcm16_mono.wav", wav_16_mono()),
        ("pcm16_stereo.wav", wav_16_stereo()),
        ("float32_mono.wav", wav_f32_mono()),
        (
            "pcm16_44100.wav",
            encode_wav_i16(wav_spec(1, 44_100, 16, false), &pcm_16_samples(16)),
        ),
        (
            "pcm16_three_channels.wav",
            encode_wav_i16(wav_spec(3, SAMPLE_RATE, 16, false), &pcm_16_samples(48)),
        ),
    ];
    for (name, bytes) in wav_seeds {
        std::fs::write(seeds.join("decode_wav").join(name), bytes).expect("write wav seed");
    }
}
