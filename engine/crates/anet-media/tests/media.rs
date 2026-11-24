use std::path::PathBuf;
use std::time::{Duration, Instant};

use anet_media::{
    DecodedImage, ImageBounds, ImageFormat, MediaError, decode_image, detect_image_format,
};

const IMAGE_BOUNDS: ImageBounds = ImageBounds {
    max_pixels: 4_000_000,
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
}
