//! Decodes the media a request carries (specs/0026, VIS-2): PNG and
//! JPEG into packed RGB8, audio clips into f32 mono samples (specs/0099), and packed RGB8 resized
//! to a model's frame (specs/0096). Only Rust decoders
//! are used (`png`, `zune-jpeg`, `symphonia`), so the C parsers compiled into
//! The runtime's multimodal library are never given outside bytes. Every
//! decoder reads the header first and the stated size is checked against
//! the site's bounds before any pixel or sample is read, so a small file
//! that claims a huge image or a long clip is refused without the
//! allocation it asks for.

mod audio;
mod opus;
mod resize;

pub use audio::{decode_audio, resample_mono};
pub use resize::resize_rgb;

use std::io::Cursor;

use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
const JPEG_SIGNATURE: [u8; 3] = [0xff, 0xd8, 0xff];
/// The largest dimension a JPEG frame header can state (its fields are
/// 16-bit), passed to `zune-jpeg` so its own dimension limit never fires
/// before the pixel bound of this crate does.
const JPEG_MAX_DIMENSION: usize = u16::MAX as usize;
/// Bytes a PNG decoder may need per pixel beyond the output itself: the
/// raw 16-bit RGBA row and its predecessor are the widest it keeps.
const PNG_BYTES_PER_PIXEL_ALLOWANCE: u64 = 16;
/// Fixed room for the PNG decoder's own buffers (its 128 KiB stream
/// buffer, palettes, an ICC profile) on top of the per-pixel allowance.
const PNG_FIXED_ALLOCATION_ALLOWANCE: u64 = 4 * 1024 * 1024;
const RGB_BYTES_PER_PIXEL: usize = 3;

/// An image as packed 8-bit RGB, row-major, `width * height * 3` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// An audio clip as mono samples in `[-1, 1]` at `sample_rate` Hz.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudio {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    Png,
    Jpeg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageBounds {
    pub max_pixels: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioBounds {
    pub max_seconds: f64,
    /// The memory a clip may unpack to, whatever rate it is sampled at.
    pub max_samples: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    #[error("The image is neither PNG nor JPEG (its first bytes match no supported format)")]
    UnknownImageFormat,
    #[error("The image could not be decoded: {reason}")]
    Image { reason: String },
    #[error("The image is {width} by {height} pixels, above the bound of {max_pixels} pixels")]
    ImageTooLarge {
        width: u32,
        height: u32,
        max_pixels: u64,
    },
    #[error("The audio is in no supported format; send {supported}")]
    UnknownAudioFormat { supported: &'static str },
    #[error("The audio is encoded as {codec}, which is not supported")]
    UnsupportedAudioCodec { codec: String },
    #[error("The audio could not be decoded: {reason}")]
    Audio { reason: String },
    #[error("The audio has {channels} channels; at most {max} are supported")]
    UnsupportedChannels { channels: usize, max: usize },
    #[error("The audio is sampled at {rate} Hz; rates from 1 Hz to {max} Hz are supported")]
    UnsupportedSampleRate { rate: u32, max: u32 },
    #[error("The audio lasts {seconds} seconds, above the bound of {max_seconds} seconds")]
    AudioTooLong { seconds: f64, max_seconds: f64 },
    #[error("The audio has {samples} samples, above the bound of {max_samples} samples")]
    AudioTooManySamples { samples: u64, max_samples: u64 },
    #[error("The image could not be resized: {reason}")]
    Resize { reason: String },
    #[error("The audio could not be resampled: {reason}")]
    Resample { reason: String },
}

/// Names the format the first bytes announce, without reading further.
pub fn detect_image_format(bytes: &[u8]) -> Result<ImageFormat, MediaError> {
    if bytes.starts_with(&PNG_SIGNATURE) {
        return Ok(ImageFormat::Png);
    }
    if bytes.starts_with(&JPEG_SIGNATURE) {
        return Ok(ImageFormat::Jpeg);
    }
    Err(MediaError::UnknownImageFormat)
}

/// Decodes a PNG or JPEG, told apart by its first bytes, into packed RGB8.
/// Grayscale, palette and alpha images are expanded to RGB and alpha is
/// dropped. The header's dimensions are checked against `bounds` before
/// any pixel data is decoded.
pub fn decode_image(bytes: &[u8], bounds: &ImageBounds) -> Result<DecodedImage, MediaError> {
    match detect_image_format(bytes)? {
        ImageFormat::Png => decode_png(bytes, bounds),
        ImageFormat::Jpeg => decode_jpeg(bytes, bounds),
    }
}

fn decode_png(bytes: &[u8], bounds: &ImageBounds) -> Result<DecodedImage, MediaError> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_limits(png::Limits {
        bytes: png_allocation_limit(bounds.max_pixels),
    });
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    decoder.set_ignore_text_chunk(true);

    let header = decoder.read_header_info().map_err(png_error)?;
    let width = header.width;
    let height = header.height;
    check_pixel_bound(width, height, bounds)?;

    let mut reader = decoder.read_info().map_err(png_error)?;
    let output_size = reader
        .output_buffer_size()
        .ok_or_else(|| MediaError::Image {
            reason: "the PNG output size overflows the address space".to_owned(),
        })?;
    let mut output = vec![0u8; output_size];
    let frame = reader.next_frame(&mut output).map_err(png_error)?;
    if frame.width != width || frame.height != height {
        return Err(MediaError::Image {
            reason: format!(
                "the PNG header states {width} by {height} pixels but its first frame is {} by {}",
                frame.width, frame.height
            ),
        });
    }
    let pixels = &output[..frame.buffer_size()];

    let rgb = match (frame.color_type, frame.bit_depth) {
        (png::ColorType::Rgb, png::BitDepth::Eight) => pixels.to_vec(),
        (png::ColorType::Rgba, png::BitDepth::Eight) => drop_alpha(pixels),
        (png::ColorType::Grayscale, png::BitDepth::Eight) => expand_gray(pixels, 1),
        (png::ColorType::GrayscaleAlpha, png::BitDepth::Eight) => expand_gray(pixels, 2),
        (color_type, bit_depth) => {
            return Err(MediaError::Image {
                reason: format!(
                    "the PNG decoded to {color_type:?} at {bit_depth:?} bits, which is not an 8-bit colour type"
                ),
            });
        }
    };
    finish_image(width, height, rgb)
}

fn decode_jpeg(bytes: &[u8], bounds: &ImageBounds) -> Result<DecodedImage, MediaError> {
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(JPEG_MAX_DIMENSION)
        .set_max_height(JPEG_MAX_DIMENSION);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(jpeg_error)?;
    let info = decoder.info().ok_or_else(|| MediaError::Image {
        reason: "the JPEG headers decoded without a frame header".to_owned(),
    })?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    check_pixel_bound(width, height, bounds)?;

    let rgb = decoder.decode().map_err(jpeg_error)?;
    finish_image(width, height, rgb)
}

/// Refuses a zero dimension and a pixel count above the bound, from the
/// header alone, before the decoder allocates for the image.
fn check_pixel_bound(width: u32, height: u32, bounds: &ImageBounds) -> Result<(), MediaError> {
    if width == 0 || height == 0 {
        return Err(MediaError::Image {
            reason: format!("the header states {width} by {height} pixels; both must be above 0"),
        });
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > bounds.max_pixels {
        return Err(MediaError::ImageTooLarge {
            width,
            height,
            max_pixels: bounds.max_pixels,
        });
    }
    Ok(())
}

fn finish_image(width: u32, height: u32, rgb: Vec<u8>) -> Result<DecodedImage, MediaError> {
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(RGB_BYTES_PER_PIXEL));
    if expected_len != Some(rgb.len()) {
        return Err(MediaError::Image {
            reason: format!(
                "the decoder produced {} bytes for {width} by {height} RGB pixels",
                rgb.len()
            ),
        });
    }
    Ok(DecodedImage { width, height, rgb })
}

/// The bytes the PNG decoder may allocate for an image inside the pixel
/// bound; a header that passes the bound never hits this, one that lies
/// about chunk sizes does.
fn png_allocation_limit(max_pixels: u64) -> usize {
    let limit = max_pixels
        .saturating_mul(PNG_BYTES_PER_PIXEL_ALLOWANCE)
        .saturating_add(PNG_FIXED_ALLOCATION_ALLOWANCE);
    usize::try_from(limit).unwrap_or(usize::MAX)
}

fn drop_alpha(rgba: &[u8]) -> Vec<u8> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .flat_map(|[red, green, blue, _alpha]| [*red, *green, *blue])
        .collect()
}

fn expand_gray(pixels: &[u8], bytes_per_pixel: usize) -> Vec<u8> {
    pixels
        .chunks_exact(bytes_per_pixel)
        .flat_map(|pixel| [pixel[0], pixel[0], pixel[0]])
        .collect()
}

fn png_error(error: png::DecodingError) -> MediaError {
    MediaError::Image {
        reason: format!("PNG: {error}"),
    }
}

fn jpeg_error(error: zune_jpeg::errors::DecodeErrors) -> MediaError {
    MediaError::Image {
        reason: format!("JPEG: {error}"),
    }
}
