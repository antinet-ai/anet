//! Decodes the media a chat request carries (specs/0026, VIS-2): PNG and
//! JPEG into packed RGB8, WAV into f32 mono samples, and packed RGB8 resized to a model's frame
//! (specs/0096). Only Rust decoders
//! are used (`png`, `zune-jpeg`, `hound`), so the C parsers compiled into
//! The runtime's multimodal library are never given outside bytes. Every
//! decoder reads the header first and the stated size is checked against
//! the site's bounds before any pixel or sample is read, so a small file
//! that claims a huge image or a long clip is refused without the
//! allocation it asks for.

mod resize;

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
const PCM_16_BIT_FULL_SCALE: f32 = 32768.0;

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
    /// The rate the model's projector takes; `None` leaves the rate to the
    /// caller, who learns it from the loaded model.
    pub required_sample_rate: Option<u32>,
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
    #[error("The WAV clip could not be decoded: {reason}")]
    Wav { reason: String },
    #[error(
        "The WAV clip stores {bits}-bit {} samples; only 16-bit PCM and 32-bit float are supported",
        if *float { "float" } else { "integer" }
    )]
    UnsupportedWavEncoding { bits: u16, float: bool },
    #[error("The WAV clip has {channels} channels; only mono and stereo are supported")]
    UnsupportedChannels { channels: u16 },
    #[error("The WAV clip is sampled at {found} Hz but the model needs {required} Hz")]
    WrongSampleRate { found: u32, required: u32 },
    #[error("The WAV clip lasts {seconds} seconds, above the bound of {max_seconds} seconds")]
    AudioTooLong { seconds: f64, max_seconds: f64 },
    #[error("The image could not be resized: {reason}")]
    Resize { reason: String },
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

/// Decodes a WAV clip of 16-bit PCM or 32-bit float samples, mono or
/// stereo, into mono f32 samples. Stereo is downmixed by averaging the two
/// channels. The clip must already be at `required_sample_rate` when one is
/// given; nothing
/// is resampled. The encoding, channels, rate and duration are checked
/// from the header before any sample is read.
pub fn decode_wav(bytes: &[u8], bounds: &AudioBounds) -> Result<DecodedAudio, MediaError> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes)).map_err(wav_error)?;
    let spec = reader.spec();
    let is_float = spec.sample_format == hound::SampleFormat::Float;
    match (spec.bits_per_sample, is_float) {
        (16, false) | (32, true) => {}
        (bits, float) => return Err(MediaError::UnsupportedWavEncoding { bits, float }),
    }
    if spec.channels != 1 && spec.channels != 2 {
        return Err(MediaError::UnsupportedChannels {
            channels: spec.channels,
        });
    }
    if spec.sample_rate == 0 {
        return Err(MediaError::Wav {
            reason: "the header states a sample rate of 0 Hz".to_owned(),
        });
    }
    if let Some(required) = bounds.required_sample_rate
        && spec.sample_rate != required
    {
        return Err(MediaError::WrongSampleRate {
            found: spec.sample_rate,
            required,
        });
    }
    let frames = reader.duration();
    let seconds = f64::from(frames) / f64::from(spec.sample_rate);
    if seconds > bounds.max_seconds {
        return Err(MediaError::AudioTooLong {
            seconds,
            max_seconds: bounds.max_seconds,
        });
    }

    let interleaved: Vec<f32> = if is_float {
        reader
            .samples::<f32>()
            .map(|sample| sample.map_err(wav_error).and_then(check_float_sample))
            .collect::<Result<_, _>>()?
    } else {
        reader
            .samples::<i16>()
            .map(|sample| sample.map_err(wav_error).map(pcm_16_to_f32))
            .collect::<Result<_, _>>()?
    };
    let expected_len = (frames as usize).saturating_mul(usize::from(spec.channels));
    if interleaved.len() != expected_len {
        return Err(MediaError::Wav {
            reason: format!(
                "the header states {expected_len} samples but {} were read",
                interleaved.len()
            ),
        });
    }

    let samples = if spec.channels == 2 {
        downmix_stereo(&interleaved)
    } else {
        interleaved
    };
    Ok(DecodedAudio {
        sample_rate: spec.sample_rate,
        samples,
    })
}

fn pcm_16_to_f32(sample: i16) -> f32 {
    f32::from(sample) / PCM_16_BIT_FULL_SCALE
}

fn check_float_sample(sample: f32) -> Result<f32, MediaError> {
    if !(-1.0..=1.0).contains(&sample) {
        return Err(MediaError::Wav {
            reason: format!("a float sample is {sample}, outside [-1, 1]"),
        });
    }
    Ok(sample)
}

fn downmix_stereo(interleaved: &[f32]) -> Vec<f32> {
    interleaved
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[left, right]| (left + right) / 2.0)
        .collect()
}

fn wav_error(error: hound::Error) -> MediaError {
    MediaError::Wav {
        reason: format!("WAV: {error}"),
    }
}
