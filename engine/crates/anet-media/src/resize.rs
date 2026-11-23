//! Resizing packed RGB8 pixels to the frame a model was compiled for (specs/0096 CVL-3), with
//! bilinear filtering on pixel centres, as image libraries resize for vision models.

use crate::{DecodedImage, MediaError};

const CHANNELS: usize = 3;

/// The source position of a target pixel's centre along one axis, and the two source pixels and
/// the weight of the second, clamped at the edges.
fn sample_points(target: u32, source: u32) -> Vec<(usize, usize, f32)> {
    let scale = source as f32 / target as f32;
    let last = source as usize - 1;
    (0..target)
        .map(|index| {
            let centre = ((index as f32 + 0.5) * scale - 0.5).max(0.0);
            let low = (centre.floor() as usize).min(last);
            let high = (low + 1).min(last);
            (low, high, centre - low as f32)
        })
        .collect()
}

/// `image` resized to `width` by `height` pixels.
pub fn resize_rgb(
    image: &DecodedImage,
    width: u32,
    height: u32,
) -> Result<DecodedImage, MediaError> {
    let expected = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|pixels| pixels.checked_mul(CHANNELS));
    if image.width == 0 || image.height == 0 || expected != Some(image.rgb.len()) {
        return Err(MediaError::Resize {
            reason: format!(
                "an image of {}x{} pixels holds {} bytes",
                image.width,
                image.height,
                image.rgb.len()
            ),
        });
    }
    if width == 0 || height == 0 {
        return Err(MediaError::Resize {
            reason: format!("the target {width}x{height} has no pixels"),
        });
    }
    let columns = sample_points(width, image.width);
    let rows = sample_points(height, image.height);
    let source_row = image.width as usize * CHANNELS;
    let mut rgb = Vec::with_capacity(width as usize * height as usize * CHANNELS);
    for &(top, bottom, down) in &rows {
        for &(left, right, across) in &columns {
            for channel in 0..CHANNELS {
                let at = |row: usize, column: usize| {
                    f32::from(image.rgb[row * source_row + column * CHANNELS + channel])
                };
                let upper = at(top, left) + (at(top, right) - at(top, left)) * across;
                let lower = at(bottom, left) + (at(bottom, right) - at(bottom, left)) * across;
                let value = upper + (lower - upper) * down;
                rgb.push(value.round().clamp(0.0, 255.0) as u8);
            }
        }
    }
    Ok(DecodedImage { width, height, rgb })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 3]) -> DecodedImage {
        let mut rgb = Vec::new();
        for y in 0..height {
            for x in 0..width {
                rgb.extend_from_slice(&pixel(x, y));
            }
        }
        DecodedImage { width, height, rgb }
    }

    #[test]
    fn a_uniform_image_stays_uniform_at_any_size() {
        let grey = image(640, 480, |_, _| [90, 120, 200]);
        for (width, height) in [(336, 336), (448, 448), (1, 1), (1000, 700)] {
            let resized = resize_rgb(&grey, width, height).unwrap();
            assert_eq!((resized.width, resized.height), (width, height));
            assert_eq!(resized.rgb.len(), width as usize * height as usize * 3);
            assert!(resized.rgb.chunks(3).all(|pixel| pixel == [90, 120, 200]));
        }
    }

    #[test]
    fn corners_keep_their_colours_and_halving_averages() {
        let quadrants = image(4, 4, |x, y| match (x < 2, y < 2) {
            (true, true) => [255, 0, 0],
            (false, true) => [0, 255, 0],
            (true, false) => [0, 0, 255],
            (false, false) => [255, 255, 255],
        });
        let half = resize_rgb(&quadrants, 2, 2).unwrap();
        assert_eq!(half.rgb, [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
        let stripes = image(2, 1, |x, _| if x == 0 { [0, 0, 0] } else { [200, 100, 50] });
        assert_eq!(resize_rgb(&stripes, 1, 1).unwrap().rgb, [100, 50, 25]);
    }

    #[test]
    fn a_short_buffer_or_an_empty_target_is_refused() {
        let short = DecodedImage {
            width: 4,
            height: 4,
            rgb: vec![0; 10],
        };
        assert!(resize_rgb(&short, 2, 2).is_err());
        let fine = image(2, 2, |_, _| [1, 2, 3]);
        assert!(resize_rgb(&fine, 0, 2).is_err());
    }
}
