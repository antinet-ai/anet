//! One camera frame and the detector's view of it: decoded by the engine's
//! own Rust decoders, then letterboxed into the square input the detector
//! was exported for.

use anet_media::{DecodedImage, ImageBounds, decode_image};
use chrono::{DateTime, Utc};

/// The grey a letterboxed frame is padded with, the value the detector
/// was trained with.
const PADDING_VALUE: f32 = 114.0 / 255.0;

#[derive(Debug, Clone, PartialEq)]
pub struct CameraFrame {
    camera: String,
    frame_time: DateTime<Utc>,
    image: DecodedImage,
}

impl CameraFrame {
    /// Decodes a PNG or JPEG frame; the bound on pixels is checked against
    /// the header before any pixel is read.
    pub fn decode(
        camera: impl Into<String>,
        frame_time: DateTime<Utc>,
        encoded: &[u8],
        bounds: &ImageBounds,
    ) -> Result<Self, anet_media::MediaError> {
        Ok(Self {
            camera: camera.into(),
            frame_time,
            image: decode_image(encoded, bounds)?,
        })
    }

    pub fn camera(&self) -> &str {
        &self.camera
    }

    pub fn frame_time(&self) -> DateTime<Utc> {
        self.frame_time
    }

    pub fn width(&self) -> u32 {
        self.image.width
    }

    pub fn height(&self) -> u32 {
        self.image.height
    }

    /// The decision record's reference: the camera and the frame time in
    /// RFC 3339.
    pub fn reference(&self) -> String {
        format!("{}@{}", self.camera, self.frame_time.to_rfc3339())
    }

    /// The frame scaled to fit a `side` by `side` square with its aspect
    /// kept, centred on grey padding, as planar RGB in `[0, 1]` (NCHW with
    /// a batch of one). Scaling is nearest-neighbour: the detector's
    /// stride-8 first layer makes the difference from bilinear negligible
    /// and it keeps the cost to one read per output pixel.
    pub fn letterboxed(&self, side: usize) -> Vec<f32> {
        let geometry = Letterbox::new(self.image.width, self.image.height, side);
        let plane = side * side;
        let mut planar = vec![PADDING_VALUE; 3 * plane];
        let source_width = self.image.width as usize;
        let source_height = self.image.height as usize;
        for row in 0..geometry.scaled_height {
            let source_row = ((row as f64 + 0.5) / geometry.scale) as usize;
            let source_row = source_row.min(source_height - 1);
            for column in 0..geometry.scaled_width {
                let source_column = ((column as f64 + 0.5) / geometry.scale) as usize;
                let source_column = source_column.min(source_width - 1);
                let source = (source_row * source_width + source_column) * 3;
                let target = (row + geometry.pad_top) * side + column + geometry.pad_left;
                for channel in 0..3 {
                    planar[channel * plane + target] =
                        f32::from(self.image.rgb[source + channel]) / 255.0;
                }
            }
        }
        planar
    }
}

/// How a frame sits inside the detector's square: the scale applied and
/// the padding above and to the left. A box the detector reports in the
/// square maps back to the frame as `(x - pad_left) / scale`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Letterbox {
    pub scale: f64,
    pub scaled_width: usize,
    pub scaled_height: usize,
    pub pad_left: usize,
    pub pad_top: usize,
}

impl Letterbox {
    pub fn new(width: u32, height: u32, side: usize) -> Self {
        let scale = (side as f64 / f64::from(width)).min(side as f64 / f64::from(height));
        let scaled_width = ((f64::from(width) * scale).round() as usize).clamp(1, side);
        let scaled_height = ((f64::from(height) * scale).round() as usize).clamp(1, side);
        Self {
            scale,
            scaled_width,
            scaled_height,
            pad_left: (side - scaled_width) / 2,
            pad_top: (side - scaled_height) / 2,
        }
    }
}

#[cfg(test)]
pub(crate) fn test_frame(width: u32, height: u32, rgb: Vec<u8>) -> CameraFrame {
    use chrono::TimeZone;
    CameraFrame {
        camera: "door".to_string(),
        frame_time: Utc.with_ymd_and_hms(2026, 11, 18, 12, 0, 0).unwrap(),
        image: DecodedImage { width, height, rgb },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(width: u32, height: u32, rgb: Vec<u8>) -> CameraFrame {
        test_frame(width, height, rgb)
    }

    #[test]
    fn a_wide_frame_is_padded_above_and_below() {
        let geometry = Letterbox::new(1280, 720, 640);
        assert_eq!(geometry.scaled_width, 640);
        assert_eq!(geometry.scaled_height, 360);
        assert_eq!(geometry.pad_left, 0);
        assert_eq!(geometry.pad_top, 140);
    }

    #[test]
    fn pixels_land_in_their_planes_and_padding_stays_grey() {
        // A 2x1 frame: red then blue, into a 4x4 square: scale 2, rows 1..3.
        let image = frame(2, 1, vec![255, 0, 0, 0, 0, 255]);
        let planar = image.letterboxed(4);
        let plane = 16;
        assert_eq!(planar[0], PADDING_VALUE);
        let red_pixel = 4;
        let blue_pixel = 4 + 3;
        assert_eq!(planar[red_pixel], 1.0);
        assert_eq!(planar[2 * plane + red_pixel], 0.0);
        assert_eq!(planar[2 * plane + blue_pixel], 1.0);
        assert_eq!(planar[blue_pixel], 0.0);
        assert_eq!(planar[3 * 4], PADDING_VALUE);
    }

    #[test]
    fn the_reference_names_the_camera_and_time() {
        let image = frame(1, 1, vec![0, 0, 0]);
        assert_eq!(image.reference(), "door@2026-11-18T12:00:00+00:00");
    }
}
