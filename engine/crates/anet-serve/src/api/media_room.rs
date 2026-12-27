//! The memory that the unpacked images and clips of all requests may take
//! together (specs/0182, RFW-10). They stand outside the engine's budget,
//! and a small file unpacks to a large one.

use super::types::ApiMessage;
use crate::errors::ServeError;
use anet_trust::ServeSettings;
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const MOST_MEBIBYTES: u32 = 256;
const RGB_BYTES: u64 = 3;
const SAMPLE_BYTES: u64 = 4;
/// Every clip is counted at the rate a compressed one unpacks to.
const SAMPLES_PER_SECOND: u64 = 48_000;
/// The images of a request together, as a multiple of one image's bound.
const LARGEST_IMAGES_PER_REQUEST: u64 = 2;

pub(super) fn most_pixels_per_request(settings: &ServeSettings) -> u64 {
    settings
        .max_image_pixels
        .saturating_mul(LARGEST_IMAGES_PER_REQUEST)
}

pub(super) fn most_samples_per_request(settings: &ServeSettings) -> u64 {
    u64::from(settings.max_audio_seconds) * SAMPLES_PER_SECOND
}

pub(super) fn most_clip_bytes(settings: &ServeSettings) -> u64 {
    most_samples_per_request(settings).saturating_mul(SAMPLE_BYTES)
}

/// The most the media of `messages` can unpack to; `None` for a request
/// without any.
pub(super) fn most_media_bytes(messages: &[ApiMessage], settings: &ServeSettings) -> Option<u64> {
    let (mut images, mut clips) = (false, false);
    let parts = messages
        .iter()
        .filter_map(|message| message.content.as_array())
        .flatten();
    for part in parts {
        match part["type"].as_str() {
            Some("image_url") => images = true,
            Some("input_audio") => clips = true,
            _ => {}
        }
    }
    let image_bytes = most_pixels_per_request(settings).saturating_mul(RGB_BYTES);
    let clip_bytes = most_clip_bytes(settings);
    match (images, clips) {
        (false, false) => None,
        (true, false) => Some(image_bytes),
        (false, true) => Some(clip_bytes),
        (true, true) => Some(image_bytes.saturating_add(clip_bytes)),
    }
}

/// Held until the request with the media has been answered.
pub(super) struct HeldMedia {
    _room: OwnedSemaphorePermit,
}

#[derive(Clone)]
pub(super) struct MediaRoom {
    room: Arc<Semaphore>,
    turn: Arc<Semaphore>,
}

impl Default for MediaRoom {
    fn default() -> Self {
        Self {
            room: Arc::new(Semaphore::new(MOST_MEBIBYTES as usize)),
            turn: Arc::new(Semaphore::new(1)),
        }
    }
}

impl MediaRoom {
    /// Runs `unpack` on a blocking thread once there is room for
    /// `most_bytes` and no other request unpacks. `unpack` answers with
    /// what it unpacked to, and the rest of the room is given back. A caller
    /// that leaves meanwhile keeps the room until the unpacking has ended.
    pub(super) async fn unpack<T: Send + 'static>(
        &self,
        most_bytes: u64,
        unpack: impl FnOnce() -> Result<(T, u64), ServeError> + Send + 'static,
    ) -> Result<(T, HeldMedia), ServeError> {
        let turn = acquire(&self.turn, 1).await?;
        let mut room = acquire(&self.room, mebibytes(most_bytes)).await?;
        tokio::task::spawn_blocking(move || {
            let _turn = turn;
            let (unpacked, held_bytes) = unpack()?;
            let held = mebibytes(held_bytes) as usize;
            drop(room.split(room.num_permits().saturating_sub(held)));
            Ok((unpacked, HeldMedia { _room: room }))
        })
        .await
        .map_err(|error| ServeError::Engine(format!("the unpacking of media failed: {error}")))?
    }
}

/// A site may allow one request more than the room for all; it then has the
/// room to itself.
fn mebibytes(bytes: u64) -> u32 {
    u32::try_from(bytes.div_ceil(1 << 20))
        .unwrap_or(MOST_MEBIBYTES)
        .clamp(1, MOST_MEBIBYTES)
}

async fn acquire(
    semaphore: &Arc<Semaphore>,
    count: u32,
) -> Result<OwnedSemaphorePermit, ServeError> {
    Arc::clone(semaphore)
        .acquire_many_owned(count)
        .await
        .map_err(|error| ServeError::Engine(format!("the room for media is closed: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn free(room: &MediaRoom) -> usize {
        room.room.available_permits()
    }

    #[tokio::test]
    async fn a_request_keeps_what_its_media_take_and_gives_it_back() {
        let room = MediaRoom::default();
        let (unpacked, held) = room.unpack(200 * MIB, || Ok((7, 3 * MIB))).await.unwrap();
        assert_eq!(unpacked, 7);
        assert_eq!(free(&room), 253);
        drop(held);
        assert_eq!(free(&room), 256);
    }

    #[tokio::test]
    async fn a_refused_medium_leaves_the_room_as_it_was() {
        let room = MediaRoom::default();
        let refused = room
            .unpack::<()>(200 * MIB, || Err(ServeError::Malformed(String::new())))
            .await;
        assert!(refused.is_err());
        assert_eq!(free(&room), 256);
    }

    #[tokio::test]
    async fn a_request_waits_for_room_and_one_above_the_bound_is_served_alone() {
        let room = MediaRoom::default();
        let ((), first) = room
            .unpack(200 * MIB, || Ok(((), 100 * MIB)))
            .await
            .unwrap();
        let waiting = tokio::spawn({
            let room = room.clone();
            async move { room.unpack(1024 * MIB, || Ok(((), MIB))).await.map(|_| ()) }
        });
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());
        drop(first);
        waiting.await.unwrap().unwrap();
        assert_eq!(free(&room), 256);
    }
}
