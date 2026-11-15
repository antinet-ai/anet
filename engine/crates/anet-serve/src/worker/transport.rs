//! The private channel, from `anet-worker-channel` (specs/0047, TSV-13).

#[cfg(unix)]
pub(crate) use anet_worker_channel::transport::service_channel;
#[cfg(windows)]
pub(crate) use anet_worker_channel::transport::service_channel_from_pipes;
pub(crate) use anet_worker_channel::transport::{
    ChannelReader, ChannelWriter, ReceivedDescriptor, SentDescriptor, inherited_channel,
};
