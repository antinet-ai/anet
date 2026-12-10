//! specs/0144 LCF-14: a reply the engine gives up on is stopped and drained, and an error frame
//! that answers another request is refused.

use super::tests::{ScriptedDevice, chat_part, chat_prompt, chat_record, error_payload};
use super::*;

fn stops_written(link: &Link<ScriptedDevice>) -> usize {
    link.transport
        .written
        .iter()
        .filter(|byte| **byte == 0x03)
        .count()
}

fn reset_answer() -> (u8, Option<u32>, Vec<u8>) {
    (
        RequestType::ChatReset as u8 | ANSWER_BIT,
        None,
        12u32.to_le_bytes().to_vec(),
    )
}

/// A part of no known kind ends the engine's reading after one part; the board's next part and
/// its record are still on the way when the engine gives up.
fn reply_given_up_after_one_part() -> Vec<(u8, Option<u32>, Vec<u8>)> {
    vec![
        chat_prompt(),
        chat_part("Once"),
        (RequestType::Chat as u8 | ANSWER_BIT, None, vec![9]),
        chat_part(" upon"),
        chat_record(3),
    ]
}

#[test]
fn a_reply_given_up_on_is_stopped_and_its_rest_is_dropped() {
    let device =
        ScriptedDevice::streaming(vec![reply_given_up_after_one_part(), vec![reset_answer()]]);
    let mut link = Link::new(device);
    assert!(matches!(
        link.chat(b"A story", |_| {}, |_| {}, || false),
        Err(LinkError::Record("an answer part of an unknown kind"))
    ));
    assert_eq!(stops_written(&link), 1);
    assert_eq!(link.abandoned_reply, Some(1));
    assert_eq!(link.chat_reset().expect("the reset is answered"), 12);
    assert_eq!(link.abandoned_reply, None);
    assert_eq!(link.sequence, 2);
}

#[test]
fn the_boards_error_for_a_reply_given_up_on_does_not_answer_the_next_request() {
    let mut abandoned = reply_given_up_after_one_part();
    abandoned.truncate(3);
    abandoned.push((ERROR_TYPE, None, error_payload(10, 2)));
    let device = ScriptedDevice::streaming(vec![abandoned, vec![reset_answer()]]);
    let mut link = Link::new(device);
    assert!(link.chat(b"A story", |_| {}, |_| {}, || false).is_err());
    assert_eq!(link.chat_reset().expect("the reset is answered"), 12);
}

#[test]
fn an_error_frame_of_another_request_is_refused() {
    let device = ScriptedDevice::new(vec![(ERROR_TYPE, Some(7), error_payload(4, 8))]);
    let mut link = Link::new(device);
    match link.rollback() {
        Err(LinkError::ErrorOfAnotherRequest {
            expected: 1,
            found: 7,
            error,
        }) => assert_eq!(error.code, 4),
        other => panic!("expected the error to be refused, got {other:?}"),
    }
    let device = ScriptedDevice::streaming(vec![vec![
        chat_prompt(),
        (ERROR_TYPE, Some(0), error_payload(9, 1)),
    ]]);
    let mut link = Link::new(device);
    assert!(matches!(
        link.chat(b"Hi", |_| {}, |_| {}, || false),
        Err(LinkError::ErrorOfAnotherRequest { found: 0, .. })
    ));
    assert_eq!(stops_written(&link), 1);
}
