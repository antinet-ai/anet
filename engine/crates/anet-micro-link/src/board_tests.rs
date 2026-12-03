//! specs/0133: the decision firmware's information record version 5, upload chunks sized to the
//! board, and ST-LINK boards found by their USB IDs.

use super::tests::{ScriptedDevice, load_payload, usb_port};
use super::*;

/// A decision information record of `version` with `largest_chunk`, and for version 5 a 4 KiB
/// payload, a 48 KiB arena and the operator list `stm32f401-decisions`.
pub(crate) fn decision_info(version: u16, largest_chunk: u32) -> Vec<u8> {
    let mut bytes = version.to_le_bytes().to_vec();
    for name in ["stm32f401-nucleo", "cmsis_nn", "link firmware"] {
        bytes.push(name.len() as u8);
        bytes.extend_from_slice(name.as_bytes());
    }
    bytes.extend(8u32.to_le_bytes());
    bytes.extend([1, 0xFF, 0]);
    for _ in 0..2 {
        bytes.extend([0, 0]);
        bytes.extend(0u32.to_le_bytes());
        bytes.extend([0; 32]);
    }
    bytes.extend((48 * 1024u32).to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(largest_chunk.to_le_bytes());
    bytes.extend([0x22; 32]);
    if version == 5 {
        bytes.extend(4100u32.to_le_bytes());
        bytes.extend((48 * 1024u32).to_le_bytes());
        let list = "stm32f401-decisions";
        bytes.push(list.len() as u8);
        bytes.extend_from_slice(list.as_bytes());
        bytes.extend([0x33; 32]);
    }
    bytes
}

#[test]
fn version_five_adds_the_frames_arena_and_operator_list() {
    let info = records::decode_info(&decision_info(5, 4096)).expect("version 5");
    assert_eq!(info.largest_chunk, 4096);
    assert!(info.reset_by_watchdog);
    let operators = info.operators.expect("version 5 names its operators");
    assert_eq!(operators.largest_payload, 4100);
    assert_eq!(operators.arena_bytes, 48 * 1024);
    assert_eq!(operators.list, "stm32f401-decisions");
    assert_eq!(operators.list_sha256, "33".repeat(32));
}

#[test]
fn version_one_still_reads_without_operators() {
    let info = records::decode_info(&decision_info(1, 36 * 1024 - 4)).expect("version 1");
    assert_eq!(info.operators, None);
    assert!(records::decode_info(&decision_info(6, 4096)).is_err());
    let mut longer = decision_info(5, 4096);
    longer.push(0);
    assert!(records::decode_info(&longer).is_err());
}

#[test]
fn an_upload_takes_the_chunk_size_the_board_reports() {
    let model = vec![5u8; 10 * 1024];
    let device = ScriptedDevice::new(vec![
        (
            RequestType::Info as u8 | ANSWER_BIT,
            None,
            decision_info(5, 4096),
        ),
        (RequestType::PutBegin as u8 | ANSWER_BIT, None, vec![1]),
        (RequestType::PutChunk as u8 | ANSWER_BIT, None, vec![0; 4]),
        (RequestType::PutChunk as u8 | ANSWER_BIT, None, vec![0; 4]),
        (RequestType::PutChunk as u8 | ANSWER_BIT, None, vec![0; 4]),
        (RequestType::PutEnd as u8 | ANSWER_BIT, None, load_payload()),
    ]);
    let mut link = Link::new(device);
    link.put(&model, &[9u8; 64], ModelKind::Runtime)
        .expect("upload");
    let mut parser = Parser::default();
    let chunks: Vec<(u32, usize)> = link
        .transport
        .written
        .iter()
        .filter_map(|byte| match parser.push(*byte) {
            Some(Parsed::Frame(frame)) if frame.frame_type == RequestType::PutChunk as u8 => {
                let offset = u32::from_le_bytes([
                    frame.payload[0],
                    frame.payload[1],
                    frame.payload[2],
                    frame.payload[3],
                ]);
                Some((offset, frame.payload.len() - 4))
            }
            _ => None,
        })
        .collect();
    assert_eq!(chunks, vec![(0, 4096), (4096, 4096), (8192, 2048)]);
}

#[test]
fn a_board_reporting_no_chunk_is_refused_before_an_upload() {
    let device = ScriptedDevice::new(vec![(
        RequestType::Info as u8 | ANSWER_BIT,
        None,
        decision_info(5, 0),
    )]);
    let mut link = Link::new(device);
    assert!(matches!(
        link.put(&[1, 2, 3], &[9u8; 64], ModelKind::Runtime),
        Err(LinkError::Record(_))
    ));
}

#[test]
fn st_link_boards_are_found_and_counted_with_esp32s3_boards() {
    let nucleo = || usb_port("/dev/cu.usbmodem1103", 0x0483, 0x374B);
    assert_eq!(
        pick_board(vec![
            nucleo(),
            usb_port("/dev/tty.usbmodem1103", 0x0483, 0x374B)
        ])
        .expect("one board"),
        "/dev/cu.usbmodem1103"
    );
    for product in [0x374E, 0x374F, 0x3753, 0x3754] {
        assert!(pick_board(vec![usb_port("/dev/cu.usbmodem9", 0x0483, product)]).is_ok());
    }
    // An ST device that is not an ST-LINK serial port is not a board.
    assert!(matches!(
        pick_board(vec![usb_port("/dev/cu.usbmodem7", 0x0483, 0x5740)]),
        Err(LinkError::NoBoard)
    ));
    assert!(matches!(
        pick_board(vec![
            nucleo(),
            usb_port("/dev/cu.usbmodem101", 0x303A, 0x1001)
        ]),
        Err(LinkError::SeveralBoards(_))
    ));
}
