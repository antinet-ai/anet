//! The text that a file's bytes hold: UTF-8, or UTF-16 that begins with a byte order mark
//! (specs/0200, FIL-6). No other encoding is read, since which one a file uses can only be
//! guessed.

const UTF16_LITTLE_ENDIAN_MARK: [u8; 2] = [0xFF, 0xFE];
const UTF16_BIG_ENDIAN_MARK: [u8; 2] = [0xFE, 0xFF];
const UTF16_MARK_BYTES: usize = 2;
const UTF16_UNIT_BYTES: usize = 2;
const BYTE_ORDER_MARK: char = '\u{feff}';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Utf16ByteOrder {
    LittleEndian,
    BigEndian,
}

/// The whole text of `bytes` without its byte order mark, or `None` where
/// they are not text this crate reads.
pub(crate) fn text_of(bytes: Vec<u8>) -> Option<String> {
    if let Some(byte_order) = utf16_byte_order(&bytes) {
        return utf16_text_of(&bytes, byte_order);
    }
    if bytes.contains(&0) {
        return None;
    }
    let text = String::from_utf8(bytes).ok()?;
    Some(without_mark(&text).to_string())
}

/// Whether `start`, the first bytes of a file, begins as text does. The last
/// character may be cut, since the file can go on.
pub(crate) fn starts_as_text(start: &[u8]) -> bool {
    if let Some(byte_order) = utf16_byte_order(start) {
        return utf16_units(&start[UTF16_MARK_BYTES..], byte_order)
            .is_some_and(|units| starts_as_utf16_text(&units));
    }
    let is_cut_character = |error: std::str::Utf8Error| error.error_len().is_none();
    !start.contains(&0) && std::str::from_utf8(start).map_or_else(is_cut_character, |_| true)
}

/// Whether `bytes` are UTF-16 text with a mark, which is read and never
/// changed.
pub(crate) fn is_utf16_text(bytes: &[u8]) -> bool {
    utf16_byte_order(bytes).is_some_and(|byte_order| utf16_text_of(bytes, byte_order).is_some())
}

/// The text of UTF-16 `bytes` after their mark, or `None` where they are
/// broken or hold the zero character.
fn utf16_text_of(bytes: &[u8], byte_order: Utf16ByteOrder) -> Option<String> {
    let units = utf16_units(&bytes[UTF16_MARK_BYTES..], byte_order)?;
    let text = String::from_utf16(&units).ok()?;
    (!text.contains('\0')).then_some(text)
}

pub(crate) fn without_mark(text: &str) -> &str {
    text.strip_prefix(BYTE_ORDER_MARK).unwrap_or(text)
}

fn utf16_byte_order(bytes: &[u8]) -> Option<Utf16ByteOrder> {
    if bytes.starts_with(&UTF16_LITTLE_ENDIAN_MARK) {
        Some(Utf16ByteOrder::LittleEndian)
    } else if bytes.starts_with(&UTF16_BIG_ENDIAN_MARK) {
        Some(Utf16ByteOrder::BigEndian)
    } else {
        None
    }
}

/// The 16-bit units of `bytes`, or `None` where a byte is left over.
fn utf16_units(bytes: &[u8], byte_order: Utf16ByteOrder) -> Option<Vec<u16>> {
    let (pairs, left_over) = bytes.as_chunks::<UTF16_UNIT_BYTES>();
    if !left_over.is_empty() {
        return None;
    }
    let unit_of = |pair: &[u8; UTF16_UNIT_BYTES]| match byte_order {
        Utf16ByteOrder::LittleEndian => u16::from_le_bytes(*pair),
        Utf16ByteOrder::BigEndian => u16::from_be_bytes(*pair),
    };
    Some(pairs.iter().map(unit_of).collect())
}

/// Whether every unit is part of a character other than the zero character.
/// The first half of a pair may stand alone at the very end. A UTF-32 text
/// with a little-endian mark begins like UTF-16 and is refused here by the
/// zero units that follow its mark.
fn starts_as_utf16_text(units: &[u16]) -> bool {
    let mut characters = char::decode_utf16(units.iter().copied()).peekable();
    while let Some(character) = characters.next() {
        let is_last = characters.peek().is_none();
        match character {
            Ok('\0') => return false,
            Ok(_) => {}
            Err(unpaired) => {
                let is_cut_pair = is_last && unpaired.unpaired_surrogate() < 0xDC00;
                if !is_cut_pair {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utf16(text: &str, byte_order: Utf16ByteOrder, with_mark: bool) -> Vec<u8> {
        let marked = if with_mark {
            format!("{BYTE_ORDER_MARK}{text}")
        } else {
            text.to_string()
        };
        marked
            .encode_utf16()
            .flat_map(|unit| match byte_order {
                Utf16ByteOrder::LittleEndian => unit.to_le_bytes(),
                Utf16ByteOrder::BigEndian => unit.to_be_bytes(),
            })
            .collect()
    }

    #[test]
    fn utf8_is_read_without_its_mark() {
        assert_eq!(text_of(b"rent 900".to_vec()).unwrap(), "rent 900");
        assert_eq!(
            text_of("\u{feff}kira ışık".as_bytes().to_vec()).unwrap(),
            "kira ışık"
        );
        assert!(starts_as_text("kira ışık".as_bytes()));
    }

    #[test]
    fn utf16_with_a_mark_is_read_in_both_byte_orders() {
        let text = "Kira: 900 ₺\r\nİstanbul 😀\r\n";
        for byte_order in [Utf16ByteOrder::LittleEndian, Utf16ByteOrder::BigEndian] {
            let bytes = utf16(text, byte_order, true);
            assert!(starts_as_text(&bytes), "{byte_order:?}");
            assert!(is_utf16_text(&bytes), "{byte_order:?}");
            assert_eq!(text_of(bytes).unwrap(), text, "{byte_order:?}");
        }
    }

    #[test]
    fn utf16_without_a_mark_is_not_read() {
        for byte_order in [Utf16ByteOrder::LittleEndian, Utf16ByteOrder::BigEndian] {
            let bytes = utf16("rent", byte_order, false);
            assert!(!starts_as_text(&bytes), "{byte_order:?}");
            assert!(!is_utf16_text(&bytes), "{byte_order:?}");
            assert_eq!(text_of(bytes), None, "{byte_order:?}");
        }
    }

    #[test]
    fn utf32_and_an_old_code_page_are_not_read() {
        let utf32: Vec<u8> = [0xFF, 0xFE, 0, 0, b'r', 0, 0, 0].to_vec();
        assert!(!starts_as_text(&utf32));
        assert_eq!(text_of(utf32), None);
        // "ışık" in the Turkish code page, where it is four single bytes.
        let turkish_code_page = vec![0xFD, 0xFE, 0xFD, b'k'];
        assert!(!starts_as_text(&turkish_code_page));
        assert_eq!(text_of(turkish_code_page), None);
    }

    #[test]
    fn broken_utf16_is_not_read() {
        let mut odd = utf16("rent", Utf16ByteOrder::LittleEndian, true);
        odd.push(b'x');
        assert!(!starts_as_text(&odd));
        assert_eq!(text_of(odd), None);

        let second_half_alone = [0xFF, 0xFE, 0x00, 0xDC, b'a', 0];
        assert!(!starts_as_text(&second_half_alone));
        assert_eq!(text_of(second_half_alone.to_vec()), None);

        let with_a_zero_character = utf16("a\0b", Utf16ByteOrder::BigEndian, true);
        assert!(!starts_as_text(&with_a_zero_character));
        assert_eq!(text_of(with_a_zero_character), None);
    }

    #[test]
    fn a_start_may_end_inside_a_character() {
        let cut_utf8 = &"ışık".as_bytes()[..1];
        assert!(starts_as_text(cut_utf8));

        let whole = utf16("a😀", Utf16ByteOrder::LittleEndian, true);
        let cut_utf16 = &whole[..whole.len() - UTF16_UNIT_BYTES];
        assert!(starts_as_text(cut_utf16));
        // The whole file must not end like that.
        assert_eq!(text_of(cut_utf16.to_vec()), None);
    }
}
