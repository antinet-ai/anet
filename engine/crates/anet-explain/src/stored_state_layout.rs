//! The bytes of a sequence's state as the runtime writes them, read by the
//! tests that compare or change single cells (specs/0176, RDO-1).

use std::collections::BTreeMap;

/// Where a kind of layers keeps each cell's position and each cell of a
/// layer's keys or values, as offsets into the state.
#[derive(Default)]
pub(crate) struct CellTable {
    pub(crate) positions: Vec<usize>,
    /// The first cell's offset, and the bytes of a cell.
    pub(crate) rows: Vec<(usize, usize)>,
}

/// A sequence's state as the runtime writes it: the layers that attend to
/// the whole context, those that attend to a window, and the recurrent
/// state.
pub(crate) struct StateLayout {
    pub(crate) whole: CellTable,
    pub(crate) window: CellTable,
    pub(crate) recurrent_from: usize,
}

pub(crate) fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"))
}

fn cell_table(bytes: &[u8], offset: &mut usize) -> CellTable {
    const STREAMS: u32 = 1;
    const POSITION_BYTES: usize = 12;
    let mut table = CellTable::default();
    assert_eq!(u32_at(bytes, *offset), STREAMS);
    let cells = u32_at(bytes, *offset + 4) as usize;
    *offset += 8;
    if cells == 0 {
        return table;
    }
    for _ in 0..cells {
        assert_eq!(u32_at(bytes, *offset + 4), 1, "each cell names a sequence");
        table.positions.push(*offset);
        *offset += POSITION_BYTES;
    }
    assert_eq!(u32_at(bytes, *offset), 0, "the values are not transposed");
    let layers = u32_at(bytes, *offset + 4) as usize;
    // Then how the keys and the values are turned.
    *offset += 16;
    for _keys_or_values in 0..2 * layers {
        let row_bytes = bytes[*offset + 4..*offset + 12]
            .try_into()
            .expect("eight bytes");
        let row_bytes = u64::from_le_bytes(row_bytes) as usize;
        *offset += 12;
        table.rows.push((*offset, row_bytes));
        *offset += row_bytes * cells;
    }
    table
}

pub(crate) fn layout_of(bytes: &[u8]) -> StateLayout {
    const STATE_HEADER_BYTES: usize = 8;
    let mut offset = STATE_HEADER_BYTES;
    let whole = cell_table(bytes, &mut offset);
    let window = cell_table(bytes, &mut offset);
    StateLayout {
        whole,
        window,
        recurrent_from: offset,
    }
}

type Contents<'a> = BTreeMap<(usize, u32), Vec<&'a [u8]>>;

/// What each layer holds at each position, wherever its cell lies.
fn contents<'a>(bytes: &'a [u8], table: &CellTable) -> Contents<'a> {
    let mut contents: Contents<'a> = BTreeMap::new();
    for (row, (first, row_bytes)) in table.rows.iter().enumerate() {
        for (cell, position) in table.positions.iter().enumerate() {
            let from = first + cell * row_bytes;
            contents
                .entry((row, u32_at(bytes, *position)))
                .or_default()
                .push(&bytes[from..from + row_bytes]);
        }
    }
    contents
}

pub(crate) fn hold_the_same(one: &[u8], other: &[u8]) -> bool {
    let (one_layout, other_layout) = (layout_of(one), layout_of(other));
    contents(one, &one_layout.whole) == contents(other, &other_layout.whole)
        && contents(one, &one_layout.window) == contents(other, &other_layout.window)
        && one[one_layout.recurrent_from..] == other[other_layout.recurrent_from..]
}
