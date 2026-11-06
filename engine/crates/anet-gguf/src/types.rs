//! anet's tensor types with their block sizes, transcribed from the pinned
//! The runtime copy (`anet/include/anet.h` for the numbering,
//! `anet/src/anet-common.h` for the block layouts). A row of a tensor takes
//! `type_size × ne0 / block_size` bytes, which is what `anet_row_size`
//! returns, and `anet_nbytes` of a contiguous tensor is that times the
//! other dimensions (specs/0022, MEM-2).

use crate::GgufError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
    Nvfp4,
    Q1_0,
    Q2_0,
}

/// Every type anet can read from a file, in anet's numbering. The gaps are
/// the ids anet removed (4, 5, 31 to 33 and 36 to 38), which a file may
/// still name and which the reader refuses, as the runtime does.
pub const ALL_TYPES: [TensorType; 35] = [
    TensorType::F32,
    TensorType::F16,
    TensorType::Q4_0,
    TensorType::Q4_1,
    TensorType::Q5_0,
    TensorType::Q5_1,
    TensorType::Q8_0,
    TensorType::Q8_1,
    TensorType::Q2K,
    TensorType::Q3K,
    TensorType::Q4K,
    TensorType::Q5K,
    TensorType::Q6K,
    TensorType::Q8K,
    TensorType::Iq2Xxs,
    TensorType::Iq2Xs,
    TensorType::Iq3Xxs,
    TensorType::Iq1S,
    TensorType::Iq4Nl,
    TensorType::Iq3S,
    TensorType::Iq2S,
    TensorType::Iq4Xs,
    TensorType::I8,
    TensorType::I16,
    TensorType::I32,
    TensorType::I64,
    TensorType::F64,
    TensorType::Iq1M,
    TensorType::Bf16,
    TensorType::Tq1_0,
    TensorType::Tq2_0,
    TensorType::Mxfp4,
    TensorType::Nvfp4,
    TensorType::Q1_0,
    TensorType::Q2_0,
];

impl TensorType {
    pub fn from_id(id: u32) -> Option<TensorType> {
        let kind = match id {
            0 => TensorType::F32,
            1 => TensorType::F16,
            2 => TensorType::Q4_0,
            3 => TensorType::Q4_1,
            6 => TensorType::Q5_0,
            7 => TensorType::Q5_1,
            8 => TensorType::Q8_0,
            9 => TensorType::Q8_1,
            10 => TensorType::Q2K,
            11 => TensorType::Q3K,
            12 => TensorType::Q4K,
            13 => TensorType::Q5K,
            14 => TensorType::Q6K,
            15 => TensorType::Q8K,
            16 => TensorType::Iq2Xxs,
            17 => TensorType::Iq2Xs,
            18 => TensorType::Iq3Xxs,
            19 => TensorType::Iq1S,
            20 => TensorType::Iq4Nl,
            21 => TensorType::Iq3S,
            22 => TensorType::Iq2S,
            23 => TensorType::Iq4Xs,
            24 => TensorType::I8,
            25 => TensorType::I16,
            26 => TensorType::I32,
            27 => TensorType::I64,
            28 => TensorType::F64,
            29 => TensorType::Iq1M,
            30 => TensorType::Bf16,
            34 => TensorType::Tq1_0,
            35 => TensorType::Tq2_0,
            39 => TensorType::Mxfp4,
            40 => TensorType::Nvfp4,
            41 => TensorType::Q1_0,
            42 => TensorType::Q2_0,
            _ => return None,
        };
        Some(kind)
    }

    pub fn id(self) -> u32 {
        match self {
            TensorType::F32 => 0,
            TensorType::F16 => 1,
            TensorType::Q4_0 => 2,
            TensorType::Q4_1 => 3,
            TensorType::Q5_0 => 6,
            TensorType::Q5_1 => 7,
            TensorType::Q8_0 => 8,
            TensorType::Q8_1 => 9,
            TensorType::Q2K => 10,
            TensorType::Q3K => 11,
            TensorType::Q4K => 12,
            TensorType::Q5K => 13,
            TensorType::Q6K => 14,
            TensorType::Q8K => 15,
            TensorType::Iq2Xxs => 16,
            TensorType::Iq2Xs => 17,
            TensorType::Iq3Xxs => 18,
            TensorType::Iq1S => 19,
            TensorType::Iq4Nl => 20,
            TensorType::Iq3S => 21,
            TensorType::Iq2S => 22,
            TensorType::Iq4Xs => 23,
            TensorType::I8 => 24,
            TensorType::I16 => 25,
            TensorType::I32 => 26,
            TensorType::I64 => 27,
            TensorType::F64 => 28,
            TensorType::Iq1M => 29,
            TensorType::Bf16 => 30,
            TensorType::Tq1_0 => 34,
            TensorType::Tq2_0 => 35,
            TensorType::Mxfp4 => 39,
            TensorType::Nvfp4 => 40,
            TensorType::Q1_0 => 41,
            TensorType::Q2_0 => 42,
        }
    }

    /// anet's name for the type, as its log lines print it.
    pub fn name(self) -> &'static str {
        match self {
            TensorType::F32 => "f32",
            TensorType::F16 => "f16",
            TensorType::Q4_0 => "q4_0",
            TensorType::Q4_1 => "q4_1",
            TensorType::Q5_0 => "q5_0",
            TensorType::Q5_1 => "q5_1",
            TensorType::Q8_0 => "q8_0",
            TensorType::Q8_1 => "q8_1",
            TensorType::Q2K => "q2_K",
            TensorType::Q3K => "q3_K",
            TensorType::Q4K => "q4_K",
            TensorType::Q5K => "q5_K",
            TensorType::Q6K => "q6_K",
            TensorType::Q8K => "q8_K",
            TensorType::Iq2Xxs => "iq2_xxs",
            TensorType::Iq2Xs => "iq2_xs",
            TensorType::Iq3Xxs => "iq3_xxs",
            TensorType::Iq1S => "iq1_s",
            TensorType::Iq4Nl => "iq4_nl",
            TensorType::Iq3S => "iq3_s",
            TensorType::Iq2S => "iq2_s",
            TensorType::Iq4Xs => "iq4_xs",
            TensorType::I8 => "i8",
            TensorType::I16 => "i16",
            TensorType::I32 => "i32",
            TensorType::I64 => "i64",
            TensorType::F64 => "f64",
            TensorType::Iq1M => "iq1_m",
            TensorType::Bf16 => "bf16",
            TensorType::Tq1_0 => "tq1_0",
            TensorType::Tq2_0 => "tq2_0",
            TensorType::Mxfp4 => "mxfp4",
            TensorType::Nvfp4 => "nvfp4",
            TensorType::Q1_0 => "q1_0",
            TensorType::Q2_0 => "q2_0",
        }
    }

    /// Values per block (`blck_size`) and bytes per block (`type_size`).
    pub fn block(self) -> (u64, u64) {
        match self {
            TensorType::F32 => (1, 4),
            TensorType::F16 => (1, 2),
            TensorType::Q4_0 => (32, 18),
            TensorType::Q4_1 => (32, 20),
            TensorType::Q5_0 => (32, 22),
            TensorType::Q5_1 => (32, 24),
            TensorType::Q8_0 => (32, 34),
            TensorType::Q8_1 => (32, 36),
            TensorType::Q2K => (256, 84),
            TensorType::Q3K => (256, 110),
            TensorType::Q4K => (256, 144),
            TensorType::Q5K => (256, 176),
            TensorType::Q6K => (256, 210),
            TensorType::Q8K => (256, 292),
            TensorType::Iq2Xxs => (256, 66),
            TensorType::Iq2Xs => (256, 74),
            TensorType::Iq3Xxs => (256, 98),
            TensorType::Iq1S => (256, 50),
            TensorType::Iq4Nl => (32, 18),
            TensorType::Iq3S => (256, 110),
            TensorType::Iq2S => (256, 82),
            TensorType::Iq4Xs => (256, 136),
            TensorType::I8 => (1, 1),
            TensorType::I16 => (1, 2),
            TensorType::I32 => (1, 4),
            TensorType::I64 => (1, 8),
            TensorType::F64 => (1, 8),
            TensorType::Iq1M => (256, 56),
            TensorType::Bf16 => (1, 2),
            TensorType::Tq1_0 => (256, 54),
            TensorType::Tq2_0 => (256, 66),
            TensorType::Mxfp4 => (32, 17),
            TensorType::Nvfp4 => (64, 36),
            TensorType::Q1_0 => (128, 18),
            TensorType::Q2_0 => (64, 18),
        }
    }

    pub fn block_size(self) -> u64 {
        self.block().0
    }

    pub fn type_size(self) -> u64 {
        self.block().1
    }

    /// `anet_row_size`: the bytes of one row of `ne0` values, which must be
    /// whole blocks.
    pub fn row_size(self, ne0: u64) -> Result<u64, GgufError> {
        let (block_size, type_size) = self.block();
        if !ne0.is_multiple_of(block_size) {
            return Err(GgufError::RowNotWholeBlocks {
                anet_type: self.name(),
                ne0,
                block_size,
            });
        }
        (ne0 / block_size)
            .checked_mul(type_size)
            .ok_or(GgufError::SizeOverflow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MEM-2: every row of the table against the block sizes compiled from
    /// the pinned `anet-common.h` (its static asserts), and the numbering
    /// against `anet.h`.
    #[test]
    fn block_table_matches_the_runtime() {
        let pinned: [(u32, &str, u64, u64); 35] = [
            (0, "f32", 1, 4),
            (1, "f16", 1, 2),
            (2, "q4_0", 32, 18),
            (3, "q4_1", 32, 20),
            (6, "q5_0", 32, 22),
            (7, "q5_1", 32, 24),
            (8, "q8_0", 32, 34),
            (9, "q8_1", 32, 36),
            (10, "q2_K", 256, 84),
            (11, "q3_K", 256, 110),
            (12, "q4_K", 256, 144),
            (13, "q5_K", 256, 176),
            (14, "q6_K", 256, 210),
            (15, "q8_K", 256, 292),
            (16, "iq2_xxs", 256, 66),
            (17, "iq2_xs", 256, 74),
            (18, "iq3_xxs", 256, 98),
            (19, "iq1_s", 256, 50),
            (20, "iq4_nl", 32, 18),
            (21, "iq3_s", 256, 110),
            (22, "iq2_s", 256, 82),
            (23, "iq4_xs", 256, 136),
            (24, "i8", 1, 1),
            (25, "i16", 1, 2),
            (26, "i32", 1, 4),
            (27, "i64", 1, 8),
            (28, "f64", 1, 8),
            (29, "iq1_m", 256, 56),
            (30, "bf16", 1, 2),
            (34, "tq1_0", 256, 54),
            (35, "tq2_0", 256, 66),
            (39, "mxfp4", 32, 17),
            (40, "nvfp4", 64, 36),
            (41, "q1_0", 128, 18),
            (42, "q2_0", 64, 18),
        ];
        for (id, name, block_size, type_size) in pinned {
            let kind = TensorType::from_id(id).unwrap_or_else(|| panic!("type {id} is unknown"));
            assert_eq!(kind.id(), id);
            assert_eq!(kind.name(), name);
            assert_eq!(kind.block(), (block_size, type_size), "{name}");
        }
        for kind in ALL_TYPES {
            assert_eq!(TensorType::from_id(kind.id()), Some(kind));
        }
        for removed in [4, 5, 31, 32, 33, 36, 37, 38, 43, u32::MAX] {
            assert_eq!(TensorType::from_id(removed), None);
        }
    }

    #[test]
    fn row_size_is_whole_blocks() {
        assert_eq!(TensorType::Q4K.row_size(1024).unwrap(), 4 * 144);
        assert_eq!(TensorType::F16.row_size(7).unwrap(), 14);
        assert!(matches!(
            TensorType::Q4K.row_size(1000),
            Err(GgufError::RowNotWholeBlocks {
                anet_type: "q4_K",
                ne0: 1000,
                block_size: 256
            })
        ));
    }
}
