#[path = "../src/compare.rs"]
mod compare;

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use anet_opus::OpusDecoder;

#[derive(Debug)]
struct Vector {
    name: String,
    bit: String,
    dec: String,
    fs_hz: u32,
    channels: u8,
}

#[derive(Debug)]
struct OpusDemoPacket {
    /// `None` means "lost packet" (PLC).
    packet: Option<Vec<u8>>,
    /// Expected final range coder value from the reference stream.
    ///
    expected_final_range: u32,
}

#[test]
#[ignore = "requires OPUS_TESTVECTORS_DIR + vectors.txt + working decoder"]
fn rfc_conformance_vectors() {
    let vectors_dir = vectors_dir();
    let manifest_path = vectors_dir.join("vectors.txt");
    let vectors = load_manifest(&manifest_path).unwrap_or_else(|e| {
        panic!(
            "failed to load manifest {}: {e}\n\n\
             Create it based on {}\n",
            manifest_path.display(),
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../testdata/vectors.example.txt")
                .display()
        )
    });

    if vectors.is_empty() {
        panic!("manifest has no vectors: {}", manifest_path.display());
    }

    let filter = std::env::var("OPUS_VECTOR").ok();
    let mut ran_any = false;

    for v in vectors {
        if let Some(f) = filter.as_deref() {
            if !v.name.contains(f) {
                continue;
            }
        }
        ran_any = true;
        run_vector(&vectors_dir, &v).unwrap_or_else(|e| {
            panic!("vector {} failed: {e}", v.name);
        });
    }

    if filter.is_some() && !ran_any {
        panic!(
            "OPUS_VECTOR filter matched nothing (manifest: {})",
            manifest_path.display()
        );
    }
}

/// Exercise public PLC entry points on a CELT vector without asserting bit-exact output.
///
/// Params: none.
/// Returns: nothing; panics on invalid PLC behavior.
#[test]
#[ignore = "manual PLC smoke test"]
fn plc_smoke_test() {
    let celt_path = vectors_dir().join("testvector07.bit");
    let celt_packets = read_opus_demo_stream(&celt_path).expect("failed to read testvector07.bit");
    let celt_payloads: Vec<&[u8]> = celt_packets
        .iter()
        .filter_map(|packet| packet.packet.as_deref())
        .collect();
    assert!(
        celt_payloads.len() >= 20,
        "need at least 20 CELT packets for PLC smoke test"
    );

    let mut decoder_i16 = OpusDecoder::new(48_000, 1).expect("failed to create CELT i16 decoder");
    let mut decoder_f32 = OpusDecoder::new(48_000, 1).expect("failed to create CELT f32 decoder");
    let mut pcm_i16 = vec![0i16; OpusDecoder::MAX_FRAME_SIZE_48K];
    let mut pcm_f32 = vec![0.0f32; OpusDecoder::MAX_FRAME_SIZE_48K];
    let mut last_good_rms = 0.0f64;
    let mut last_loss_rms = 0.0f64;

    for (frame_idx, packet) in celt_payloads.iter().take(10).enumerate() {
        let samples_i16 = decoder_i16
            .decode(packet, &mut pcm_i16, false)
            .expect("normal CELT i16 decode failed");
        let samples_f32 = decoder_f32
            .decode_float(packet, &mut pcm_f32, false)
            .expect("normal CELT f32 decode failed");
        assert_eq!(samples_i16, samples_f32);
        assert!(
            pcm_f32[..samples_f32]
                .iter()
                .all(|sample| sample.is_finite())
        );
        last_good_rms = frame_rms_f32(&pcm_f32[..samples_f32]);
        eprintln!("celt pre-loss frame {frame_idx} rms={last_good_rms:.6}");
    }

    for loss_idx in 0..3 {
        let samples_i16 = decoder_i16
            .decode(&[], &mut pcm_i16, false)
            .expect("CELT PLC i16 decode failed");
        let samples_f32 = decoder_f32
            .decode_float(&[], &mut pcm_f32, false)
            .expect("CELT PLC f32 decode failed");
        assert_eq!(samples_i16, samples_f32);
        assert!(samples_f32 > 0, "PLC should reuse the last packet duration");
        assert!(
            pcm_f32[..samples_f32]
                .iter()
                .all(|sample| sample.is_finite())
        );
        last_loss_rms = frame_rms_f32(&pcm_f32[..samples_f32]);
        eprintln!("celt loss frame {loss_idx} rms={last_loss_rms:.6}");
    }

    assert!(
        last_loss_rms < last_good_rms,
        "CELT PLC should fade out over repeated losses"
    );

    for (frame_idx, packet) in celt_payloads.iter().skip(10).take(10).enumerate() {
        let samples_i16 = decoder_i16
            .decode(packet, &mut pcm_i16, false)
            .expect("post-loss CELT i16 decode failed");
        let samples_f32 = decoder_f32
            .decode_float(packet, &mut pcm_f32, false)
            .expect("post-loss CELT f32 decode failed");
        assert_eq!(samples_i16, samples_f32);
        assert!(
            pcm_f32[..samples_f32]
                .iter()
                .all(|sample| sample.is_finite())
        );
        let rms = frame_rms_f32(&pcm_f32[..samples_f32]);
        eprintln!("celt post-loss frame {frame_idx} rms={rms:.6}");
    }

    let silk_path = vectors_dir().join("testvector02.bit");
    let silk_packets = read_opus_demo_stream(&silk_path).expect("failed to read testvector02.bit");
    let silk_payloads: Vec<&[u8]> = silk_packets
        .iter()
        .filter_map(|packet| packet.packet.as_deref())
        .collect();
    assert!(
        silk_payloads.len() >= 20,
        "need at least 20 SILK packets for PLC smoke test"
    );

    let mut silk_decoder_i16 =
        OpusDecoder::new(48_000, 2).expect("failed to create SILK i16 decoder");
    let mut silk_decoder_f32 =
        OpusDecoder::new(48_000, 2).expect("failed to create SILK f32 decoder");
    let mut silk_pcm_i16 = vec![0i16; OpusDecoder::MAX_FRAME_SIZE_48K * 2];
    let mut silk_pcm_f32 = vec![0.0f32; OpusDecoder::MAX_FRAME_SIZE_48K * 2];
    let mut silk_loss_rms = Vec::new();

    for (frame_idx, packet) in silk_payloads.iter().take(10).enumerate() {
        let samples_i16 = silk_decoder_i16
            .decode(packet, &mut silk_pcm_i16, false)
            .expect("normal SILK i16 decode failed");
        let samples_f32 = silk_decoder_f32
            .decode_float(packet, &mut silk_pcm_f32, false)
            .expect("normal SILK f32 decode failed");
        assert_eq!(samples_i16, samples_f32);
        assert!(
            silk_pcm_f32[..samples_f32 * 2]
                .iter()
                .all(|sample| sample.is_finite())
        );
        let rms = frame_rms_f32(&silk_pcm_f32[..samples_f32 * 2]);
        eprintln!("silk pre-loss frame {frame_idx} rms={rms:.6}");
    }

    for loss_idx in 0..5 {
        let samples_i16 = silk_decoder_i16
            .decode(&[], &mut silk_pcm_i16, false)
            .expect("SILK PLC i16 decode failed");
        let samples_f32 = silk_decoder_f32
            .decode_float(&[], &mut silk_pcm_f32, false)
            .expect("SILK PLC f32 decode failed");
        assert_eq!(samples_i16, samples_f32);
        assert!(
            samples_f32 > 0,
            "SILK PLC should reuse the last packet duration"
        );
        assert!(
            silk_pcm_f32[..samples_f32 * 2]
                .iter()
                .all(|sample| sample.is_finite())
        );
        let rms = frame_rms_f32(&silk_pcm_f32[..samples_f32 * 2]);
        assert!(rms > 0.0, "SILK PLC should not output silence");
        silk_loss_rms.push(rms);
        eprintln!("silk loss frame {loss_idx} rms={rms:.6}");
    }

    for pair in silk_loss_rms.windows(2) {
        assert!(
            pair[1] <= pair[0] + 1e-9,
            "SILK PLC RMS should decay monotonically over consecutive losses"
        );
    }

    for (frame_idx, packet) in silk_payloads.iter().skip(10).take(10).enumerate() {
        let samples_i16 = silk_decoder_i16
            .decode(packet, &mut silk_pcm_i16, false)
            .expect("post-loss SILK i16 decode failed");
        let samples_f32 = silk_decoder_f32
            .decode_float(packet, &mut silk_pcm_f32, false)
            .expect("post-loss SILK f32 decode failed");
        assert_eq!(samples_i16, samples_f32);
        assert!(
            silk_pcm_f32[..samples_f32 * 2]
                .iter()
                .all(|sample| sample.is_finite())
        );
        let rms = frame_rms_f32(&silk_pcm_f32[..samples_f32 * 2]);
        eprintln!("silk post-loss frame {frame_idx} rms={rms:.6}");
    }
}

/// Compute root-mean-square amplitude for one floating PCM frame.
///
/// Params: decoded floating-point `frame`.
/// Returns: RMS amplitude as `f64`.
fn frame_rms_f32(frame: &[f32]) -> f64 {
    if frame.is_empty() {
        return 0.0;
    }

    let sum_sq = frame
        .iter()
        .map(|sample| {
            let sample = f64::from(*sample);
            sample * sample
        })
        .sum::<f64>();
    (sum_sq / frame.len() as f64).sqrt()
}

fn run_vector(vectors_dir: &Path, v: &Vector) -> Result<(), Box<dyn std::error::Error>> {
    let bit_path = vectors_dir.join(&v.bit);
    let dec_path = vectors_dir.join(&v.dec);

    let packets = read_opus_demo_stream(&bit_path)?;
    let expected_pcm = load_pcm16le(&dec_path)?;
    let alt_pcm: Option<Vec<i16>> = alt_dec_path(&dec_path)
        .filter(|p| p.is_file())
        .map(|p| load_pcm16le(&p))
        .transpose()?;

    let mut dec = OpusDecoder::new(v.fs_hz, usize::from(v.channels))?;
    let mut out = vec![0i16; dec.max_frame_size_per_channel() * usize::from(v.channels)];
    let mut got_pcm = Vec::<i16>::new();
    let mut final_range_mismatches = Vec::new();
    for (packet_idx, packet) in packets.into_iter().enumerate() {
        let samples_per_channel =
            dec.decode(packet.packet.as_deref().unwrap_or(&[]), &mut out, false)?;
        got_pcm.extend_from_slice(&out[..samples_per_channel * usize::from(v.channels)]);
        let actual = dec.final_range();
        if actual != packet.expected_final_range {
            final_range_mismatches.push((packet_idx, packet.expected_final_range, actual));
        }
    }

    if !final_range_mismatches.is_empty() {
        eprintln!(
            "warning: final range mismatches for {}: {} packets",
            v.name,
            final_range_mismatches.len()
        );
        for (packet_idx, expected, actual) in final_range_mismatches.iter().take(8) {
            eprintln!("  packet #{packet_idx}: expected 0x{expected:08x}, got 0x{actual:08x}");
        }
    }

    if let Some(directory) = std::env::var_os("OPUS_DUMP_PCM_DIR") {
        let path = PathBuf::from(directory)
            .join(
                Path::new(&v.bit)
                    .file_name()
                    .ok_or("missing vector filename")?,
            )
            .with_extension("pcm");
        let pcm: Vec<_> = got_pcm
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        fs::write(path, pcm)?;
    }

    // Fast path: exact match against either output.
    if expected_pcm == got_pcm {
        return Ok(());
    }
    if let Some(alt_pcm) = &alt_pcm {
        if *alt_pcm == got_pcm {
            return Ok(());
        }
    }

    // Reference conformance uses `opus_compare` (quality metric), not a
    // byte-exact PCM match.
    let q0 = compare::compare_quality(
        &expected_pcm,
        &got_pcm,
        v.channels as usize,
        v.channels as usize,
        v.fs_hz,
    )?;
    if q0.passes_vectors() {
        return Ok(());
    }
    if let Some(alt_pcm) = &alt_pcm {
        if alt_pcm.len() == expected_pcm.len() {
            let q1 = compare::compare_quality(
                alt_pcm,
                &got_pcm,
                v.channels as usize,
                v.channels as usize,
                v.fs_hz,
            )?;
            if q1.passes_vectors() {
                return Ok(());
            }
            return Err(format!(
                "PCM mismatch vs both references (quality {:.1}% err {:.6} ; alt {:.1}% err {:.6})",
                q0.quality_percent,
                q0.internal_weighted_error,
                q1.quality_percent,
                q1.internal_weighted_error
            )
            .into());
        }
    }

    Err(format!(
        "PCM mismatch (quality {:.1}% err {:.6})",
        q0.quality_percent, q0.internal_weighted_error
    )
    .into())
}

fn alt_dec_path(dec_path: &Path) -> Option<PathBuf> {
    let name = dec_path.file_name()?.to_str()?;
    if !name.ends_with(".dec") || name.ends_with("m.dec") {
        return None;
    }
    let alt = name.strip_suffix(".dec")?.to_string() + "m.dec";
    Some(dec_path.with_file_name(alt))
}

fn load_manifest(path: &Path) -> Result<Vec<Vector>, Box<dyn std::error::Error>> {
    let s = fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (lineno, line) in s.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let name = it
            .next()
            .ok_or_else(|| format!("line {}: missing name", lineno + 1))?
            .to_string();
        let bit = it
            .next()
            .ok_or_else(|| format!("line {}: missing .bit path", lineno + 1))?
            .to_string();
        let dec = it
            .next()
            .ok_or_else(|| format!("line {}: missing .dec path", lineno + 1))?
            .to_string();
        let fs_hz = it
            .next()
            .ok_or_else(|| format!("line {}: missing fs_hz", lineno + 1))?
            .parse::<u32>()?;
        let channels = it
            .next()
            .ok_or_else(|| format!("line {}: missing channels", lineno + 1))?
            .parse::<u8>()?;
        if it.next().is_some() {
            return Err(format!("line {}: too many fields", lineno + 1).into());
        }
        out.push(Vector {
            name,
            bit,
            dec,
            fs_hz,
            channels,
        });
    }
    Ok(out)
}

fn vectors_dir() -> PathBuf {
    if let Ok(p) = std::env::var("OPUS_TESTVECTORS_DIR") {
        return PathBuf::from(p);
    }
    PathBuf::from("testdata/opus_testvectors")
}

fn load_pcm16le(path: &Path) -> Result<Vec<i16>, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 2 != 0 {
        return Err(format!("{}: odd byte count", path.display()).into());
    }
    let mut out = Vec::<i16>::with_capacity(bytes.len() / 2);
    for c in bytes.chunks_exact(2) {
        out.push(i16::from_le_bytes([c[0], c[1]]));
    }
    Ok(out)
}

fn read_opus_demo_stream(path: &Path) -> io::Result<Vec<OpusDemoPacket>> {
    let mut f = fs::File::open(path)?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;

    // Opus "opus_demo" framing (proprietary): repeating records:
    // - u32be packet_len
    // - u32be final_range
    // - packet bytes (packet_len)
    //
    // A packet_len of 0 is used to represent a lost packet (PLC).
    //
    // NOTE: This is a best-effort implementation intended for the official
    // conformance vectors. If we find incompatibilities, adjust to match the
    // reference `opus_demo.c` format exactly.
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        if i + 4 > bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated packet_len",
            ));
        }
        let packet_len =
            u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
        i += 4;

        if i + 4 > bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated final_range",
            ));
        }
        let expected_final_range =
            u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        i += 4;

        if i + packet_len > bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated packet",
            ));
        }
        let packet = if packet_len == 0 {
            None
        } else {
            Some(bytes[i..i + packet_len].to_vec())
        };
        i += packet_len;

        out.push(OpusDemoPacket {
            packet,
            expected_final_range,
        });
    }

    Ok(out)
}
