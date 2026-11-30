//! Regression tests for bug/DoS fixes, API additions, `VorbisPacketDecoder`, optional `ogg_nrp`
//! integration, and Vorbis I Floor Type 0 (Bark-scale LSP) decoding.

use rustb_vorbis::{
    Pi, PushFrame, Vorbis, VorbisError, VorbisInfo, VorbisPacketDecoder, VorbisPush, decode_memory,
};
use std::collections::HashSet;
#[cfg(feature = "std")]
use std::io::{Cursor, Read, Seek, SeekFrom};

fn sound(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

/// LSB-first bit writer for constructing targeted Vorbis setup and audio packets in tests.
struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write(&mut self, mut val: u64, mut count: u8) {
        while count > 0 {
            self.cur |= ((val & 1) as u8) << self.bits;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
            val >>= 1;
            count -= 1;
        }
    }

    fn write_bytes(&mut self, data: &[u8]) {
        for &b in data {
            self.write(u64::from(b), 8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

/// Packs a `f32` value into Vorbis I's 32-bit `float32_pack` representation (`float32_unpack` inverse).
fn float32_pack(val: f32) -> u32 {
    if val == 0.0 {
        return 0;
    }
    let sign = u32::from(val.is_sign_negative()) << 31;
    let abs = f64::from(val.abs());
    let exp_f = abs.log2().floor() as i32;
    // Choose mantissa in [2^19, 2^20) for 20+ bits of precision: abs = mantissa * 2^(exp - 788).
    let shift = 20 - exp_f;
    let mantissa = (abs * f64::from(shift).exp2()).round() as u32;
    let exp = (788 - shift) as u32;
    sign | ((exp & 0x3ff) << 21) | (mantissa & 0x1f_ffff)
}

const CRC32_POLY: u32 = 0x04c1_1db7;

fn ogg_crc(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ CRC32_POLY
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn make_ogg_page_raw_segments(
    flag: u8,
    granule: u64,
    serial: u32,
    seq: u32,
    segments: &[u8],
    body: &[u8],
) -> Vec<u8> {
    let mut page = Vec::with_capacity(27 + segments.len() + body.len());
    page.extend_from_slice(b"OggS");
    page.push(0);
    page.push(flag);
    page.extend_from_slice(&granule.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&0u32.to_le_bytes());
    page.push(segments.len() as u8);
    page.extend_from_slice(segments);
    page.extend_from_slice(body);
    let crc = ogg_crc(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    page
}

fn make_ogg_page(flag: u8, granule: u64, serial: u32, seq: u32, packets: &[&[u8]]) -> Vec<u8> {
    let mut segments = Vec::new();
    let mut body = Vec::new();
    for pkt in packets {
        let mut rem = pkt.len();
        while rem >= 255 {
            segments.push(255u8);
            rem -= 255;
        }
        segments.push(rem as u8);
        body.extend_from_slice(pkt);
    }
    make_ogg_page_raw_segments(flag, granule, serial, seq, &segments, &body)
}

fn make_ident(channels: u8, sample_rate: u32, log0: u8, log1: u8) -> Vec<u8> {
    let mut ident = Vec::with_capacity(30);
    ident.push(1);
    ident.extend_from_slice(b"vorbis");
    ident.extend_from_slice(&0u32.to_le_bytes());
    ident.push(channels);
    ident.extend_from_slice(&sample_rate.to_le_bytes());
    ident.extend_from_slice(&0u32.to_le_bytes());
    ident.extend_from_slice(&0u32.to_le_bytes());
    ident.extend_from_slice(&0u32.to_le_bytes());
    ident.push((log1 << 4) | log0);
    ident.push(1);
    ident
}

fn make_comment(vendor: &[u8], tags: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(3);
    out.extend_from_slice(b"vorbis");
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor);
    out.extend_from_slice(&(tags.len() as u32).to_le_bytes());
    for tag in tags {
        out.extend_from_slice(&(tag.len() as u32).to_le_bytes());
        out.extend_from_slice(tag);
    }
    out.push(1);
    out
}

// ============================================================================
// 1. OOM Bombs & 32-bit Overflow Regression Tests
// ============================================================================

#[test]
fn codebook_lookup1_multiplicands_oom_bomb_returns_out_of_memory() {
    let ident = make_ident(1, 44100, 6, 6);
    let comment = make_comment(b"test", &[]);

    // Craft a ~30-byte setup packet claiming ordered=true, entries=16,777,215, dimensions=65,535,
    // lookup_type=1 (lookup1_values = 1, so only 1 multiplicand is read from the stream!).
    // Previously this attempted to allocate 16,777,215 * 65,535 * 4 = 4.4 TB (or overflowed 32-bit usize).
    let mut setup = BitWriter::new();
    setup.write(5, 8);
    setup.write_bytes(b"vorbis");
    setup.write(0, 8); // 1 codebook
    setup.write_bytes(&[0x42, 0x43, 0x56]);
    setup.write(65535, 16); // dimensions = 65535
    setup.write(16_777_215, 24); // entries = 2^24 - 1
    setup.write(1, 1); // ordered = true
    setup.write(0, 5); // initial length = 1
    // Ordered RLE: fill all 16,777,215 entries across lengths 1..=25
    let mut rem = 16_777_215u32;
    for _ in 0..24 {
        let bits = 32 - rem.leading_zeros();
        let give = 0u32;
        setup.write(u64::from(give), bits as u8);
    }
    let bits = 32 - rem.leading_zeros();
    setup.write(u64::from(rem), bits as u8);
    let _ = &mut rem;

    setup.write(1, 4); // lookup_type = 1
    setup.write(u64::from(float32_pack(0.0)), 32); // minimum_value
    setup.write(u64::from(float32_pack(1.0)), 32); // delta_value
    setup.write(0, 4); // value_bits = 1
    setup.write(0, 1); // sequence_p = 0
    setup.write(1, 1); // single multiplicand!
    let setup_bytes = setup.finish();

    assert_eq!(
        VorbisPacketDecoder::from_headers(&ident, &comment, &setup_bytes).unwrap_err(),
        VorbisError::OutOfMemory
    );

    // Also through Vorbis::open (Ogg stream)
    let mut ogg = Vec::new();
    ogg.extend_from_slice(&make_ogg_page(0x02, 0, 1, 0, &[&ident]));
    ogg.extend_from_slice(&make_ogg_page(0x04, 0, 1, 1, &[&comment, &setup_bytes]));
    assert_eq!(Vorbis::open(&ogg).unwrap_err(), VorbisError::OutOfMemory);
}

#[test]
fn residue_classdata_oom_bomb_returns_out_of_memory() {
    let ident = make_ident(1, 44100, 6, 6);
    let comment = make_comment(b"test", &[]);

    // Craft a scalar codebook (lookup_type = 0, no multiplicands) with entries = 262,144 and
    // dimensions = 65,535 (~3 MiB for the codebook itself, under the 64 MiB setup budget),
    // then reference it as a residue classbook: 262,144 * 65,535 = 17.1 GiB of classdata!
    let mut setup = BitWriter::new();
    setup.write(5, 8);
    setup.write_bytes(b"vorbis");
    setup.write(0, 8); // 1 codebook
    setup.write_bytes(&[0x42, 0x43, 0x56]);
    setup.write(65535, 16); // dimensions = 65535
    let entries = 262_144u32; // 2^18 entries
    setup.write(u64::from(entries), 24);
    setup.write(1, 1); // ordered = true
    setup.write(17, 5); // start at length = 18 (exact binary tree of 2^18 leaves!)
    let bits = 32 - entries.leading_zeros();
    setup.write(u64::from(entries), bits as u8);
    setup.write(0, 4); // lookup_type = 0 (scalar!)

    // time domain transforms
    setup.write(0, 6);
    setup.write(0, 16);
    // 1 minimal Floor 1
    setup.write(0, 6);
    setup.write(1, 16);
    setup.write(0, 5);
    setup.write(0, 2);
    setup.write(4, 4);
    // 1 Residue referencing classbook 0 -> 262,144 * 65,535 = 17.1 GiB!
    setup.write(0, 6);
    setup.write(1, 16); // residue_type = 1
    setup.write(0, 24); // begin = 0
    setup.write(0, 24); // end = 0
    setup.write(0, 24); // part_size - 1 = 0
    setup.write(1, 6); // classifications = 2
    setup.write(0, 8); // classbook = 0
    setup.write(0, 4); // cascade[0] = 0
    setup.write(0, 4); // cascade[1] = 0
    let setup_bytes = setup.finish();

    assert_eq!(
        VorbisPacketDecoder::from_headers(&ident, &comment, &setup_bytes).unwrap_err(),
        VorbisError::OutOfMemory
    );
}

#[test]
fn get_frame_short_interleaved_huge_channel_count_does_not_overflow() {
    let data = sound("stereo_48k_q5.ogg");
    let mut vorbis = Vorbis::open(&data).unwrap();
    let mut buf = [0i16; 32];
    // Previously `len * num_c > buffer.len()` panicked on usize multiplication overflow!
    assert_eq!(vorbis.get_frame_short_interleaved(usize::MAX, &mut buf), 0);
    assert_eq!(
        vorbis.get_frame_short_interleaved((usize::MAX / 2) + 2, &mut buf),
        0
    );
}

// ============================================================================
// 2. Push Resync, 0-byte Mid-Page Segments & EOP / Peek Rewind Tests
// ============================================================================

#[test]
fn push_resync_handles_embedded_oggs_in_header_and_short_chunks() {
    let data = sound("mono_long.ogg");
    let (mut push, used) = VorbisPush::open(&data).unwrap();
    push.flush();

    // Craft a buffer where candidate Page 0 at index 0 has "OggS" inside its serial number field
    // (bytes 14..18 = b"OggS"), and ends right at byte 32 so the inner "OggS" at index 14 has an
    // incomplete header (`14 + 26 >= data_len`). Previously `data_len` became 14 while
    // `scan[0].bytes_done` was 26, making `m = data_len - n = -12` and corrupting `bytes_left`!
    let mut tricky = vec![0u8; 32];
    tricky[0..4].copy_from_slice(b"OggS");
    tricky[4] = 0; // version 0
    tricky[14..18].copy_from_slice(b"OggS"); // embedded capture pattern inside header!
    tricky[26] = 1; // 1 segment
    tricky[27] = 50; // 50-byte body (incomplete)

    let step = push.decode_frame(&tricky);
    assert!(step.bytes_used <= tricky.len());
    assert_eq!(step.samples, 0);

    // Feed < 4 bytes while resyncing: returns 0 without panic.
    assert_eq!(push.decode_frame(&[0x4f, 0x67]).bytes_used, 0);

    // Now feed real multi-page audio from `mono_long.ogg` and verify recovery succeeds cleanly.
    push.flush();
    let mut pos = used;
    let mut recovered_samples = 0usize;
    while pos < data.len() && recovered_samples == 0 {
        let step = push.decode_frame(&data[pos..]);
        assert!(step.bytes_used > 0);
        pos += step.bytes_used;
        recovered_samples += step.samples;
    }
    assert!(recovered_samples > 0);
}

#[test]
fn push_zero_byte_mid_page_segment_never_returns_zero_used_with_samples() {
    let (ident, comment, setup, packets) = rustb_vorbis::__doctest_tiny_packets();
    let serial = 0xCAFE_BABE;
    let mut stream = Vec::new();
    stream.extend_from_slice(&make_ogg_page(0x02, 0, serial, 0, &[&ident]));
    stream.extend_from_slice(&make_ogg_page(0x00, 0, serial, 1, &[&comment, &setup]));

    // Build an audio page with a 0-byte packet sandwiched between valid audio packets:
    // segments = [p0, 0, p1, 0, p2]
    let segs = [
        packets[0].len() as u8,
        0,
        packets[1].len() as u8,
        0,
        packets[2].len() as u8,
    ];
    let mut body = Vec::new();
    body.extend_from_slice(&packets[0]);
    body.extend_from_slice(&packets[1]);
    body.extend_from_slice(&packets[2]);
    stream.extend_from_slice(&make_ogg_page_raw_segments(
        0x04, 64, serial, 2, &segs, &body,
    ));

    let (mut push, mut pos) = VorbisPush::open(&stream).unwrap();
    let mut total_samples = 0usize;
    loop {
        let step = push.decode_frame(&stream[pos..]);
        if step.bytes_used == 0 {
            assert_eq!(
                step.samples, 0,
                "bytes_used == 0 must never carry samples > 0"
            );
            assert_eq!(push.take_error(), Some(VorbisError::NeedMoreData));
            break;
        }
        pos += step.bytes_used;
        total_samples += step.samples;
    }
    assert_eq!(pos, stream.len());
    assert_eq!(total_samples, 64);

    // Pull decoder must also decode the exact same 64 samples without hallucinating frames on the
    // 0-byte segments, and seek_frame (which uses peek_decode_initial) must work cleanly.
    let mut pull = Vorbis::open(&stream).unwrap();
    let mut pcm = [0i16; 128];
    assert_eq!(pull.get_samples_short_interleaved(1, &mut pcm), 64);
    pull.seek_frame(32).unwrap();
    assert!(pull.get_frame_float() > 0);
}

// ============================================================================
// 3. Chained & Multiplexed Streams, Bounded File Sections & >= 2 GB File Checks
// ============================================================================

#[test]
fn chained_ogg_streams_stop_cleanly_at_eos_and_bos() {
    let stream1 = sound("mono_tiny.ogg");
    let stream2 = sound("stereo_48k_q5.ogg");
    let (expected_ch, expected_rate, expected_pcm) = decode_memory(&stream1).unwrap();

    // Case A: Chained streams with distinct serial numbers.
    let mut chained = stream1.clone();
    chained.extend_from_slice(&stream2);

    let (ch, rate, pcm) = decode_memory(&chained).unwrap();
    assert_eq!((ch, rate), (expected_ch, expected_rate));
    assert_eq!(pcm, expected_pcm);

    let mut vorbis = Vorbis::open(&chained).unwrap();
    assert_eq!(vorbis.stream_length_in_samples(), 441);
    let mut buf = vec![0i16; 1000];
    assert_eq!(vorbis.get_samples_short_interleaved(1, &mut buf), 441);
    assert!(vorbis.is_eof());
    assert_eq!(vorbis.take_error(), None);
    assert_eq!(vorbis.file_offset() as usize, stream1.len());

    // Push decoder over chained stream also stops after Stream 1 without decoding Stream 2.
    let (mut push, mut pos) = VorbisPush::open(&chained).unwrap();
    let mut push_samples = 0usize;
    loop {
        let step = push.decode_frame(&chained[pos..]);
        if step.bytes_used == 0 {
            break;
        }
        pos += step.bytes_used;
        push_samples += step.samples;
    }
    assert_eq!(push_samples, 441);
    assert!(push.is_eof());

    // Case B: Chained streams sharing the SAME serial number AND missing EOS flag on Stream 1!
    let (ident, comment, setup, packets) = rustb_vorbis::__doctest_tiny_packets();
    let serial = 0x7777_7777;
    let mut one_no_eos = Vec::new();
    one_no_eos.extend_from_slice(&make_ogg_page(0x02, 0, serial, 0, &[&ident]));
    one_no_eos.extend_from_slice(&make_ogg_page(0x00, 0, serial, 1, &[&comment, &setup]));
    let refs: Vec<&[u8]> = packets.iter().map(Vec::as_slice).collect();
    // Note flag = 0x00 (NO EOS flag on Stream 1!)
    one_no_eos.extend_from_slice(&make_ogg_page(0x00, 64, serial, 2, &refs));
    // Stream 2 reuses `serial` with BOS flag 0x02:
    let mut same_serial_chained = one_no_eos.clone();
    same_serial_chained.extend_from_slice(&make_ogg_page(0x02, 0, serial, 0, &[&ident]));
    same_serial_chained.extend_from_slice(&make_ogg_page(0x00, 0, serial, 1, &[&comment, &setup]));
    same_serial_chained.extend_from_slice(&make_ogg_page(0x04, 64, serial, 2, &refs));

    let (_, _, single_pcm) = decode_memory(&one_no_eos).unwrap();
    let (_, _, chained_pcm) = decode_memory(&same_serial_chained).unwrap();
    assert_eq!(chained_pcm, single_pcm);
}

#[test]
fn multiplexed_ogg_stream_skips_other_serial_pages_seamlessly() {
    let (ident, comment, setup, packets) = rustb_vorbis::__doctest_tiny_packets();
    let vorbis_serial = 0x1111_2222;
    let other_serial = 0x9999_AAAA;

    let mut clean = Vec::new();
    clean.extend_from_slice(&make_ogg_page(0x02, 0, vorbis_serial, 0, &[&ident]));
    clean.extend_from_slice(&make_ogg_page(
        0x00,
        0,
        vorbis_serial,
        1,
        &[&comment, &setup],
    ));
    clean.extend_from_slice(&make_ogg_page(
        0x00,
        32,
        vorbis_serial,
        2,
        &[&packets[0], &packets[1]],
    ));
    clean.extend_from_slice(&make_ogg_page(0x04, 64, vorbis_serial, 3, &[&packets[2]]));

    // Interleave dummy video/metadata pages (`other_serial`) between BOS, setup, and audio pages.
    let mut muxed = Vec::new();
    muxed.extend_from_slice(&make_ogg_page(0x02, 0, vorbis_serial, 0, &[&ident]));
    muxed.extend_from_slice(&make_ogg_page(
        0x02,
        0,
        other_serial,
        0,
        &[b"\x80theora_fake_bos_header"],
    ));
    muxed.extend_from_slice(&make_ogg_page(
        0x00,
        0,
        vorbis_serial,
        1,
        &[&comment, &setup],
    ));
    muxed.extend_from_slice(&make_ogg_page(0x00, 1, other_serial, 1, &[&[0xAA; 300]]));
    muxed.extend_from_slice(&make_ogg_page(
        0x00,
        32,
        vorbis_serial,
        2,
        &[&packets[0], &packets[1]],
    ));
    muxed.extend_from_slice(&make_ogg_page(0x04, 2, other_serial, 2, &[&[0xBB; 150]]));
    muxed.extend_from_slice(&make_ogg_page(0x04, 64, vorbis_serial, 3, &[&packets[2]]));

    let expected = decode_memory(&clean).unwrap();
    assert_eq!(decode_memory(&muxed).unwrap(), expected);

    let mut v = Vorbis::open(&muxed).unwrap();
    assert_eq!(v.stream_length_in_samples(), 64);
    v.seek(32).unwrap();
    let mut tail = [0i16; 64];
    assert_eq!(v.get_samples_short_interleaved(1, &mut tail), 32);
    assert_eq!(&tail[..32], &expected.2[32..64]);

    // Push API over multiplexed stream:
    let (mut push, mut pos) = VorbisPush::open(&muxed).unwrap();
    let mut total = 0usize;
    while pos < muxed.len() {
        let step = push.decode_frame(&muxed[pos..]);
        assert!(step.bytes_used > 0);
        pos += step.bytes_used;
        total += step.samples;
    }
    assert_eq!(total, 64);
}

#[cfg(feature = "std")]
struct MockReader {
    pos: u64,
    end: u64,
}

#[cfg(feature = "std")]
impl Read for MockReader {
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        Ok(0)
    }
}

#[cfg(feature = "std")]
impl Seek for MockReader {
    fn seek(&mut self, style: SeekFrom) -> std::io::Result<u64> {
        match style {
            SeekFrom::Start(p) => {
                self.pos = p;
                Ok(self.pos)
            }
            SeekFrom::End(_) => Ok(self.end),
            SeekFrom::Current(delta) => {
                self.pos = (self.pos as i64 + delta) as u64;
                Ok(self.pos)
            }
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn open_file_rejects_start_past_end_and_files_2gb_or_larger() {
    // start (500) > end (100)
    let start_past_end = MockReader { pos: 500, end: 100 };
    assert_eq!(
        Vorbis::open_file(start_past_end).unwrap_err(),
        VorbisError::FileOpenFailure
    );

    // >= 2 GiB (i32::MAX as u64 + 1)
    let over_2gb = MockReader {
        pos: 0,
        end: (i32::MAX as u64) + 1,
    };
    assert_eq!(
        Vorbis::open_file(over_2gb).unwrap_err(),
        VorbisError::FileOpenFailure
    );
}

#[cfg(feature = "std")]
#[test]
fn open_file_section_bounded_never_reads_past_section_length() {
    let (ident, comment, setup, packets) = rustb_vorbis::__doctest_tiny_packets();
    let serial = 0x4242_4242;
    let mut section = Vec::new();
    section.extend_from_slice(&make_ogg_page(0x02, 0, serial, 0, &[&ident]));
    section.extend_from_slice(&make_ogg_page(0x00, 0, serial, 1, &[&comment, &setup]));
    // Page 2 without EOS (32 samples):
    section.extend_from_slice(&make_ogg_page(
        0x00,
        32,
        serial,
        2,
        &[&packets[0], &packets[1]],
    ));
    let section_len = section.len() as u32;

    // Append another audio page of the SAME serial number right after `section_len`:
    let mut archive = vec![0xEEu8; 256];
    archive.extend_from_slice(&section);
    archive.extend_from_slice(&make_ogg_page(0x04, 64, serial, 3, &[&packets[2]]));

    let mut cursor = Cursor::new(archive);
    cursor.set_position(256);
    let mut bounded = Vorbis::open_file_section_bounded(&mut cursor, section_len).unwrap();
    let mut out = [0i16; 128];
    // Bounded section stops strictly at `section_len` (32 samples), never reading page 3!
    assert_eq!(bounded.get_samples_short_interleaved(1, &mut out), 32);
    assert!(bounded.is_eof());
    drop(bounded);
    assert!(cursor.position() <= 256 + u64::from(section_len));
}

// ============================================================================
// 4. API Ergonomics: Debug, Hash, const Error Codes, Comment Tags, is_eof
// ============================================================================

#[test]
fn debug_hash_const_error_codes_and_comment_helpers() {
    const CODE_NEED_MORE: i32 = VorbisError::NeedMoreData.code();
    const ROUNDTRIP: Option<VorbisError> = VorbisError::from_code(CODE_NEED_MORE);
    assert_eq!(ROUNDTRIP, Some(VorbisError::NeedMoreData));

    let all_variants = [
        VorbisError::NeedMoreData,
        VorbisError::InvalidApiMixing,
        VorbisError::OutOfMemory,
        VorbisError::FeatureNotSupported,
        VorbisError::TooManyChannels,
        VorbisError::FileOpenFailure,
        VorbisError::SeekWithoutLength,
        VorbisError::UnexpectedEof,
        VorbisError::SeekInvalid,
        VorbisError::InvalidSetup,
        VorbisError::InvalidStream,
        VorbisError::MissingCapturePattern,
        VorbisError::InvalidStreamStructureVersion,
        VorbisError::ContinuedPacketFlagInvalid,
        VorbisError::IncorrectStreamSerialNumber,
        VorbisError::InvalidFirstPage,
        VorbisError::BadPacketType,
        VorbisError::CantFindLastPage,
        VorbisError::SeekFailed,
        VorbisError::OggSkeletonNotSupported,
    ];
    let mut err_set = HashSet::new();
    for err in all_variants {
        assert_eq!(VorbisError::from_code(err.code()), Some(err));
        err_set.insert(err);
    }
    assert_eq!(err_set.len(), all_variants.len());
    assert_eq!(VorbisError::from_code(0), None);
    assert_eq!(VorbisError::from_code(-5), None);
    assert_eq!(VorbisError::from_code(999), None);

    let mut pi_set = HashSet::new();
    pi_set.insert(Pi::Double);
    pi_set.insert(Pi::Float);
    pi_set.insert(Pi::FloatCpp);
    assert_eq!(pi_set.len(), 3);

    let mut info_set = HashSet::new();
    info_set.insert(VorbisInfo {
        sample_rate: 48000,
        channels: 2,
        max_frame_size: 1024,
    });
    let mut frame_set = HashSet::new();
    frame_set.insert(PushFrame {
        bytes_used: 12,
        samples: 64,
    });
    assert_eq!(info_set.len(), 1);
    assert_eq!(frame_set.len(), 1);

    let (ident, _, setup, packets) = rustb_vorbis::__doctest_tiny_packets();
    let comment = make_comment(
        b"rustb-encoder",
        &[
            b"ARTIST=Octo",
            b"EQUATION=a=b=c",
            b"NO_EQUALS_SIGN",
            b"BAD_UTF8=\xff\xfe",
        ],
    );
    let mut ogg = Vec::new();
    ogg.extend_from_slice(&make_ogg_page(0x02, 0, 99, 0, &[&ident]));
    ogg.extend_from_slice(&make_ogg_page(0x00, 0, 99, 1, &[&comment, &setup]));
    let refs: Vec<&[u8]> = packets.iter().map(Vec::as_slice).collect();
    ogg.extend_from_slice(&make_ogg_page(0x04, 64, 99, 2, &refs));

    let mut vorbis = Vorbis::open(&ogg).unwrap();
    assert!(!vorbis.is_eof());
    assert_eq!(vorbis.vendor_str(), Some("rustb-encoder"));
    let tags: Vec<(&str, &str)> = vorbis.comment_tags().collect();
    assert_eq!(tags, vec![("ARTIST", "Octo"), ("EQUATION", "a=b=c")]);
    assert!(format!("{vorbis:?}").contains("Vorbis"));

    let (push, _) = VorbisPush::open(&ogg).unwrap();
    assert_eq!(push.vendor_str(), Some("rustb-encoder"));
    assert_eq!(push.comment_tags().count(), 2);
    assert!(format!("{push:?}").contains("VorbisPush"));

    let mut out = [0i16; 128];
    assert_eq!(vorbis.get_samples_short_interleaved(1, &mut out), 64);
    assert!(vorbis.is_eof());
    vorbis.seek_start().unwrap();
    assert!(!vorbis.is_eof());
}

// ============================================================================
// 5. VorbisPacketDecoder & Optional `ogg_nrp` Bridge
// ============================================================================

#[test]
fn packet_decoder_handles_raw_packets_downmix_and_seek_reset() {
    let (ident, comment, setup, packets) = rustb_vorbis::__doctest_tiny_packets();
    let mut dec = VorbisPacketDecoder::from_headers(&ident, &comment, &setup).unwrap();
    assert!(format!("{dec:?}").contains("VorbisPacketDecoder"));
    assert_eq!(dec.vendor_str(), Some("rustb"));
    assert_eq!(
        dec.comment_tags().collect::<Vec<_>>(),
        vec![("TITLE", "tiny")]
    );

    // Passing a header packet to decode_packet returns BadPacketType.
    assert_eq!(
        dec.decode_packet(&ident).unwrap_err(),
        VorbisError::BadPacketType
    );

    // 0-byte packet produces 0 samples without error.
    assert_eq!(dec.decode_packet(&[]).unwrap().samples(), 0);

    // Priming packet yields 0 samples; second packet yields 32 samples.
    let f0 = dec.decode_packet(&packets[0]).unwrap();
    assert_eq!(f0.len(), 1);
    assert!(!f0.is_empty());
    assert_eq!(f0.samples(), 0);

    let f1 = dec.decode_packet(&packets[1]).unwrap();
    assert_eq!(f1.samples(), 32);
    assert_eq!(f1[0].len(), 32);
    assert_eq!(f1.iter().count(), 1);
    assert_eq!((&f1).into_iter().count(), 1);
    assert!(format!("{f1:?}").contains("AudioFrame"));

    // reset_after_seek clears overlap-add so the next packet re-primes cleanly (0 samples).
    dec.reset_after_seek();
    assert_eq!(dec.sample_offset(), None);
    assert_eq!(dec.decode_packet(&packets[0]).unwrap().samples(), 0);
    let mut stereo_out = [0i16; 128];
    let n = dec
        .decode_packet_short_interleaved(2, &packets[1], &mut stereo_out)
        .unwrap();
    assert_eq!(n, 32);
}

#[cfg(feature = "ogg")]
#[test]
fn ogg_nrp_bridge_matches_vorbis_open_bit_for_bit_across_all_test_files() {
    use ogg_nrp::OggDemuxer;
    use rustb_vorbis::VorbisHeaderUnpacker;

    for name in [
        "eight_44k_q4.ogg",
        "mono_44k_q2.ogg",
        "mono_long.ogg",
        "mono_tiny.ogg",
        "six_48k_q3.ogg",
        "stereo_48k_q5.ogg",
        "stereo_native.ogg",
    ] {
        let data = sound(name);
        let (expected_ch, expected_rate, expected_i16) = decode_memory(&data).unwrap();

        // 1. Decode i16 interleaved via OggDemuxer + VorbisHeaderUnpacker + VorbisPacketDecoder
        let mut demux = OggDemuxer::new();
        demux.write(&data);
        let mut unpacker = VorbisHeaderUnpacker::new();
        assert_eq!(unpacker.headers_needed(), 3);
        let mut decoder: Option<VorbisPacketDecoder> = None;
        let mut target_serial: Option<i32> = None;
        let mut actual_i16 = Vec::new();
        let mut scratch = Vec::new();

        while let Some((serial, pkt_out)) = demux.next_packet() {
            let Some(pkt) = pkt_out.into_packet() else {
                continue;
            };
            if target_serial.is_none() {
                assert!(VorbisHeaderUnpacker::is_vorbis_bos(&pkt));
                target_serial = Some(serial);
            }
            if Some(serial) != target_serial {
                continue;
            }
            if let Some(dec) = decoder.as_mut() {
                let n = dec
                    .decode_ogg_packet_i16_interleaved(&pkt, &mut scratch)
                    .unwrap();
                actual_i16.extend_from_slice(&scratch[..n * expected_ch]);
            } else if let Some(dec) = unpacker.feed_header(&pkt).unwrap() {
                assert_eq!(unpacker.headers_needed(), 0);
                assert_eq!(dec.info().channels, expected_ch);
                assert_eq!(dec.info().sample_rate, expected_rate);
                scratch.resize(dec.info().max_frame_size * 2 * expected_ch, 0);
                decoder = Some(dec);
            }
        }

        assert_eq!(actual_i16.len(), expected_i16.len(), "{name} length");
        assert_eq!(actual_i16, expected_i16, "{name} bit-exact i16");

        // 2. Also verify float-by-float bit-identity via decode_ogg_packet!
        let mut pull = Vorbis::open(&data).unwrap();
        let mut pull_floats = vec![Vec::new(); expected_ch];
        loop {
            let n = pull.get_frame_float();
            if n == 0 && pull.is_eof() {
                break;
            }
            for (ch, dst) in pull_floats.iter_mut().enumerate() {
                dst.extend_from_slice(pull.frame(ch));
            }
        }

        let mut demux = OggDemuxer::new();
        demux.write(&data);
        let mut unpacker = VorbisHeaderUnpacker::new();
        let mut decoder: Option<VorbisPacketDecoder> = None;
        let mut pkt_floats = vec![Vec::new(); expected_ch];
        while let Some((_, pkt_out)) = demux.next_packet() {
            let Some(pkt) = pkt_out.into_packet() else {
                continue;
            };
            if let Some(dec) = decoder.as_mut() {
                let frame = dec.decode_ogg_packet(&pkt).unwrap();
                for (ch, slice) in frame.into_iter().enumerate() {
                    pkt_floats[ch].extend_from_slice(slice);
                }
            } else if let Some(dec) = unpacker.feed_header(&pkt).unwrap() {
                decoder = Some(dec);
            }
        }
        for ch in 0..expected_ch {
            assert_eq!(
                pkt_floats[ch].len(),
                pull_floats[ch].len(),
                "{name} ch {ch}"
            );
            let bit_exact = pkt_floats[ch]
                .iter()
                .zip(&pull_floats[ch])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(bit_exact, "{name} ch {ch} float bit-identity");
        }
    }
}

// ============================================================================
// 6. Vorbis I Floor Type 0 (Bark-Scale LSP) Decoding Tests
// ============================================================================

/// Builds a complete valid Ogg Vorbis stream using Floor Type 0 with `order` LSP coefficients,
/// a 2-entry VQ codebook for LSP angles, and a non-zero residue codebook so decoded audio carries
/// real non-zero waveform energy shaped by the Floor 0 curve.
fn build_floor0_stream(order: u8, lsp_angles: &[f32], amp_bits: u8, amp_raw: u64) -> Vec<u8> {
    assert_eq!(usize::from(order), lsp_angles.len());
    let ident = make_ident(1, 44100, 6, 6); // blocksize 64 -> n2 = 32
    let comment = make_comment(b"floor0-test", &[b"FLOOR=0"]);

    let mut setup = BitWriter::new();
    setup.write(5, 8);
    setup.write_bytes(b"vorbis");

    // 3 codebooks:
    // - Book 0: scalar classbook (2 entries, lengths [1, 1])
    // - Book 1: 1-D VQ codebook for Floor 0 LSP angles (entries = max(order, 2), lookup_type = 2)
    // - Book 2: 1-D VQ codebook for residue excitation (+0.5 and -0.5)
    setup.write(2, 8); // codebook_count - 1 = 2 (3 codebooks)

    // Book 0: scalar 2-entry
    setup.write_bytes(&[0x42, 0x43, 0x56]);
    setup.write(1, 16);
    setup.write(2, 24);
    setup.write(0, 1);
    setup.write(0, 1);
    setup.write(0, 5);
    setup.write(0, 5);
    setup.write(0, 4); // lookup_type = 0

    // Book 1: 1-D VQ codebook holding incremental LSP deltas (`lsp_angles[k] - lsp_angles[k-1]`)
    // because Floor 0 accumulates `last` across consecutive 1-D codewords!
    let lsp_entries = lsp_angles.len().max(2);
    setup.write_bytes(&[0x42, 0x43, 0x56]);
    setup.write(1, 16); // dimensions = 1
    setup.write(lsp_entries as u64, 24);
    setup.write(0, 1);
    setup.write(0, 1);
    // Uniform length: ilog(lsp_entries - 1), e.g. 1 bit for 2 entries, 2 bits for 3..=4 entries
    let cw_len = (32 - ((lsp_entries as u32 - 1).leading_zeros())).max(1) as u8;
    let total_slots = 1usize << cw_len;
    // Pad unused entries if lsp_entries < 2^cw_len? Easier: use exact power-of-2 entries!
    let pow2_entries = total_slots;
    // Re-do Book 1 with exact `pow2_entries` so every length-`cw_len` codeword is a complete tree:
    let mut setup = BitWriter::new();
    setup.write(5, 8);
    setup.write_bytes(b"vorbis");
    setup.write(2, 8); // 3 codebooks

    // Book 0:
    setup.write_bytes(&[0x42, 0x43, 0x56]);
    setup.write(1, 16);
    setup.write(2, 24);
    setup.write(0, 1);
    setup.write(0, 1);
    setup.write(0, 5);
    setup.write(0, 5);
    setup.write(0, 4);

    // Book 1 (exact `pow2_entries`, each length `cw_len`, lookup_type = 2):
    setup.write_bytes(&[0x42, 0x43, 0x56]);
    setup.write(1, 16);
    setup.write(pow2_entries as u64, 24);
    setup.write(0, 1);
    setup.write(0, 1);
    for _ in 0..pow2_entries {
        setup.write(u64::from(cw_len - 1), 5);
    }
    setup.write(2, 4); // lookup_type = 2
    setup.write(u64::from(float32_pack(0.0)), 32); // minimum_value = 0.0
    let step = std::f32::consts::PI / 60000.0;
    setup.write(u64::from(float32_pack(step)), 32); // delta_value = pi / 60000
    setup.write(15, 4); // value_bits = 16
    setup.write(0, 1); // sequence_p = 0
    for idx in 0..pow2_entries {
        let delta_angle = if idx < lsp_angles.len() {
            let prev = if idx == 0 { 0.0 } else { lsp_angles[idx - 1] };
            (lsp_angles[idx] - prev).max(0.0)
        } else {
            0.0
        };
        let q = (delta_angle / step).round().clamp(0.0, 65535.0) as u64;
        setup.write(q, 16);
    }

    // Book 2: 2-entry 1-D VQ codebook for residue: entry 0 = +0.5, entry 1 = -0.5
    setup.write_bytes(&[0x42, 0x43, 0x56]);
    setup.write(1, 16);
    setup.write(2, 24);
    setup.write(0, 1);
    setup.write(0, 1);
    setup.write(0, 5); // length 1
    setup.write(0, 5); // length 1
    setup.write(2, 4); // lookup_type = 2
    setup.write(u64::from(float32_pack(-0.5)), 32); // min = -0.5
    setup.write(u64::from(float32_pack(1.0)), 32); // delta = 1.0
    setup.write(0, 4); // value_bits = 1
    setup.write(0, 1); // sequence_p = 0
    setup.write(1, 1); // entry 0 -> -0.5 + 1*1.0 = +0.5
    setup.write(0, 1); // entry 1 -> -0.5 + 0*1.0 = -0.5

    // time domain transforms
    setup.write(0, 6);
    setup.write(0, 16);

    // 1 Floor of type 0!
    setup.write(0, 6);
    setup.write(0, 16); // floor_type = 0
    setup.write(u64::from(order), 8); // floor0_order
    setup.write(44100, 16); // floor0_rate
    setup.write(64, 16); // floor0_bark_map_size
    setup.write(u64::from(amp_bits), 6); // floor0_amplitude_bits
    setup.write(100, 8); // floor0_amplitude_offset = 100 dB
    setup.write(0, 4); // floor0_number_of_books - 1 = 0 (1 book -> ilog(1) = 1 bit!)
    setup.write(1, 8); // book_list[0] = Book 1

    // 1 Residue (type 1, begin=0, end=4, part_size=4, 1 classification using Book 2 in pass 0)
    setup.write(0, 6);
    setup.write(1, 16); // residue_type = 1
    setup.write(0, 24); // begin = 0
    setup.write(4, 24); // end = 4
    setup.write(3, 24); // part_size - 1 = 3 (part_size = 4)
    setup.write(0, 6); // classifications - 1 = 0 (1 class)
    setup.write(0, 8); // classbook = Book 0
    setup.write(1, 3); // cascade[0] = 1 (pass 0 active)
    setup.write(0, 1); // high_bits = 0
    setup.write(2, 8); // residue_books[0][0] = Book 2

    // 1 Mapping
    setup.write(0, 6);
    setup.write(0, 16);
    setup.write(0, 1);
    setup.write(0, 1);
    setup.write(0, 2);
    setup.write(0, 8);
    setup.write(0, 8);
    setup.write(0, 8);

    // 1 Mode (blockflag = 0)
    setup.write(0, 6);
    setup.write(0, 1);
    setup.write(0, 16);
    setup.write(0, 16);
    setup.write(0, 8);
    setup.write(1, 1);
    let setup_bytes = setup.finish();

    // Build 3 audio packets:
    let mut pkt = BitWriter::new();
    pkt.write(0, 1); // audio packet (mode 0 = 0 bits)
    pkt.write(amp_raw, amp_bits); // Floor 0 amplitude
    if amp_raw > 0 {
        pkt.write(0, 1); // booknumber = 0 (ilog(1) = 1 bit)
        for idx in 0..usize::from(order) {
            // Canonical Huffman code for symbol `idx` in uniform tree of depth `cw_len`
            // (Vorbis transmits Huffman codewords bit-reversed / MSB-first of canonical value):
            let mut code = 0u64;
            for b in 0..cw_len {
                if (idx >> (cw_len - 1 - b)) & 1 != 0 {
                    code |= 1 << b;
                }
            }
            pkt.write(code, cw_len);
        }
        // Residue: 1 partition -> classbook Book 0 codeword 0 (1 bit `0`), then 4 scalars from Book 2
        pkt.write(0, 1); // class 0
        pkt.write(0, 1); // +0.5
        pkt.write(1, 1); // -0.5
        pkt.write(0, 1); // +0.5
        pkt.write(1, 1); // -0.5
    }
    let audio_pkt = pkt.finish();

    let mut ogg = Vec::new();
    ogg.extend_from_slice(&make_ogg_page(0x02, 0, 7, 0, &[&ident]));
    ogg.extend_from_slice(&make_ogg_page(0x00, 0, 7, 1, &[&comment, &setup_bytes]));
    ogg.extend_from_slice(&make_ogg_page(
        0x04,
        64,
        7,
        2,
        &[&audio_pkt, &audio_pkt, &audio_pkt],
    ));
    ogg
}

#[test]
fn floor0_even_odd_and_zero_order_streams_decode_cleanly_and_consistently() {
    use std::f32::consts::PI;

    // 1. Even order m = 2 unit all-pass filter (omega = [pi/3, 2*pi/3]) at max amplitude ->
    //    linear_floor_value == 1.0 across all Bark bins!
    let even_max = build_floor0_stream(2, &[PI / 3.0, 2.0 * PI / 3.0], 16, 65535);
    let (ch, rate, pcm_max) = decode_memory(&even_max).unwrap();
    assert_eq!((ch, rate, pcm_max.len()), (1, 44100, 64));
    let peak_max = pcm_max.iter().map(|&s| i32::from(s).abs()).max().unwrap();
    assert!(
        peak_max > 2000,
        "expected audible non-zero Floor 0 signal, got peak {peak_max}"
    );

    // Half amplitude (-50 dB with offset = 100 dB -> 10^(-50/20) ~= 0.003162x amplitude):
    let even_attenuated = build_floor0_stream(2, &[PI / 3.0, 2.0 * PI / 3.0], 16, 32768);
    let (_, _, pcm_att) = decode_memory(&even_attenuated).unwrap();
    let peak_att = pcm_att.iter().map(|&s| i32::from(s).abs()).max().unwrap();
    assert!(
        peak_att > 0 && peak_att * 100 < peak_max,
        "expected ~-50 dB attenuation: {peak_att} vs {peak_max}"
    );

    // 2. Odd order m = 3 unit all-pass filter (omega = [pi/4, pi/2, 3*pi/4]) AND >32-bit amplitude!
    let odd_stream = build_floor0_stream(
        3,
        &[PI / 4.0, PI / 2.0, 3.0 * PI / 4.0],
        40,
        (1u64 << 40) - 1,
    );
    let (_, _, pcm_odd) = decode_memory(&odd_stream).unwrap();
    assert_eq!(pcm_odd.len(), 64);
    // Unit all-pass filter for m=3 at max amplitude must produce virtually identical gain to m=2!
    for (a, b) in pcm_max.iter().zip(&pcm_odd) {
        assert!((i32::from(*a) - i32::from(*b)).abs() <= 2, "{a} vs {b}");
    }

    // 3. Order m = 0 Floor 0 stream:
    let zero_order = build_floor0_stream(0, &[], 8, 255);
    let (_, _, pcm_zero_order) = decode_memory(&zero_order).unwrap();
    assert_eq!(pcm_zero_order.len(), 64);
    assert!(pcm_zero_order.iter().any(|&s| s != 0));

    // 4. Amplitude == 0 (unused channel -> exact digital silence):
    let silent = build_floor0_stream(2, &[PI / 3.0, 2.0 * PI / 3.0], 16, 0);
    let (_, _, pcm_silent) = decode_memory(&silent).unwrap();
    assert!(pcm_silent.iter().all(|&s| s == 0));

    // 5. Verify VorbisPush agrees 100% bit-for-bit with Vorbis::open on Floor 0!
    let mut pull = Vorbis::open(&odd_stream).unwrap();
    let mut pull_floats = Vec::new();
    while pull.get_frame_float() > 0 {
        pull_floats.extend_from_slice(pull.frame(0));
    }
    let (mut push, mut pos) = VorbisPush::open(&odd_stream).unwrap();
    let mut push_floats = Vec::new();
    while pos < odd_stream.len() {
        let step = push.decode_frame(&odd_stream[pos..]);
        assert!(step.bytes_used > 0);
        pos += step.bytes_used;
        if step.samples > 0 {
            push_floats.extend_from_slice(push.frame(0));
        }
    }
    assert_eq!(pull_floats, push_floats);
}
