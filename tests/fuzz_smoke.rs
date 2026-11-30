//! Deterministic in-tree fuzz-smoke and `no_std`-compatible API invariant tests.
//!
//! Feeds 600+ adversarial, truncated, bit-flipped, spliced, header-corrupted, and pseudo-random
//! inputs into `Vorbis`, `VorbisPush`, `VorbisPacketDecoder`, and (when enabled) `ogg_nrp`
//! `VorbisHeaderUnpacker` to continuously exercise the `cargo-fuzz` harness logic on stable Rust.

#![forbid(unsafe_code)]

use rustb_vorbis::{Pi, Vorbis, VorbisError, VorbisPacketDecoder, VorbisPush, decode_memory};

/// Deterministic `SplitMix64` PRNG for reproducible fuzz-smoke inputs.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

fn assert_core_error<E: core::error::Error>(err: &E) -> usize {
    assert!(err.source().is_none());
    format!("{err}").len()
}

fn exercise_ogg_bytes(data: &[u8], pi: Pi) {
    if let Ok(mut vorbis) = Vorbis::open_with_pi(data, pi) {
        let info = vorbis.info();
        assert!((1..=rustb_vorbis::MAX_CHANNELS).contains(&info.channels));
        let _ = vorbis.vendor_str();
        let _ = vorbis.comment_tags().count();
        let len = vorbis.stream_length_in_samples();

        let mut i16_buf = [0i16; 512];
        let mut f32_buf = [0.0f32; 512];
        for _ in 0..16 {
            if vorbis.get_samples_short_interleaved(2, &mut i16_buf) == 0 {
                break;
            }
        }
        for target in [0, len / 2, len, len.wrapping_add(3)] {
            let _ = vorbis.seek(target);
            let _ = vorbis.get_samples_float_interleaved(1, &mut f32_buf);
            let _ = vorbis.seek_frame(target);
            let _ = vorbis.get_frame_float();
            for ch in 0..info.channels {
                assert!(vorbis.frame(ch).len() <= info.max_frame_size * 2);
            }
        }
        let _ = vorbis.seek_start();
    }

    #[cfg(feature = "std")]
    if let Ok(mut file_vorbis) = Vorbis::open_file_section_bounded(
        std::io::Cursor::new(data),
        u32::try_from(data.len()).unwrap_or(u32::MAX),
    ) {
        let mut pcm = [0i16; 256];
        for _ in 0..8 {
            if file_vorbis.get_samples_short_interleaved(1, &mut pcm) == 0 {
                break;
            }
        }
    }

    let chunk = 53usize;
    let mut avail = chunk.min(data.len());
    let opened = loop {
        match VorbisPush::open_with_pi(&data[..avail], pi) {
            Err(VorbisError::NeedMoreData) if avail < data.len() => {
                avail = (avail + chunk).min(data.len());
            }
            other => break other,
        }
    };
    if let Ok((mut push, mut pos)) = opened {
        let info = push.info();
        let mut steps = 0usize;
        while steps < 128 && pos <= avail {
            steps += 1;
            if steps == 10 {
                push.flush();
            }
            let step = push.decode_frame(&data[pos..avail]);
            if step.bytes_used == 0 {
                assert_eq!(step.samples, 0);
                if avail == data.len() {
                    break;
                }
                avail = (avail + chunk).min(data.len());
                continue;
            }
            for ch in 0..info.channels {
                assert_eq!(push.frame(ch).len(), step.samples);
            }
            pos += step.bytes_used;
        }
    }

    #[cfg(feature = "ogg")]
    {
        use ogg_nrp::OggDemuxer;
        use rustb_vorbis::VorbisHeaderUnpacker;

        let mut demux = OggDemuxer::new();
        demux.write(data);
        let mut unpacker = VorbisHeaderUnpacker::with_pi(pi);
        let mut dec: Option<VorbisPacketDecoder> = None;
        let mut count = 0usize;
        while let Some((_, pkt_out)) = demux.next_packet() {
            let Some(pkt) = pkt_out.into_packet() else {
                continue;
            };
            if let Some(d) = dec.as_mut() {
                let _ = d.decode_ogg_packet(&pkt);
            } else if let Ok(Some(d)) = unpacker.feed_header(&pkt) {
                dec = Some(d);
            }
            count += 1;
            if count >= 64 {
                break;
            }
        }
    }
}

fn exercise_packet_decoder(
    ident: &[u8],
    comment: &[u8],
    setup: &[u8],
    packets: &[Vec<u8>],
    pi: Pi,
) {
    let Ok(mut decoder) = VorbisPacketDecoder::from_headers_with_pi(ident, comment, setup, pi)
    else {
        return;
    };
    let info = decoder.info();
    assert!((1..=rustb_vorbis::MAX_CHANNELS).contains(&info.channels));
    let mut i16_buf = [0i16; 512];
    for (idx, pkt) in packets.iter().enumerate() {
        if idx == 2 {
            decoder.reset_after_seek();
        }
        if let Ok(frame) = decoder.decode_packet(pkt) {
            assert_eq!(frame.len(), info.channels);
            assert!(frame.samples() <= info.max_frame_size);
            for ch in frame {
                assert_eq!(ch.len(), frame.samples());
            }
        }
        let _ = decoder.decode_packet_short_interleaved(2, pkt, &mut i16_buf);
    }
}

#[test]
fn core_error_and_in_memory_decoders_work_unconditionally() {
    assert!(assert_core_error(&VorbisError::InvalidSetup) > 0);
    assert!(assert_core_error(&VorbisError::NeedMoreData) > 0);

    let ogg = rustb_vorbis::__doctest_tiny_ogg();
    let (ch, rate, samples) = decode_memory(&ogg).unwrap();
    assert_eq!((ch, rate, samples.len()), (1, 44100, 64));

    // Also verify real corpus decode + seek works across both `std` and `--no-default-features`.
    let stereo = std::fs::read(format!(
        "{}/tests/data/stereo_48k_q5.ogg",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let mut vorbis = Vorbis::open(&stereo).unwrap();
    assert_eq!(vorbis.stream_length_in_samples(), 48000);
    vorbis.seek(24_000).unwrap();
    let mut buf = [0i16; 256];
    assert_eq!(vorbis.get_samples_short_interleaved(2, &mut buf), 128);
}

#[test]
fn deterministic_fuzz_smoke_600_plus_inputs() {
    let mut rng = Rng::new(0x2026_1123_5eed_cafe);
    let mut total_inputs = 0usize;

    let base_ogg = rustb_vorbis::__doctest_tiny_ogg();
    let stereo_ogg = std::fs::read(format!(
        "{}/tests/data/mono_tiny.ogg",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let (base_ident, base_comment, base_setup, base_packets) =
        rustb_vorbis::__doctest_tiny_packets();

    let pis = [Pi::Double, Pi::Float, Pi::FloatCpp];

    // 1. Every prefix truncation of `base_ogg` (160+ inputs).
    for cut in 0..=base_ogg.len() {
        exercise_ogg_bytes(&base_ogg[..cut], pis[cut % 3]);
        total_inputs += 1;
    }

    // 2. 250 bit-flipped, byte-overwritten, and spliced Ogg stream mutations.
    for round in 0..250usize {
        let seed_stream = if round % 2 == 0 {
            &base_ogg
        } else {
            &stereo_ogg
        };
        let mut mutated = seed_stream.clone();
        let edits = 1 + rng.next_usize(6);
        for _ in 0..edits {
            if !mutated.is_empty() {
                let idx = rng.next_usize(mutated.len());
                if rng.next_usize(2) == 0 {
                    mutated[idx] ^= 1u8 << rng.next_usize(8);
                } else {
                    mutated[idx] = rng.next_u64() as u8;
                }
            }
        }
        if round % 7 == 0 {
            // Splice garbage or duplicate a page slice.
            let extra_len = rng.next_usize(96);
            let mut extra = vec![0u8; extra_len];
            rng.fill_bytes(&mut extra);
            mutated.extend_from_slice(&extra);
        }
        exercise_ogg_bytes(&mutated, pis[round % 3]);
        total_inputs += 1;
    }

    // 3. 150 raw packet decoder header/packet mutations & truncations.
    for round in 0..150usize {
        let mut ident = base_ident.clone();
        let mut comment = base_comment.clone();
        let mut setup = base_setup.clone();
        let mut packets = base_packets.clone();

        match round % 4 {
            0 => {
                let idx = rng.next_usize(ident.len());
                ident[idx] ^= 1u8 << rng.next_usize(8);
            }
            1 => {
                if round % 8 == 1 {
                    comment.truncate(rng.next_usize(comment.len()));
                } else {
                    let idx = rng.next_usize(comment.len());
                    comment[idx] = rng.next_u64() as u8;
                }
            }
            2 => {
                if round % 12 == 2 {
                    setup.truncate(rng.next_usize(setup.len()));
                } else {
                    for _ in 0..=rng.next_usize(3) {
                        let idx = rng.next_usize(setup.len());
                        setup[idx] ^= 1u8 << rng.next_usize(8);
                    }
                }
            }
            _ => {
                for pkt in &mut packets {
                    if rng.next_usize(2) == 0 && !pkt.is_empty() {
                        let idx = rng.next_usize(pkt.len());
                        pkt[idx] = rng.next_u64() as u8;
                    } else {
                        let mut rand_pkt = vec![0u8; rng.next_usize(48)];
                        rng.fill_bytes(&mut rand_pkt);
                        *pkt = rand_pkt;
                    }
                }
            }
        }
        exercise_packet_decoder(&ident, &comment, &setup, &packets, pis[round % 3]);
        total_inputs += 1;
    }

    // 4. 100 purely random & OggS-prefixed synthetic adversarial inputs.
    for round in 0..100usize {
        let len = rng.next_usize(512);
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);
        if round % 2 == 0 && buf.len() >= 28 {
            buf[0..4].copy_from_slice(b"OggS");
            buf[4] = 0;
        }
        exercise_ogg_bytes(&buf, pis[round % 3]);
        total_inputs += 1;
    }

    assert!(
        total_inputs >= 600,
        "expected >= 600 fuzz-smoke inputs, ran {total_inputs}"
    );
}
