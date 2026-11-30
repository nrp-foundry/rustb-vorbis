//! End-to-end packet-level Vorbis decoding example using `ogg_nrp` and `rustb-vorbis`.
//!
//! Demonstrates two container-demuxed workflows:
//! 1. Demuxing an Ogg container with [`ogg_nrp::OggDemuxer`], unpacking the three Vorbis headers
//!    via [`rustb_vorbis::VorbisHeaderUnpacker`], inspecting metadata, and decoding audio packets
//!    with [`rustb_vorbis::VorbisPacketDecoder::decode_ogg_packet`].
//! 2. Feeding raw container-agnostic `(ident, comment, setup)` headers and audio packets directly
//!    to [`rustb_vorbis::VorbisPacketDecoder::from_headers`] (suitable for WebM/Matroska or custom
//!    game archives), including post-seek state reset via `reset_after_seek`.
//!
//! Run with:
//!
//! ```sh
//! cargo run --example packet_decode --features ogg -- [file.ogg ...]
//! ```

#![forbid(unsafe_code)]

use ogg_nrp::OggDemuxer;
use rustb_vorbis::{VorbisError, VorbisHeaderUnpacker, VorbisPacketDecoder};

/// Summary statistics gathered while decoding a logical Vorbis stream.
#[derive(Debug)]
struct StreamSummary {
    serial: i32,
    channels: usize,
    sample_rate: u32,
    vendor: String,
    tag_count: usize,
    audio_packets: usize,
    total_samples_per_channel: usize,
    peak_abs: f32,
}

/// Demuxes `ogg_bytes` with `ogg_nrp::OggDemuxer` and decodes the first Vorbis stream found.
fn decode_demuxed_ogg(ogg_bytes: &[u8]) -> Result<StreamSummary, VorbisError> {
    let mut demuxer = OggDemuxer::new();
    demuxer.write(ogg_bytes);

    let mut unpacker = VorbisHeaderUnpacker::new();
    let mut decoder: Option<VorbisPacketDecoder> = None;
    let mut vorbis_serial: Option<i32> = None;
    let mut audio_packets = 0usize;
    let mut total_samples_per_channel = 0usize;
    let mut peak_abs = 0.0f32;

    while let Some((serial, pkt_out)) = demuxer.next_packet() {
        let Some(pkt) = pkt_out.into_packet() else {
            continue;
        };

        if vorbis_serial.is_none() {
            if !VorbisHeaderUnpacker::is_vorbis_bos(&pkt) {
                // Skip non-Vorbis logical streams (e.g. Theora video in an `.ogv` file).
                continue;
            }
            vorbis_serial = Some(serial);
        }
        if Some(serial) != vorbis_serial {
            continue;
        }

        if let Some(dec) = decoder.as_mut() {
            let frame = dec.decode_ogg_packet(&pkt)?;
            audio_packets += 1;
            total_samples_per_channel += frame.samples();
            for channel_samples in frame {
                for &sample in channel_samples {
                    peak_abs = peak_abs.max(sample.abs());
                }
            }
        } else if let Some(dec) = unpacker.feed_header(&pkt)? {
            decoder = Some(dec);
        }
    }

    let dec = decoder.ok_or(VorbisError::InvalidFirstPage)?;
    let info = dec.info();
    let vendor = dec.vendor_str().unwrap_or("<non-utf8>").to_owned();
    let tag_count = dec.comment_tags().count();

    Ok(StreamSummary {
        serial: vorbis_serial.unwrap_or(0),
        channels: info.channels,
        sample_rate: info.sample_rate,
        vendor,
        tag_count,
        audio_packets,
        total_samples_per_channel,
        peak_abs,
    })
}

/// Demonstrates container-agnostic raw packet decoding and `reset_after_seek`.
fn run_raw_packet_demo() -> Result<(), VorbisError> {
    let (ident, comment, setup, packets) = rustb_vorbis::__doctest_tiny_packets();
    let mut decoder = VorbisPacketDecoder::from_headers(&ident, &comment, &setup)?;
    let info = decoder.info();

    let mut interleaved = vec![0i16; info.max_frame_size * info.channels];
    let mut decoded_frames = 0usize;
    for packet in &packets {
        let samples = decoder.decode_packet_i16_interleaved(packet, &mut interleaved)?;
        decoded_frames += samples;
    }

    // Simulate an external container seek: clear MDCT overlap-add state and re-prime cleanly.
    decoder.reset_after_seek();
    let priming = decoder.decode_packet(&packets[0])?;
    assert_eq!(priming.samples(), 0);
    let post_seek = decoder.decode_packet(&packets[1])?;

    println!(
        "Raw packet demo: {} ch @ {} Hz, {} initial samples, {} post-seek samples",
        info.channels,
        info.sample_rate,
        decoded_frames,
        post_seek.samples()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn core::error::Error>> {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        let demo_ogg = rustb_vorbis::__doctest_tiny_ogg();
        let summary = decode_demuxed_ogg(&demo_ogg)?;
        println!(
            "Demuxed in-memory Ogg (serial 0x{:08x}): {} ch @ {} Hz, vendor={:?}, {} tag(s), \
             {} audio packets -> {} samples/ch (peak {:.4})",
            summary.serial as u32,
            summary.channels,
            summary.sample_rate,
            summary.vendor,
            summary.tag_count,
            summary.audio_packets,
            summary.total_samples_per_channel,
            summary.peak_abs,
        );
        run_raw_packet_demo()?;
    } else {
        for path in &paths {
            let bytes = std::fs::read(path)?;
            let summary = decode_demuxed_ogg(&bytes)?;
            println!(
                "{path} (serial 0x{:08x}): {} ch @ {} Hz, vendor={:?}, {} tag(s), \
                 {} audio packets -> {} samples/ch (peak {:.4})",
                summary.serial as u32,
                summary.channels,
                summary.sample_rate,
                summary.vendor,
                summary.tag_count,
                summary.audio_packets,
                summary.total_samples_per_channel,
                summary.peak_abs,
            );
        }
    }
    Ok(())
}
