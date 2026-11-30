#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use rustb_vorbis::{Pi, VorbisPacketDecoder};

fn take_chunk<'a>(cursor: &mut &'a [u8]) -> Option<&'a [u8]> {
    if cursor.len() < 2 {
        return None;
    }
    let len = usize::from(u16::from_le_bytes([cursor[0], cursor[1]]));
    *cursor = &cursor[2..];
    let n = len.min(cursor.len());
    let (head, tail) = cursor.split_at(n);
    *cursor = tail;
    Some(head)
}

fuzz_target!(|data: &[u8]| {
    let mut rest = data;
    let pi = match rest.first().copied().unwrap_or(0) % 3 {
        0 => Pi::Double,
        1 => Pi::Float,
        _ => Pi::FloatCpp,
    };
    let Some(ident) = take_chunk(&mut rest) else {
        return;
    };
    let Some(comment) = take_chunk(&mut rest) else {
        return;
    };
    let Some(setup) = take_chunk(&mut rest) else {
        return;
    };

    let Ok(mut decoder) = VorbisPacketDecoder::from_headers_with_pi(ident, comment, setup, pi)
    else {
        return;
    };

    let info = decoder.info();
    assert!((1..=rustb_vorbis::MAX_CHANNELS).contains(&info.channels));
    let _ = decoder.vendor_str();
    let _ = decoder.comment_tags().count();

    let mut pcm = [0i16; 1024];
    let mut idx = 0usize;
    while let Some(pkt) = take_chunk(&mut rest) {
        if idx == 4 {
            decoder.reset_after_seek();
        }
        if idx % 2 == 0 {
            if let Ok(frame) = decoder.decode_packet(pkt) {
                assert_eq!(frame.len(), info.channels);
                assert!(frame.samples() <= info.max_frame_size);
                for ch_slice in frame {
                    assert_eq!(ch_slice.len(), frame.samples());
                }
            }
        } else {
            let _ = decoder.decode_packet_short_interleaved(2, pkt, &mut pcm);
        }
        idx += 1;
        if idx >= 64 {
            break;
        }
    }
});
