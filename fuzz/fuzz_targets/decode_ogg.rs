#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use rustb_vorbis::{Pi, Vorbis, VorbisError, VorbisPush};
use std::io::Cursor;

fuzz_target!(|data: &[u8]| {
    let pi = match data.first().copied().unwrap_or(0) % 3 {
        0 => Pi::Double,
        1 => Pi::Float,
        _ => Pi::FloatCpp,
    };

    // 1. Pull decoder over in-memory slice + bounded frame decoding + seeking + downmix.
    if let Ok(mut vorbis) = Vorbis::open_with_pi(data, pi) {
        let info = vorbis.info();
        assert!((1..=rustb_vorbis::MAX_CHANNELS).contains(&info.channels));
        let _ = vorbis.vendor_str();
        let _ = vorbis.comment_tags().count();
        let len = vorbis.stream_length_in_samples();

        let mut i16_buf = [0i16; 512];
        let mut f32_buf = [0.0f32; 512];
        for _ in 0..32 {
            if vorbis.get_samples_short_interleaved(2, &mut i16_buf) == 0 {
                break;
            }
        }
        for target in [0, len / 2, len, len.wrapping_add(1)] {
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

    // 2. Pull decoder over seekable reader + bounded section.
    if let Ok(mut file_vorbis) = Vorbis::open_file_section_bounded(
        Cursor::new(data),
        u32::try_from(data.len()).unwrap_or(u32::MAX),
    ) {
        let mut pcm = [0i16; 256];
        for _ in 0..16 {
            if file_vorbis.get_samples_short_interleaved(1, &mut pcm) == 0 {
                break;
            }
        }
    }

    // 3. Push decoder with small chunks and mid-stream resync flush.
    let chunk = 73usize;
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
        while steps < 256 && pos <= avail {
            steps += 1;
            if steps == 12 {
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
});
