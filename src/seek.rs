//! Finding pages, the stream's length and seeking (`stb_vorbis`'s `vorbis_find_page` ..
//! `stb_vorbis_stream_length_in_seconds`).

use crate::decode::{PacketStart, vorbis_decode_initial};
use crate::io::{OGG_PAGE_HEADER, ProbedPage};
use crate::{Vorbis, VorbisError};

const CRC32_POLY: u32 = 0x04c1_1db7; // from spec

const CRC_TABLE: [u32; 256] = crc32_init();

const fn crc32_init() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut s = (i as u32) << 24;
        let mut j = 0;
        while j < 8 {
            s = (s << 1) ^ (if s >= (1u32 << 31) { CRC32_POLY } else { 0 });
            j += 1;
        }
        table[i] = s;
        i += 1;
    }
    table
}

#[inline]
pub(crate) fn crc32_update(crc: u32, byte: u8) -> u32 {
    (crc << 8) ^ CRC_TABLE[usize::from(byte) ^ (crc >> 24) as usize]
}

/// What `vorbis_find_page` found: where the page ends and whether it is the stream's last.
struct FoundPage {
    end: u32,
    last: bool,
}

/// How `seek_to_sample_coarse`'s search ended.
enum Search {
    /// The decoder is at the start of the packet to decode from.
    AtPacket,
    /// The seek is over, with this result.
    Over(bool),
}

impl Vorbis<'_> {
    /// Looks from here on for a page of our stream whose checksum is right, and stops at its start.
    fn vorbis_find_page(&mut self) -> Option<FoundPage> {
        let expected_serial = self.io_state.serial_number;
        let mut f = self.io();
        loop {
            if f.eof {
                return None;
            }
            let n = f.get8();
            if n == 0x4f {
                // page header candidate
                let retry_loc = f.file_offset();
                // check if we're off the end of a file_section stream
                if retry_loc.wrapping_sub(25) > f.stream_len() {
                    return None;
                }
                // check the rest of the header
                let mut i = 1;
                while i < 4 {
                    if f.get8() != OGG_PAGE_HEADER[i] {
                        break;
                    }
                    i += 1;
                }
                if f.eof {
                    return None;
                }
                if i == 4 {
                    let mut header = [0u8; 27];
                    header[..4].copy_from_slice(&OGG_PAGE_HEADER);
                    for byte in &mut header[4..] {
                        *byte = f.get8();
                    }
                    if f.eof {
                        return None;
                    }
                    if header[4] == 0 {
                        let serial =
                            u32::from_le_bytes([header[14], header[15], header[16], header[17]]);
                        let goal =
                            u32::from_le_bytes([header[22], header[23], header[24], header[25]]);
                        header[22..26].fill(0);
                        let mut crc = 0u32;
                        for &byte in &header {
                            crc = crc32_update(crc, byte);
                        }
                        let mut len = 0u32;
                        for _ in 0..header[26] {
                            let s = f.get8();
                            crc = crc32_update(crc, s);
                            len += u32::from(s);
                        }
                        if len != 0 && f.eof {
                            return None;
                        }
                        for _ in 0..len {
                            crc = crc32_update(crc, f.get8());
                        }
                        if crc == goal {
                            let end = f.file_offset();
                            if expected_serial.is_some_and(|expected| serial != expected) {
                                // Valid Ogg page belonging to another multiplexed/chained stream:
                                // jump straight to its end and keep looking.
                                f.set_file_offset(end);
                                continue;
                            }
                            if expected_serial.is_some()
                                && (header[5] & 0x02 != 0)
                                && retry_loc.wrapping_sub(1) > 0
                            {
                                // Chained stream reusing the same serial number: do not cross BOS.
                                return None;
                            }
                            let found = FoundPage {
                                end,
                                last: header[5] & 0x04 != 0,
                            };
                            f.set_file_offset(retry_loc.wrapping_sub(1));
                            return Some(found);
                        }
                    }
                }
                // not a valid page, so rewind and look for next one
                f.set_file_offset(retry_loc);
            }
        }
    }

    /// Reads the header of the next page of our stream here, and stays at its start.
    fn get_seek_page_info(&mut self) -> Option<ProbedPage> {
        let expected_serial = self.io_state.serial_number;
        let mut f = self.io();
        loop {
            let page_start = f.file_offset();

            let mut header = [0u8; 27];
            if !f.getn(&mut header) {
                return None;
            }
            if header[..4] != OGG_PAGE_HEADER {
                return None;
            }
            let mut lacing = [0u8; 255];
            let lacing = &mut lacing[..usize::from(header[26])];
            if !f.getn(lacing) && !lacing.is_empty() {
                return None;
            }

            let len: u32 = lacing.iter().map(|&segment| u32::from(segment)).sum();
            let page_end = page_start.wrapping_add(27 + u32::from(header[26]) + len);
            let serial = u32::from_le_bytes([header[14], header[15], header[16], header[17]]);

            if expected_serial.is_some_and(|expected| serial != expected) {
                if !f.set_file_offset(page_end) {
                    return None;
                }
                continue;
            }

            let page = ProbedPage {
                page_start,
                page_end,
                last_decoded_sample: u32::from_le_bytes([
                    header[6], header[7], header[8], header[9],
                ]),
            };

            f.set_file_offset(page_start);
            return Some(page);
        }
    }

    /// rarely used function to seek back to the preceding page while finding the
    /// start of a packet
    fn go_to_page_before(&mut self, limit_offset: u32) -> bool {
        let first = self.setup.first_audio_page_offset;
        let previous_safe = if limit_offset >= 65536 && limit_offset - 65536 >= first {
            limit_offset - 65536
        } else {
            first
        };

        self.io().set_file_offset(previous_safe);

        while let Some(found) = self.vorbis_find_page() {
            if found.end >= limit_offset && self.file_offset() < limit_offset {
                return true;
            }
            self.io().set_file_offset(found.end);
        }

        false
    }

    /// implements the search logic for finding a page and starting decoding.
    fn seek_to_sample_coarse(&mut self, sample_number: u32) -> bool {
        let stream_length = self.stream_length_in_samples();
        if stream_length == 0 {
            return self.io().error(VorbisError::SeekWithoutLength);
        }
        if sample_number > stream_length {
            return self.io().error(VorbisError::SeekInvalid);
        }

        match self.seek_to_page(sample_number) {
            Some(Search::AtPacket) => {
                if !self.vorbis_pump_first_frame() {
                    return false;
                }
                if self.state.current_loc > sample_number {
                    return self.io().error(VorbisError::SeekFailed);
                }
                true
            }
            Some(Search::Over(result)) => result,
            None => {
                self.seek_start_inner();
                self.io().error(VorbisError::SeekFailed)
            }
        }
    }

    /// The search itself; nothing is `stb_vorbis`'s `goto error`.
    fn seek_to_page(&mut self, sample_number: u32) -> Option<Search> {
        let mut offset = 0.0f64;
        let mut bytes_per_sample = 0.0f64;
        let mut probe = 0;

        let padding =
            ((self.setup.blocksize[1] as i32 - self.setup.blocksize[0] as i32) >> 2) as u32;
        let last_sample_limit = sample_number.saturating_sub(padding);

        let mut left = self.io_state.p_first;
        while left.last_decoded_sample == !0 {
            self.io().set_file_offset(left.page_end);
            left = self.get_seek_page_info()?;
        }

        let mut right = self.p_last;
        let mut mid = ProbedPage::default();

        // starting from the start is handled differently
        if last_sample_limit <= left.last_decoded_sample {
            let result = if self.seek_start_inner() {
                if self.state.current_loc > sample_number {
                    self.io().error(VorbisError::SeekFailed)
                } else {
                    true
                }
            } else {
                false
            };
            return Some(Search::Over(result));
        }

        while left.page_end != right.page_start {
            if left.page_end >= right.page_start {
                return None;
            }
            let delta = right.page_start - left.page_end;
            if delta <= 65536 {
                self.io().set_file_offset(left.page_end);
            } else {
                if probe < 2 {
                    if probe == 0 {
                        let data_bytes = f64::from(right.page_end.wrapping_sub(left.page_start));
                        bytes_per_sample = data_bytes / f64::from(right.last_decoded_sample);
                        offset = f64::from(left.page_start)
                            + bytes_per_sample
                                * f64::from(
                                    last_sample_limit.wrapping_sub(left.last_decoded_sample),
                                );
                    } else {
                        let mut error = (f64::from(last_sample_limit)
                            - f64::from(mid.last_decoded_sample))
                            * bytes_per_sample;
                        if (0.0..8000.0).contains(&error) {
                            error = 8000.0;
                        }
                        if (-8000.0..0.0).contains(&error) {
                            error = -8000.0;
                        }
                        offset += error * 2.0;
                    }

                    if offset < f64::from(left.page_end) {
                        offset = f64::from(left.page_end);
                    }
                    if offset > f64::from(right.page_start - 65536) {
                        offset = f64::from(right.page_start - 65536);
                    }

                    self.io().set_file_offset(offset as u32);
                } else {
                    self.io()
                        .set_file_offset(left.page_end.wrapping_add(delta / 2).wrapping_sub(32768));
                }

                self.vorbis_find_page()?;
            }

            loop {
                mid = self.get_seek_page_info()?;
                if mid.last_decoded_sample != !0 {
                    break;
                }
                self.io().set_file_offset(mid.page_end);
                if mid.page_start >= right.page_start {
                    return None;
                }
            }

            if mid.page_start == right.page_start {
                if probe >= 2 || delta <= 65536 {
                    break;
                }
            } else if last_sample_limit < mid.last_decoded_sample {
                right = mid;
            } else {
                left = mid;
            }

            probe += 1;
        }

        // seek back to start of the last packet
        let mut page_start = left.page_start;
        self.io().set_file_offset(page_start);
        if !self.io().start_page() {
            return Some(Search::Over(self.io().error(VorbisError::SeekFailed)));
        }
        let mut end_pos = self.io_state.end_seg_with_known_loc;
        if end_pos < 0 {
            return None;
        }

        let start_seg_with_known_loc = loop {
            let mut i = end_pos;
            while i > 0 {
                if self.io_state.segments[(i - 1) as usize] != 255 {
                    break;
                }
                i -= 1;
            }

            if i > 0 || self.io_state.page_flag & 1 == 0 {
                break i;
            }

            if !self.go_to_page_before(page_start) {
                return None;
            }

            page_start = self.file_offset();
            if !self.io().start_page() {
                return None;
            }
            end_pos = self.io_state.segment_count - 1;
        };

        // prepare to start decoding
        self.state.current_loc_valid = false;
        self.io_state.last_seg = false;
        self.io_state.valid_bits = 0;
        self.io_state.packet_bytes = 0;
        self.io_state.bytes_in_seg = 0;
        self.io_state.eos = false;
        self.state.previous_length = 0;
        self.io_state.next_seg = start_seg_with_known_loc;

        let mut skip_bytes = 0i64;
        for i in 0..start_seg_with_known_loc.max(0) as usize {
            skip_bytes += i64::from(self.io_state.segments[i]);
        }
        if skip_bytes != 0 {
            self.io().skip(skip_bytes);
        }

        Some(Search::AtPacket)
    }

    /// The same as `vorbis_decode_initial`, but rewinding the packet header bytes actually read.
    fn peek_decode_initial(&mut self) -> Option<PacketStart> {
        let mut f = IoView {
            state: &mut self.io_state,
            data: self.data,
            #[cfg(feature = "std")]
            file: self.file.as_mut(),
            #[cfg(not(feature = "std"))]
            _marker: core::marker::PhantomData,
        }
        .into_io();
        let start = vorbis_decode_initial(&mut f, &self.setup, &mut self.state)?;

        let bytes_read = f.packet_bytes;
        f.skip(-i64::from(bytes_read));
        f.bytes_in_seg = 0;
        f.packet_bytes = 0;
        f.last_seg = false;
        f.eos = false;
        if bytes_read > 0 {
            if f.next_seg == -1 {
                f.next_seg = f.segment_count - 1;
            } else {
                f.next_seg -= 1;
            }
        }
        f.valid_bits = 0;

        Some(start)
    }

    fn seek_frame_inner(&mut self, sample_number: u32) -> bool {
        if !self.seek_to_sample_coarse(sample_number) {
            return false;
        }

        let max_frame_samples =
            ((self.setup.blocksize[1] as i32 * 3 - self.setup.blocksize[0] as i32) >> 2) as u32;
        while self.state.current_loc < sample_number {
            let Some(start) = self.peek_decode_initial() else {
                return self.io().error(VorbisError::SeekFailed);
            };
            let frame_samples = (start.right_start - start.left_start) as u32;
            if self.state.current_loc.wrapping_add(frame_samples) > sample_number {
                return true; // the next frame will contain the sample
            } else if self
                .state
                .current_loc
                .wrapping_add(frame_samples)
                .wrapping_add(max_frame_samples)
                > sample_number
            {
                self.vorbis_pump_first_frame();
            } else {
                self.state.current_loc = self.state.current_loc.wrapping_add(frame_samples);
                self.state.previous_length = 0;
                let mut f = self.io();
                f.maybe_start_packet();
                f.flush_packet();
            }
        }
        if self.state.current_loc != sample_number {
            return self.io().error(VorbisError::SeekFailed);
        }
        true
    }

    fn seek_inner(&mut self, sample_number: u32) -> bool {
        if !self.seek_frame_inner(sample_number) {
            return false;
        }

        if sample_number != self.state.current_loc {
            let frame_start = self.state.current_loc;
            self.get_frame_float();
            self.state.channel_buffer_start = self
                .state
                .channel_buffer_start
                .wrapping_add(sample_number.wrapping_sub(frame_start) as i32);
        }

        true
    }

    fn seek_start_inner(&mut self) -> bool {
        let first = self.setup.first_audio_page_offset;
        self.io().set_file_offset(first);
        self.state.previous_length = 0;
        self.io_state.first_decode = true;
        self.io_state.next_seg = -1;
        self.vorbis_pump_first_frame()
    }

    /// `stb_vorbis`'s 1 or 0 as a result: the error is the one the decoder holds
    /// ([`Vorbis::take_error`] still gives it).
    fn outcome(&self, ok: bool) -> Result<(), VorbisError> {
        if ok {
            Ok(())
        } else {
            Err(self.io_state.error.unwrap_or(VorbisError::SeekFailed))
        }
    }

    /// Seeks to the frame holding a sample (`stb_vorbis_seek_frame`): the next frame decoded
    /// has it, though not as its first sample unless that is where it falls.
    /// [`Vorbis::sample_offset`] says where the frame starts.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::SeekWithoutLength`] if the stream length cannot be determined,
    /// [`VorbisError::SeekInvalid`] if `sample_number` exceeds the stream length, or
    /// [`VorbisError::SeekFailed`] if the target page/frame could not be located.
    pub fn seek_frame(&mut self, sample_number: u32) -> Result<(), VorbisError> {
        let ok = self.seek_frame_inner(sample_number);
        self.outcome(ok)
    }

    /// Seeks to a sample (`stb_vorbis_seek`): the next sample handed out is that one.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::SeekWithoutLength`] if the stream length cannot be determined,
    /// [`VorbisError::SeekInvalid`] if `sample_number` exceeds the stream length, or
    /// [`VorbisError::SeekFailed`] if the target sample could not be reached.
    pub fn seek(&mut self, sample_number: u32) -> Result<(), VorbisError> {
        let ok = self.seek_inner(sample_number);
        self.outcome(ok)
    }

    /// Goes back to the start of the stream (`stb_vorbis_seek_start`).
    ///
    /// # Errors
    ///
    /// Returns a [`VorbisError`] if rewinding to and priming the first audio packet fails.
    pub fn seek_start(&mut self) -> Result<(), VorbisError> {
        let ok = self.seek_start_inner();
        self.outcome(ok)
    }

    /// How many samples each channel has in all (`stb_vorbis_stream_length_in_samples`), found
    /// from the file's last page the first time this is asked. 0 if that can't be found.
    pub fn stream_length_in_samples(&mut self) -> u32 {
        if self.total_samples == 0 {
            let restore_offset = self.file_offset();
            let restore_eof = self.io_state.eof;
            let restore_eos = self.io_state.eos;
            let restore_flag = self.io_state.page_flag;
            self.find_total_samples();
            self.io().set_file_offset(restore_offset);
            self.io_state.eof = restore_eof;
            self.io_state.eos = restore_eos;
            self.io_state.page_flag = restore_flag;
        }
        if self.total_samples == 0xffff_ffff {
            0
        } else {
            self.total_samples
        }
    }

    fn find_total_samples(&mut self) {
        let stream_len = self.io().stream_len();
        let first = self.setup.first_audio_page_offset;
        let previous_safe = if stream_len >= 65536 && stream_len - 65536 >= first {
            stream_len - 65536
        } else {
            first
        };

        self.io().set_file_offset(previous_safe);

        let mut found_opt = self.vorbis_find_page();
        if found_opt.is_none() && previous_safe > first {
            // In a chained file where > 64 KiB of another stream follows Stream 1, fall back to
            // scanning forward from Stream 1's start to find Stream 1's EOS page.
            self.io().set_file_offset(first);
            found_opt = self.vorbis_find_page();
        }

        let Some(mut found) = found_opt else {
            self.io_state.error = Some(VorbisError::CantFindLastPage);
            self.total_samples = 0xffff_ffff;
            return;
        };

        let mut last_page_loc = self.file_offset();

        while !found.last {
            self.io().set_file_offset(found.end);
            match self.vorbis_find_page() {
                Some(next) => found = next,
                None => break,
            }
            last_page_loc = self.file_offset();
        }

        self.io().set_file_offset(last_page_loc);

        // parse the header
        let mut f = self.io();
        f.getn(&mut [0u8; 6]);
        let mut lo = f.get32();
        let hi = f.get32();
        if lo == 0xffff_ffff && hi == 0xffff_ffff {
            self.io_state.error = Some(VorbisError::CantFindLastPage);
            self.total_samples = 0xffff_ffff;
            return;
        }
        if hi != 0 {
            lo = 0xffff_fffe; // saturate
        }
        self.total_samples = lo;

        self.p_last.page_start = last_page_loc;
        self.p_last.page_end = found.end;
        self.p_last.last_decoded_sample = lo;
    }

    /// The stream's length in seconds (`stb_vorbis_stream_length_in_seconds`).
    pub fn stream_length_in_seconds(&mut self) -> f32 {
        self.stream_length_in_samples() as f32 / self.setup.sample_rate as f32
    }
}

struct IoView<'s, 'f> {
    state: &'s mut crate::io::IoState,
    data: &'s [u8],
    #[cfg(feature = "std")]
    file: Option<&'s mut crate::io::FileIo<'f>>,
    #[cfg(not(feature = "std"))]
    _marker: core::marker::PhantomData<&'f ()>,
}

impl<'s, 'f> IoView<'s, 'f> {
    fn into_io(self) -> crate::io::Io<'s, 'f> {
        crate::io::Io {
            state: self.state,
            data: self.data,
            #[cfg(feature = "std")]
            file: self.file,
            #[cfg(not(feature = "std"))]
            _marker: core::marker::PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn the_ogg_checksum() {
        let mut page = vec![
            0x4f, 0x67, 0x67, 0x53, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0,
            0, 0,
        ];
        let mut crc = 0u32;
        for &byte in &page {
            crc = crc32_update(crc, byte);
        }
        let mut slow = 0u32;
        for &byte in &page {
            slow ^= u32::from(byte) << 24;
            for _ in 0..8 {
                slow = if slow & 0x8000_0000 != 0 {
                    (slow << 1) ^ CRC32_POLY
                } else {
                    slow << 1
                };
            }
        }
        assert_eq!(crc, slow);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(CRC_TABLE[1], CRC32_POLY);
    }
}
