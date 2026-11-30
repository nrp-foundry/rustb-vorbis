//! The byte stream, Ogg pages and packets, and the bit reader (`stb_vorbis`'s `get8` .. `prep_huffman`).

use crate::VorbisError;
#[cfg(feature = "std")]
use alloc::boxed::Box;
#[cfg(feature = "std")]
use alloc::vec::Vec;
use core::ops::{Deref, DerefMut};
#[cfg(feature = "std")]
use std::io::{Read, Seek, SeekFrom};

/// "No more bits in this packet" (`stb_vorbis`'s `EOP` and `INVALID_BITS`).
pub(crate) const EOP: i32 = -1;

/// "OggS": what every Ogg page starts with.
pub(crate) const OGG_PAGE_HEADER: [u8; 4] = [0x4f, 0x67, 0x67, 0x53];

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProbedPage {
    pub page_start: u32,
    pub page_end: u32,
    pub last_decoded_sample: u32,
}

/// What a decoder reads a file on disk through: anything that can be read and searched, and
/// (so that a decoder stays something a thread can be handed) sent and shared.
#[cfg(feature = "std")]
pub(crate) trait Stream: Read + Seek + Send + Sync {}

#[cfg(feature = "std")]
impl<T: Read + Seek + Send + Sync> Stream for T {}

/// A file read as it is needed: `stb_vorbis`'s `FILE *f`, with C's `fgetc`, `fread`, `fseek`
/// and `ftell` over it.
#[cfg(feature = "std")]
pub(crate) struct FileIo<'a> {
    file: Box<dyn Stream + 'a>,
    /// Where the Vorbis data starts in the file (`f_start`).
    pub(crate) start: u32,
    /// The length the stream was opened with (`stream_len`): the rest of the file, or what
    /// the caller said.
    pub(crate) stream_len: u32,
    /// Whether reads are strictly bounded to `start + stream_len`.
    pub(crate) bounded: bool,
    /// The position in the file, as `ftell` gives it.
    pub(crate) pos: u64,
    /// Bytes of the file from `buffer_start` on, read ahead.
    buffer: Vec<u8>,
    buffer_start: u64,
    /// Where the file itself is, when that is known.
    file_pos: Option<u64>,
}

/// How much of a file is read at a time.
#[cfg(feature = "std")]
const FILE_BUFFER: usize = 16 * 1024;

#[cfg(feature = "std")]
impl<'a> FileIo<'a> {
    pub fn new(
        file: Box<dyn Stream + 'a>,
        start: u32,
        stream_len: u32,
        bounded: bool,
    ) -> FileIo<'a> {
        FileIo {
            file,
            start,
            stream_len,
            bounded,
            pos: u64::from(start),
            buffer: Vec::new(),
            buffer_start: 0,
            file_pos: None,
        }
    }

    /// Maximum file position reachable when `bounded` is enabled.
    #[inline]
    fn end_pos(&self) -> Option<u64> {
        self.bounded
            .then(|| u64::from(self.start) + u64::from(self.stream_len))
    }

    /// The bytes read ahead from the position on, without reading any more of the file.
    #[inline]
    fn buffered(&self) -> &[u8] {
        let from = self
            .pos
            .checked_sub(self.buffer_start)
            .and_then(|from| usize::try_from(from).ok());
        from.and_then(|from| self.buffer.get(from..))
            .unwrap_or_default()
    }

    /// The bytes of the buffer from the position on; reads more of the file if there are none.
    /// Nothing at the end of the file (or where the file can't be read).
    fn ahead(&mut self) -> &[u8] {
        if let Some(end) = self.end_pos() {
            if self.pos >= end {
                return &[];
            }
        }
        if self.buffered().is_empty() {
            self.buffer.clear();
            self.buffer_start = self.pos;
            let max_to_read = match self.end_pos() {
                Some(end) => FILE_BUFFER.min((end - self.pos) as usize),
                None => FILE_BUFFER,
            };
            if max_to_read == 0 {
                return &[];
            }
            if self.file_pos != Some(self.pos) {
                self.file_pos = self.file.seek(SeekFrom::Start(self.pos)).ok();
            }
            if self.file_pos == Some(self.pos) {
                self.buffer.resize(max_to_read, 0);
                let mut filled = 0;
                while filled < max_to_read {
                    match self.file.read(&mut self.buffer[filled..]) {
                        Ok(0) => break,
                        Ok(n) => filled += n,
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(_) => {
                            // (As C's stdio: what could not be read is the end of the file.)
                            self.file_pos = None;
                            break;
                        }
                    }
                }
                self.buffer.truncate(filled);
                if let Some(file_pos) = self.file_pos.as_mut() {
                    *file_pos += filled as u64;
                }
            }
        }
        &self.buffer[(self.pos - self.buffer_start) as usize..]
    }

    /// `fgetc`
    #[inline]
    fn get8(&mut self) -> Option<u8> {
        if let Some(end) = self.end_pos() {
            if self.pos >= end {
                return None;
            }
        }
        let byte = match self.buffered().first() {
            Some(&byte) => byte,
            None => self.ahead().first().copied()?,
        };
        self.pos += 1;
        Some(byte)
    }

    /// `fread(out, n, 1, f) == 1`: all of `out`, or as much as the file has and "failed".
    ///
    /// Reading nothing "fails" too: C's `fread` of one item of no bytes gives 0 items. So a
    /// page with no segments, which `stb_vorbis` reads from memory, is the end of the file to
    /// it when it reads from disk, and it is the same here.
    fn getn(&mut self, out: &mut [u8]) -> bool {
        if out.is_empty() {
            return false;
        }
        let mut done = 0;
        while done < out.len() {
            let ahead = self.ahead();
            if ahead.is_empty() {
                return false;
            }
            let n = ahead.len().min(out.len() - done);
            out[done..done + n].copy_from_slice(&ahead[..n]);
            done += n;
            self.pos += n as u64;
        }
        true
    }

    /// `fseek(f, ftell(f) + n, SEEK_SET)`, which fails and stays put before the file's start.
    fn skip(&mut self, n: i64) {
        if let Some(pos) = (self.pos as i64).checked_add(n).filter(|&pos| pos >= 0) {
            let mut pos = pos as u64;
            if let Some(end) = self.end_pos() {
                pos = pos.min(end);
            }
            self.pos = pos;
        }
    }
}

/// Outcome of reading an Ogg page header after its capture pattern.
enum PageStatus {
    /// Page belongs to our logical Vorbis stream and is ready to read.
    Accepted,
    /// Page belongs to another logical Ogg stream and its body was skipped.
    SkippedOtherSerial,
    /// Stream error, EOF, or chained stream boundary.
    Failed,
}

/// Lifetime-free byte/page/bitstream state shared by pull, push, and packet decoders.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct IoState {
    /// Offset of the next byte. A skip may put it past the end.
    pub pos: usize,
    pub eof: bool,
    /// Set once the final segment of an EOS page has been started/consumed.
    pub eos: bool,
    pub error: Option<VorbisError>,
    /// The decoder is given the file a piece at a time (`stb_vorbis`'s `push_mode`).
    pub push_mode: bool,
    /// Raw packet mode (`VorbisPacketDecoder`): `data` is a single unsegmented Vorbis packet.
    pub packet_mode: bool,
    /// Serial number of the initial Vorbis BOS page, once read.
    pub serial_number: Option<u32>,
    /// Whether the three Vorbis headers have finished parsing.
    pub headers_read: bool,

    pub p_first: ProbedPage,
    pub first_decode: bool,

    // The current page.
    pub last_page: u32,
    pub segment_count: i32,
    pub segments: [u8; 255],
    pub page_flag: u8,
    pub next_seg: i32,
    pub last_seg: bool,
    /// The segment number of the last segment of the packet being read.
    pub last_seg_which: i32,
    pub end_seg_with_known_loc: i32,
    pub known_loc_for_packet: u32,

    // The current packet and its bits.
    pub bytes_in_seg: u8,
    pub acc: u32,
    pub valid_bits: i32,
    pub packet_bytes: i32,
}

impl IoState {
    pub fn new() -> IoState {
        IoState {
            pos: 0,
            eof: false,
            eos: false,
            error: None,
            push_mode: false,
            packet_mode: false,
            serial_number: None,
            headers_read: false,
            p_first: ProbedPage::default(),
            first_decode: false,
            last_page: 0,
            segment_count: 0,
            segments: [0; 255],
            page_flag: 0,
            next_seg: 0,
            last_seg: false,
            last_seg_which: 0,
            end_seg_with_known_loc: -2,
            known_loc_for_packet: 0,
            bytes_in_seg: 0,
            acc: 0,
            valid_bits: 0,
            packet_bytes: 0,
        }
    }

    pub fn new_packet_mode() -> IoState {
        let mut state = IoState::new();
        state.packet_mode = true;
        state
    }

    pub fn reset_for_packet(&mut self) {
        self.pos = 0;
        self.eof = false;
        self.eos = false;
        self.error = None;
        self.packet_mode = true;
        self.page_flag = 0;
        self.last_seg_which = 0;
        self.end_seg_with_known_loc = -2;
        self.known_loc_for_packet = 0;
        self.bytes_in_seg = 0;
        self.acc = 0;
        self.valid_bits = 0;
        self.packet_bytes = 0;
    }
}

/// Active view combining [`IoState`] with the in-memory slice or `FileIo` stream.
pub(crate) struct Io<'s, 'f> {
    pub state: &'s mut IoState,
    /// The whole file, in push mode the bytes handed over this time, or in packet mode the
    /// raw Vorbis packet. Empty when the file is read from disk (`file`).
    pub data: &'s [u8],
    /// The file, when it is read from disk as it is needed.
    #[cfg(feature = "std")]
    pub file: Option<&'s mut FileIo<'f>>,
    #[cfg(not(feature = "std"))]
    pub _marker: core::marker::PhantomData<&'f ()>,
}

impl<'s> Io<'s, '_> {
    #[inline(always)]
    pub fn new_memory(state: &'s mut IoState, data: &'s [u8]) -> Self {
        Self {
            state,
            data,
            #[cfg(feature = "std")]
            file: None,
            #[cfg(not(feature = "std"))]
            _marker: core::marker::PhantomData,
        }
    }
}

impl Deref for Io<'_, '_> {
    type Target = IoState;

    #[inline(always)]
    fn deref(&self) -> &IoState {
        self.state
    }
}

impl DerefMut for Io<'_, '_> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut IoState {
        self.state
    }
}

impl Io<'_, '_> {
    /// Records an error and gives `stb_vorbis`'s "failed" (0).
    pub fn error(&mut self, e: VorbisError) -> bool {
        self.state.error = Some(e);
        false
    }

    pub fn stream_len(&self) -> u32 {
        #[cfg(feature = "std")]
        if let Some(file) = &self.file {
            return file.stream_len;
        }
        self.data.len() as u32
    }

    /// Whether the current packet has no unread bytes left.
    #[inline(always)]
    pub fn is_at_eop(&self) -> bool {
        if self.state.packet_mode {
            self.state.pos >= self.data.len()
        } else {
            self.state.bytes_in_seg == 0 && self.state.last_seg
        }
    }

    #[inline]
    pub fn get8(&mut self) -> u8 {
        match self.data.get(self.state.pos) {
            Some(&byte) => {
                self.state.pos += 1;
                byte
            }
            None => self.get8_slow(),
        }
    }

    /// The end of the bytes in memory: the end of the file, or a file on disk to read from.
    #[inline(never)]
    fn get8_slow(&mut self) -> u8 {
        #[cfg(feature = "std")]
        if let Some(byte) = self.file.as_mut().and_then(|file| file.get8()) {
            return byte;
        }
        self.state.eof = true;
        0
    }

    pub fn get32(&mut self) -> u32 {
        let mut x = u32::from(self.get8());
        x += u32::from(self.get8()) << 8;
        x += u32::from(self.get8()) << 16;
        x += u32::from(self.get8()) << 24;
        x
    }

    /// Fills `out` with the next bytes, or fails (and it is the end of the file) if there
    /// aren't that many. From memory a failure reads nothing; from a file on disk it reads
    /// what there is, as C's `fread` does.
    pub fn getn(&mut self, out: &mut [u8]) -> bool {
        #[cfg(feature = "std")]
        if let Some(file) = self.file.as_mut() {
            if file.getn(out) {
                return true;
            }
            self.state.eof = true;
            return false;
        }
        let end = self
            .state
            .pos
            .checked_add(out.len())
            .filter(|&end| end <= self.data.len());
        if let Some(end) = end {
            out.copy_from_slice(&self.data[self.state.pos..end]);
            self.state.pos = end;
            true
        } else {
            self.state.eof = true;
            false
        }
    }

    pub fn skip(&mut self, n: i64) {
        #[cfg(feature = "std")]
        if let Some(file) = self.file.as_mut() {
            file.skip(n);
            if let Some(end) = file.end_pos() {
                if file.pos >= end {
                    self.state.eof = true;
                }
            }
            return;
        }
        self.state.pos = (self.state.pos as i64).saturating_add(n).max(0) as usize;
        if self.state.pos >= self.data.len() {
            self.state.eof = true;
        }
    }

    pub fn set_file_offset(&mut self, loc: u32) -> bool {
        if self.state.push_mode || self.state.packet_mode {
            return false;
        }
        self.state.eof = false;
        self.state.eos = false;
        self.state.page_flag = 0;
        #[cfg(feature = "std")]
        if let Some(file) = self.file.as_mut() {
            if file.bounded && loc >= file.stream_len {
                file.pos = u64::from(file.start) + u64::from(file.stream_len);
                self.state.eof = true;
                return false;
            }
            // (C's fseek takes any place in the first 2 GB, past the end of the file too;
            // reading there is then the end of the file.)
            let mut loc = loc;
            if loc.checked_add(file.start).is_none() || loc >= 0x8000_0000 {
                loc = 0x7fff_ffff;
                self.state.eof = true;
            } else {
                loc += file.start;
            }
            file.pos = u64::from(loc);
            return true;
        }
        if loc as usize >= self.data.len() {
            self.state.pos = self.data.len();
            self.state.eof = true;
            false
        } else {
            self.state.pos = loc as usize;
            true
        }
    }

    pub fn file_offset(&self) -> u32 {
        if self.state.push_mode || self.state.packet_mode {
            return 0;
        }
        #[cfg(feature = "std")]
        if let Some(file) = &self.file {
            return file.pos.wrapping_sub(u64::from(file.start)) as u32;
        }
        self.state.pos as u32
    }

    /// Push mode: whether the bytes at hand hold the whole of the next packet
    /// (`is_whole_packet_present`). `previous_length`: the decoder's, 0 when it is resynching.
    pub fn is_whole_packet_present(&mut self, previous_length: i32) -> bool {
        // make sure that we have the packet available before continuing...
        // this requires a full ogg parse, but we know we can fetch from f->stream
        let end = self.data.len();
        let mut s = self.state.next_seg;
        let mut first = true;
        let mut p = self.state.pos;
        if p > end {
            return self.error(VorbisError::NeedMoreData);
        }
        if s != -1 {
            // if we're not at the start of a page
            while s < self.state.segment_count {
                let segment =
                    usize::from(self.state.segments.get(s as usize).copied().unwrap_or(0));
                if end - p < segment {
                    return self.error(VorbisError::NeedMoreData);
                }
                p += segment;
                if segment < 255 {
                    break;
                }
                s += 1;
            }
            // either this continues, or it ends it...
            if s == self.state.segment_count {
                s = -1; // set 'crosses page' flag
            }
            first = false;
        }
        while s == -1 {
            // check that we have the page header ready
            if end - p <= 26 {
                return self.error(VorbisError::NeedMoreData);
            }
            if self.state.eos {
                self.state.eof = true;
                return false;
            }
            // validate the page
            if self.data[p..p + 4] != OGG_PAGE_HEADER {
                return self.error(VorbisError::InvalidStream);
            }
            if self.data[p + 4] != 0 {
                return self.error(VorbisError::InvalidStream);
            }
            let page_flag = self.data[p + 5];
            let serial = u32::from_le_bytes([
                self.data[p + 14],
                self.data[p + 15],
                self.data[p + 16],
                self.data[p + 17],
            ]);
            let n = usize::from(self.data[p + 26]); // segment counts
            let q = p + 27; // q points to segment table
            // make sure we've read the segment table
            if end - q < n {
                return self.error(VorbisError::NeedMoreData);
            }
            p = q + n; // advance past header

            if let Some(expected) = self.state.serial_number {
                if serial != expected {
                    let mut body_len = 0usize;
                    for &seg in &self.data[q..q + n] {
                        body_len += usize::from(seg);
                    }
                    if end - p < body_len {
                        return self.error(VorbisError::NeedMoreData);
                    }
                    p += body_len;
                    continue;
                }
                if self.state.headers_read && (page_flag & 2 != 0) {
                    self.state.eos = true;
                    self.state.eof = true;
                    return false;
                }
            }

            if first {
                // the first segment must NOT have 'continued_packet', later ones MUST
                if previous_length != 0 && page_flag & 1 != 0 {
                    return self.error(VorbisError::InvalidStream);
                }
                // if no previous length, we're resynching, so we can come in on a continued-packet,
                // which we'll just drop
            } else if page_flag & 1 == 0 {
                return self.error(VorbisError::InvalidStream);
            }
            let mut ended = false;
            for k in 0..n {
                let seg = usize::from(self.data[q + k]);
                if end - p < seg {
                    return self.error(VorbisError::NeedMoreData);
                }
                p += seg;
                if seg < 255 {
                    ended = true;
                    break;
                }
            }
            if ended {
                s = 0;
            }
            first = false;
        }
        true
    }

    fn capture_pattern(&mut self) -> bool {
        self.get8() == 0x4f && self.get8() == 0x67 && self.get8() == 0x67 && self.get8() == 0x53
    }

    fn start_page_no_capturepattern(&mut self) -> PageStatus {
        let candidate_page_start = self.file_offset().wrapping_sub(4);
        // stream structure version
        if self.get8() != 0 {
            self.error(VorbisError::InvalidStreamStructureVersion);
            return PageStatus::Failed;
        }
        // header flag
        let page_flag = self.get8();
        // absolute granule position
        let loc0 = self.get32();
        let loc1 = self.get32();
        // stream serial number
        let serial = self.get32();
        // page sequence number
        let last_page = self.get32();
        // CRC32
        self.get32();
        // page_segments
        let count = usize::from(self.get8());
        let mut segments = [0u8; 255];
        if !self.getn(&mut segments[..count]) {
            self.error(VorbisError::UnexpectedEof);
            return PageStatus::Failed;
        }

        match self.state.serial_number {
            None => {
                self.state.serial_number = Some(serial);
            }
            Some(expected) if serial != expected => {
                let body_len: i64 = segments[..count].iter().map(|&s| i64::from(s)).sum();
                self.skip(body_len);
                return PageStatus::SkippedOtherSerial;
            }
            Some(_) if page_flag & 2 != 0 => {
                if self.state.headers_read {
                    self.state.eos = true;
                    self.state.eof = true;
                } else {
                    self.error(VorbisError::InvalidSetup);
                }
                return PageStatus::Failed;
            }
            Some(_) => {}
        }

        if self.state.first_decode && !self.state.push_mode {
            self.state.p_first.page_start = candidate_page_start;
        }
        self.state.page_flag = page_flag;
        self.state.last_page = last_page;
        self.state.segment_count = count as i32;
        self.state.segments[..count].copy_from_slice(&segments[..count]);

        // assume we _don't_ know the sample position of any segments
        self.state.end_seg_with_known_loc = -2;
        if loc0 != !0 || loc1 != !0 {
            // determine which packet is the last one that will complete
            if let Some(i) = self.state.segments[..count]
                .iter()
                .rposition(|&segment| segment < 255)
            {
                // 'i' is now the index of the _last_ segment of a packet that ends
                self.state.end_seg_with_known_loc = i as i32;
                self.state.known_loc_for_packet = loc0;
            }
        }
        if self.state.first_decode {
            let mut len = 0u32;
            for &segment in &self.state.segments[..count] {
                len += u32::from(segment);
            }
            len += 27 + count as u32;
            self.state.p_first.page_end = self.state.p_first.page_start.wrapping_add(len);
            self.state.p_first.last_decoded_sample = loc0;
        }
        if count == 0 && (page_flag & 4 != 0) {
            self.state.next_seg = -1;
            self.state.eos = true;
        } else {
            self.state.next_seg = 0;
        }
        PageStatus::Accepted
    }

    pub fn start_page(&mut self) -> bool {
        loop {
            if !self.capture_pattern() {
                return self.error(VorbisError::MissingCapturePattern);
            }
            match self.start_page_no_capturepattern() {
                PageStatus::Accepted => return true,
                PageStatus::SkippedOtherSerial => {
                    if self.state.eof {
                        return false;
                    }
                }
                PageStatus::Failed => return false,
            }
        }
    }

    pub fn start_packet(&mut self) -> bool {
        while self.state.next_seg == -1 {
            if self.state.eos {
                self.state.eof = true;
                return false;
            }
            if !self.start_page() {
                return false;
            }
            if self.state.page_flag & 1 != 0 {
                return self.error(VorbisError::ContinuedPacketFlagInvalid);
            }
        }
        self.state.last_seg = false;
        self.state.valid_bits = 0;
        self.state.packet_bytes = 0;
        self.state.bytes_in_seg = 0;
        true
    }

    pub fn maybe_start_packet(&mut self) -> bool {
        if self.state.packet_mode {
            return self.state.pos < self.data.len();
        }
        if self.state.next_seg == -1 {
            if self.state.eos {
                self.state.eof = true;
                return false;
            }
            loop {
                let x = self.get8();
                if self.state.eof {
                    return false; // EOF at page boundary is not an error!
                }
                if x != 0x4f || self.get8() != 0x67 || self.get8() != 0x67 || self.get8() != 0x53 {
                    return self.error(VorbisError::MissingCapturePattern);
                }
                match self.start_page_no_capturepattern() {
                    PageStatus::Accepted => break,
                    PageStatus::SkippedOtherSerial => {
                        if self.state.eof {
                            return false;
                        }
                    }
                    PageStatus::Failed => return false,
                }
            }
            if self.state.eos {
                self.state.eof = true;
                return false;
            }
            if self.state.page_flag & 1 != 0 {
                // set up enough state that we can read this packet if we want,
                // e.g. during recovery
                self.state.last_seg = false;
                self.state.bytes_in_seg = 0;
                return self.error(VorbisError::ContinuedPacketFlagInvalid);
            }
        }
        self.start_packet()
    }

    pub fn next_segment(&mut self) -> i32 {
        if self.state.last_seg {
            return 0;
        }
        if self.state.next_seg == -1 {
            self.state.last_seg_which = self.state.segment_count - 1; // in case start_page fails
            if self.state.eos || !self.start_page() {
                self.state.last_seg = true;
                return 0;
            }
            if self.state.page_flag & 1 == 0 {
                self.error(VorbisError::ContinuedPacketFlagInvalid);
                return 0;
            }
        }
        let len = i32::from(
            self.state
                .segments
                .get(self.state.next_seg as usize)
                .copied()
                .unwrap_or(0),
        );
        self.state.next_seg += 1;
        if len < 255 {
            self.state.last_seg = true;
            self.state.last_seg_which = self.state.next_seg - 1;
        }
        if self.state.next_seg >= self.state.segment_count {
            self.state.next_seg = -1;
            if self.state.page_flag & 4 != 0 {
                self.state.eos = true;
            }
        }
        self.state.bytes_in_seg = len as u8;
        len
    }

    pub fn get8_packet_raw(&mut self) -> i32 {
        if self.state.packet_mode {
            let Some(&byte) = self.data.get(self.state.pos) else {
                self.state.eof = true;
                return EOP;
            };
            self.state.pos += 1;
            self.state.packet_bytes += 1;
            return i32::from(byte);
        }
        if self.state.bytes_in_seg == 0 && (self.state.last_seg || self.next_segment() == 0) {
            return EOP;
        }
        self.state.bytes_in_seg = self.state.bytes_in_seg.wrapping_sub(1);
        self.state.packet_bytes += 1;
        i32::from(self.get8())
    }

    pub fn get8_packet(&mut self) -> i32 {
        let x = self.get8_packet_raw();
        self.state.valid_bits = 0;
        x
    }

    pub fn get32_packet(&mut self) -> i32 {
        let mut x = self.get8_packet() as u32;
        x = x.wrapping_add((self.get8_packet() << 8) as u32);
        x = x.wrapping_add((self.get8_packet() << 16) as u32);
        x = x.wrapping_add((self.get8_packet() as u32) << 24);
        x as i32
    }

    pub fn flush_packet(&mut self) {
        if self.state.packet_mode {
            self.state.pos = self.data.len();
            self.state.eof = true;
            return;
        }
        while self.get8_packet_raw() != EOP {}
    }

    // @OPTIMIZE: this is the secondary bit decoder, so it's probably not as important
    // as the huffman decoder?
    pub fn get_bits(&mut self, n: i32) -> u32 {
        if self.state.valid_bits < 0 {
            return 0;
        }
        if n <= 0 {
            return 0;
        }
        if self.state.valid_bits < n {
            if n > 24 {
                // the accumulator technique below would not work correctly in this case
                let mut z = self.get_bits(24);
                z = z.wrapping_add(self.get_bits(n - 24) << 24);
                return z;
            }
            if self.state.valid_bits == 0 {
                self.state.acc = 0;
            }
            while self.state.valid_bits < n {
                let z = self.get8_packet_raw();
                if z == EOP {
                    self.state.valid_bits = EOP;
                    return 0;
                }
                self.state.acc = self
                    .state
                    .acc
                    .wrapping_add((z as u32) << self.state.valid_bits);
                self.state.valid_bits += 8;
            }
        }
        let z = self.state.acc & 1u32.checked_shl(n as u32).map_or(!0, |bit| bit - 1);
        self.state.acc = self.state.acc.checked_shr(n as u32).unwrap_or(0);
        self.state.valid_bits -= n;
        z
    }

    /// Reads an unsigned integer of `0..=64` bits LSB-first (used by Floor 0 `amplitude_bits`).
    pub fn get_bits64(&mut self, n: u8) -> u64 {
        if n == 0 {
            0
        } else if n <= 32 {
            u64::from(self.get_bits(i32::from(n)))
        } else {
            let lo = u64::from(self.get_bits(32));
            let hi = u64::from(self.get_bits(i32::from(n - 32)));
            lo | (hi << 32)
        }
    }

    // @OPTIMIZE: primary accumulator for huffman
    // expand the buffer to as many bits as possible without reading off end of packet
    #[inline(never)]
    pub fn prep_huffman(&mut self) {
        if self.state.valid_bits <= 24 {
            if self.state.valid_bits == 0 {
                self.state.acc = 0;
            }
            // The usual case, when the bytes wanted are all in this segment (or raw packet) and in
            // memory (or, of a file on disk, read ahead): the loop below, without its asking about
            // the segment for each byte.
            if self.state.valid_bits >= 0 {
                let count = (32 - self.state.valid_bits as usize) / 8;
                if self.state.packet_mode {
                    if let Some(bytes) = self
                        .data
                        .get(self.state.pos..)
                        .and_then(|rest| rest.get(..count))
                    {
                        let (mut acc, mut valid_bits) = (self.state.acc, self.state.valid_bits);
                        for &byte in bytes {
                            acc = acc.wrapping_add(u32::from(byte) << valid_bits);
                            valid_bits += 8;
                        }
                        (self.state.acc, self.state.valid_bits) = (acc, valid_bits);
                        self.state.pos += count;
                        self.state.packet_bytes += count as i32;
                        return;
                    }
                } else if usize::from(self.state.bytes_in_seg) >= count {
                    #[cfg(feature = "std")]
                    let bytes = match &self.file {
                        None => self
                            .data
                            .get(self.state.pos..)
                            .and_then(|rest| rest.get(..count)),
                        Some(file) => file.buffered().get(..count),
                    };
                    #[cfg(not(feature = "std"))]
                    let bytes = self
                        .data
                        .get(self.state.pos..)
                        .and_then(|rest| rest.get(..count));
                    if let Some(bytes) = bytes {
                        let (mut acc, mut valid_bits) = (self.state.acc, self.state.valid_bits);
                        for &byte in bytes {
                            acc = acc.wrapping_add(u32::from(byte) << valid_bits);
                            valid_bits += 8;
                        }
                        (self.state.acc, self.state.valid_bits) = (acc, valid_bits);
                        self.state.bytes_in_seg -= count as u8;
                        self.state.packet_bytes += count as i32;
                        #[cfg(feature = "std")]
                        match self.file.as_mut() {
                            None => self.state.pos += count,
                            Some(file) => file.pos += count as u64,
                        }
                        #[cfg(not(feature = "std"))]
                        {
                            self.state.pos += count;
                        }
                        return;
                    }
                }
            }
            loop {
                if self.is_at_eop() {
                    return;
                }
                let z = self.get8_packet_raw();
                if z == EOP {
                    return;
                }
                self.state.acc = self
                    .state
                    .acc
                    .wrapping_add((z as u32) << self.state.valid_bits);
                self.state.valid_bits += 8;
                if self.state.valid_bits > 24 {
                    break;
                }
            }
        }
    }
}
