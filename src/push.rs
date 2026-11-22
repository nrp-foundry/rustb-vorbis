//! Decoding a file that arrives a piece at a time: `stb_vorbis`'s "push" API
//! (`stb_vorbis_open_pushdata`, `stb_vorbis_decode_frame_pushdata`, `stb_vorbis_flush_pushdata`).

use crate::decode::{DecoderState, vorbis_decode_packet, vorbis_finish_frame};
use crate::io::{EOP, Io, IoState, OGG_PAGE_HEADER};
use crate::seek::crc32_update;
use crate::setup::{self, Setup};
use crate::{CommentTags, Pi, VorbisError, VorbisInfo};

/// How many pages the search for a page follows at once (`STB_VORBIS_PUSHDATA_CRC_COUNT`).
const PUSHDATA_CRC_COUNT: usize = 4;

/// A page that the search is checking the checksum of (`stb_vorbis`'s `CRCscan`).
#[derive(Clone, Copy, Default)]
struct CrcScan {
    /// the crc we're looking for
    goal_crc: u32,
    /// bytes left in page
    bytes_left: usize,
    /// running crc
    crc_so_far: u32,
    /// bytes processed in _current_ chunk
    bytes_done: usize,
    /// granule pos encoded in page
    sample_loc: u32,
}

/// What a call to [`VorbisPush::decode_frame`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PushFrame {
    /// How many of the bytes handed over were used. Hand over the bytes after them next time.
    /// 0: nothing could be done with what there was, and more bytes are needed.
    pub bytes_used: usize,
    /// How many samples the frame gave for each channel ([`VorbisPush::frame`] has them). 0
    /// with bytes used: the decoder was finding its place, or the frame held no samples (the
    /// first one doesn't); keep going.
    pub samples: usize,
}

/// A decoder that is handed an Ogg Vorbis file a piece at a time, as the bytes arrive
/// (`stb_vorbis`'s `stb_vorbis *` from `stb_vorbis_open_pushdata`).
///
/// ```
/// use rustb_vorbis::{VorbisError, VorbisPush};
///
/// # let stream = rustb_vorbis::__doctest_tiny_ogg();
/// # let mut cursor = 0usize;
/// # let mut read_more = |buf: &mut Vec<u8>| -> bool {
/// #     if cursor >= stream.len() { return false; }
/// #     let end = (cursor + 37).min(stream.len());
/// #     buf.extend_from_slice(&stream[cursor..end]);
/// #     cursor = end;
/// #     true
/// # };
/// let mut bytes: Vec<u8> = Vec::new(); // what has arrived and has not been used yet
///
/// // The headers: hand over more until there are enough.
/// let mut vorbis = loop {
///     match VorbisPush::open(&bytes) {
///         Ok((vorbis, used)) => {
///             bytes.drain(..used);
///             break vorbis;
///         }
///         Err(VorbisError::NeedMoreData) => {
///             if !read_more(&mut bytes) {
///                 return; // the stream ended inside its headers
///             }
///         }
///         Err(error) => panic!("not Ogg Vorbis: {error}"),
///     }
/// };
///
/// // The sound, a frame at a time.
/// let mut total_samples = 0usize;
/// loop {
///     let step = vorbis.decode_frame(&bytes);
///     if step.bytes_used == 0 {
///         if !read_more(&mut bytes) {
///             break; // the end of the stream
///         }
///         continue;
///     }
///     bytes.drain(..step.bytes_used);
///     if step.samples > 0 {
///         let left: &[f32] = vorbis.frame(0);
///         total_samples += left.len();
///     }
/// }
/// assert!(total_samples > 0);
/// ```
pub struct VorbisPush {
    io_state: IoState,
    setup: Setup,
    state: DecoderState,
    /// The search for a page: -1 when not searching, or how many of `scan` are in use.
    page_crc_tests: i32,
    scan: [CrcScan; PUSHDATA_CRC_COUNT],
}

impl std::fmt::Debug for VorbisPush {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VorbisPush")
            .field("info", &self.info())
            .field("sample_offset", &self.sample_offset())
            .field("is_eof", &self.is_eof())
            .field("resyncing", &(self.page_crc_tests >= 0))
            .finish_non_exhaustive()
    }
}

impl VorbisPush {
    /// Reads the headers from the start of a file (`stb_vorbis_open_pushdata`), and gives the
    /// decoder with how many of the bytes it used: hand over the bytes after those to
    /// [`VorbisPush::decode_frame`].
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::NeedMoreData`] when `data` does not yet hold all three Vorbis
    /// headers (call again with more bytes from the start of the stream), or another
    /// [`VorbisError`] if the stream headers are invalid.
    pub fn open(data: &[u8]) -> Result<(VorbisPush, usize), VorbisError> {
        VorbisPush::open_with_pi(data, Pi::default())
    }

    /// [`VorbisPush::open`], for the samples of one build of `stb_vorbis` or another.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::NeedMoreData`] when `data` does not yet hold all three Vorbis
    /// headers, or another [`VorbisError`] if the stream headers are invalid.
    pub fn open_with_pi(data: &[u8], pi: Pi) -> Result<(VorbisPush, usize), VorbisError> {
        // (stb_vorbis takes the length as an int.)
        let data = &data[..data.len().min(i32::MAX as usize)];
        let mut io_state = IoState::new();
        io_state.push_mode = true;
        let setup_res = {
            let mut io = Io {
                state: &mut io_state,
                data,
                file: None,
            };
            setup::start_decoder(&mut io, pi)
        };
        match setup_res {
            Ok(setup) => {
                let used = io_state.pos.min(data.len());
                let state = DecoderState::new(&setup);
                Ok((
                    VorbisPush {
                        io_state,
                        setup,
                        state,
                        page_crc_tests: -1,
                        scan: [CrcScan::default(); PUSHDATA_CRC_COUNT],
                    },
                    used,
                ))
            }
            Err(error) => Err(if io_state.eof {
                VorbisError::NeedMoreData
            } else {
                error
            }),
        }
    }

    /// Stream format parameters (`stb_vorbis_get_info`).
    #[must_use]
    pub fn info(&self) -> VorbisInfo {
        VorbisInfo {
            sample_rate: self.setup.sample_rate,
            channels: self.setup.channels,
            max_frame_size: self.setup.blocksize[1] >> 1,
        }
    }

    /// The encoder's name from the comment header, as the file has it (usually UTF-8).
    #[must_use]
    pub fn vendor(&self) -> &[u8] {
        &self.setup.vendor
    }

    /// The encoder's name from the comment header as UTF-8, if valid UTF-8.
    #[must_use]
    pub fn vendor_str(&self) -> Option<&str> {
        std::str::from_utf8(&self.setup.vendor).ok()
    }

    /// The comment header's `"NAME=value"` entries, as the file has them (usually UTF-8).
    #[must_use]
    pub fn comments(&self) -> &[Vec<u8>] {
        &self.setup.comments
    }

    /// Iterates valid UTF-8 `"KEY=value"` entries from the comment header as `(key, value)` pairs.
    #[must_use]
    pub fn comment_tags(&self) -> CommentTags<'_> {
        CommentTags::new(&self.setup.comments)
    }

    /// Whether the logical Vorbis stream has reached its end-of-stream (EOS) marker.
    #[must_use]
    pub const fn is_eof(&self) -> bool {
        self.io_state.eos
    }

    /// The last error, which this forgets (`stb_vorbis_get_error`).
    pub fn take_error(&mut self) -> Option<VorbisError> {
        self.io_state.error.take()
    }

    /// The sample the next frame starts at, when that is known
    /// (`stb_vorbis_get_sample_offset`). After [`VorbisPush::flush`] it is not known until the
    /// decoder has found a page.
    #[must_use]
    pub fn sample_offset(&self) -> Option<u32> {
        self.state
            .current_loc_valid
            .then_some(self.state.current_loc)
    }

    /// A channel's samples of the frame the last [`VorbisPush::decode_frame`] decoded.
    #[must_use]
    pub fn frame(&self, channel: usize) -> &[f32] {
        self.state.frame_channel(channel, self.setup.blocksize[1])
    }

    /// Tells the decoder that the bytes it is handed next do not follow the ones before
    /// (`stb_vorbis_flush_pushdata`): after a seek in the file, or after lost data. It then
    /// looks for the start of a page, and decodes from there; the first frame after gives no
    /// samples, as at the start of a file.
    pub fn flush(&mut self) {
        flush_pushdata(
            &mut self.io_state,
            &mut self.state,
            &mut self.page_crc_tests,
        );
    }

    /// Decodes the next frame from the bytes that follow the ones used so far
    /// (`stb_vorbis_decode_frame_pushdata`). See [`PushFrame`] for what it gives. What went
    /// wrong, if anything, is in [`VorbisPush::take_error`]: [`VorbisError::NeedMoreData`]
    /// when it used no bytes because there were not enough, and after any other error the
    /// decoder looks for the next page it can decode from.
    pub fn decode_frame(&mut self, data: &[u8]) -> PushFrame {
        // (stb_vorbis takes the length as an int.)
        let data = &data[..data.len().min(i32::MAX as usize)];
        if self.page_crc_tests >= 0 {
            let used = self.vorbis_search_for_page_pushdata(data);
            return PushFrame {
                bytes_used: used,
                samples: 0,
            };
        }

        self.io_state.pos = 0;
        self.io_state.error = None;

        loop {
            // check that we have the entire packet in memory
            let whole_present = {
                let mut io = Io {
                    state: &mut self.io_state,
                    data,
                    file: None,
                };
                io.is_whole_packet_present(self.state.previous_length)
            };
            if !whole_present {
                if self.io_state.error.is_none() {
                    // Hit EOS before a chained second stream: report NeedMoreData/EOF cleanly
                    // without resyncing into Stream 2.
                    self.io_state.error = Some(VorbisError::NeedMoreData);
                }
                return PushFrame {
                    bytes_used: 0,
                    samples: 0,
                };
            }

            let decoded = {
                let mut io = Io {
                    state: &mut self.io_state,
                    data,
                    file: None,
                };
                vorbis_decode_packet(&mut io, &self.setup, &mut self.state)
            };

            let Some((len, left, right)) = decoded else {
                let error = self.io_state.error;
                let empty_packet = error.is_none()
                    && self.io_state.packet_bytes == 0
                    && self.io_state.valid_bits == EOP;
                let skip_packet = empty_packet
                    || match error {
                        Some(VorbisError::BadPacketType) => true,
                        Some(VorbisError::ContinuedPacketFlagInvalid) => {
                            self.state.previous_length == 0
                        }
                        _ => false,
                    };
                if skip_packet {
                    self.io_state.error = None;
                    {
                        let mut io = Io {
                            state: &mut self.io_state,
                            data,
                            file: None,
                        };
                        while io.get8_packet() != EOP {
                            if io.eof {
                                break;
                            }
                        }
                    }
                    let used = self.io_state.pos.min(data.len());
                    if used == 0 {
                        // A 0-byte mid-page segment consumed 0 body bytes; advance to the next
                        // segment/page rather than returning `bytes_used == 0` without NeedMoreData.
                        continue;
                    }
                    return PushFrame {
                        bytes_used: used,
                        samples: 0,
                    };
                }
                // Stream error while parsing: flush and resync!
                flush_pushdata(
                    &mut self.io_state,
                    &mut self.state,
                    &mut self.page_crc_tests,
                );
                self.io_state.error = error;
                return PushFrame {
                    bytes_used: 1,
                    samples: 0,
                };
            };

            let len = vorbis_finish_frame(&self.setup, &mut self.state, len, left, right);
            self.state.channel_buffer_start = left;
            self.state.channel_buffer_end = left + len;
            let used = self.io_state.pos.min(data.len());
            return PushFrame {
                bytes_used: used,
                samples: len.max(0) as usize,
            };
        }
    }

    /// Looks through the bytes at hand for a page whose checksum is right, following up to
    /// four candidates at once across calls, and gives how many bytes it is done with.
    fn vorbis_search_for_page_pushdata(&mut self, data: &[u8]) -> usize {
        let mut data_len = data.len();
        let tests = |count: i32| count.clamp(0, PUSHDATA_CRC_COUNT as i32) as usize;

        for scan in &mut self.scan[..tests(self.page_crc_tests)] {
            scan.bytes_done = 0;
        }

        // if we have room for more scans, search for them first, because
        // they may cause us to stop early if their header is incomplete
        if (self.page_crc_tests as usize) < PUSHDATA_CRC_COUNT {
            if data_len < 4 {
                return 0;
            }
            data_len -= 3; // need to look for 4-byte sequence, so don't miss
            // one that straddles a boundary
            let mut i = 0usize;
            while i < data_len {
                if data[i] == 0x4f && data[i..i + 4] == OGG_PAGE_HEADER {
                    // make sure we have the whole page header (using usize so i + 27 + segs
                    // cannot overflow 32-bit signed arithmetic!)
                    if i + 26 >= data_len || i + 27 + usize::from(data[i + 26]) >= data_len {
                        // only read up to this page start, so hopefully we'll
                        // have the whole page header start next time
                        data_len = i;
                        break;
                    }
                    // ok, we have it all; compute the length of the page
                    let segments = usize::from(data[i + 26]);
                    let mut len = 27 + segments;
                    for &segment in &data[i + 27..i + 27 + segments] {
                        len += usize::from(segment);
                    }
                    // scan everything up to the embedded crc (which we must 0)
                    let mut crc = 0u32;
                    for &byte in &data[i..i + 22] {
                        crc = crc32_update(crc, byte);
                    }
                    // now process 4 0-bytes
                    for _ in 22..26 {
                        crc = crc32_update(crc, 0);
                    }
                    // len is the total number of bytes we need to scan
                    let n = tests(self.page_crc_tests);
                    self.page_crc_tests += 1;
                    let scan = &mut self.scan[n];
                    scan.bytes_left = len - 26;
                    scan.crc_so_far = crc;
                    scan.goal_crc = u32::from_le_bytes([
                        data[i + 22],
                        data[i + 23],
                        data[i + 24],
                        data[i + 25],
                    ]);
                    // if the last frame on a page is continued to the next, then
                    // we can't recover the sample_loc immediately
                    scan.sample_loc = if data[i + 27 + segments - 1] == 255 {
                        !0
                    } else {
                        u32::from_le_bytes([data[i + 6], data[i + 7], data[i + 8], data[i + 9]])
                    };
                    scan.bytes_done = i + 26;
                    if self.page_crc_tests as usize == PUSHDATA_CRC_COUNT {
                        break;
                    }
                }
                i += 1;
            }
        }

        let mut i = 0usize;
        while i < tests(self.page_crc_tests) {
            let n = self.scan[i].bytes_done;
            let avail = data_len.saturating_sub(n);
            let m = self.scan[i].bytes_left.min(avail);
            let mut crc = self.scan[i].crc_so_far;
            for &byte in &data[n..n + m] {
                crc = crc32_update(crc, byte);
            }
            self.scan[i].bytes_left -= m;
            self.scan[i].crc_so_far = crc;
            if self.scan[i].bytes_left == 0 {
                // does it match?
                if self.scan[i].crc_so_far == self.scan[i].goal_crc {
                    // Houston, we have page
                    let consumed = n + m;
                    self.page_crc_tests = -1; // drop out of page scan mode
                    self.state.previous_length = 0; // decode-but-don't-output one frame
                    self.io_state.next_seg = -1; // start a new page
                    self.io_state.eos = false;
                    self.io_state.eof = false;
                    self.io_state.page_flag = 0;
                    self.state.current_loc = self.scan[i].sample_loc;
                    self.state.current_loc_valid = self.state.current_loc != !0;
                    return consumed;
                }
                // delete entry
                self.page_crc_tests -= 1;
                self.scan[i] = self.scan[tests(self.page_crc_tests)];
            } else {
                i += 1;
            }
        }

        data_len
    }
}

/// `stb_vorbis_flush_pushdata`
fn flush_pushdata(io_state: &mut IoState, state: &mut DecoderState, page_crc_tests: &mut i32) {
    *page_crc_tests = 0;
    io_state.first_decode = false;
    io_state.eos = false;
    io_state.eof = false;
    io_state.page_flag = 0;
    state.reset_after_discontinuity();
}
