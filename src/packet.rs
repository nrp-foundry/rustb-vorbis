//! Container-agnostic raw Vorbis packet decoding ([`VorbisPacketDecoder`]) and optional
//! `ogg_nrp` header/packet integration (`VorbisHeaderUnpacker`).

use crate::decode::{DecoderState, vorbis_decode_packet, vorbis_finish_frame};
use crate::io::{EOP, Io, IoState};
use crate::samples;
use crate::setup::{self, Setup};
use crate::{CommentTags, Pi, VorbisError, VorbisInfo};
use alloc::vec::Vec;
use core::ops::Index;

/// Zero-allocation planar view over the float samples decoded from a single Vorbis audio packet.
///
/// Indexing by channel (`frame[ch]`) yields that channel's `&[f32]` slice of [`AudioFrame::samples`]
/// samples, and iterating (`for channel in frame`) yields each channel slice in order. The first
/// audio packet after initialization or [`VorbisPacketDecoder::reset_after_seek`] primes the MDCT
/// overlap window and yields `0` samples per channel (`frame.samples() == 0`).
#[derive(Clone, Copy)]
pub struct AudioFrame<'a> {
    data: &'a [f32],
    stride: usize,
    channels: usize,
    start: usize,
    samples: usize,
}

impl<'a> AudioFrame<'a> {
    pub(crate) const fn new(
        data: &'a [f32],
        stride: usize,
        channels: usize,
        start: usize,
        samples: usize,
    ) -> Self {
        Self {
            data,
            stride,
            channels,
            start,
            samples,
        }
    }

    /// Number of channels in the stream.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.channels
    }

    /// Whether the frame has zero channels.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.channels == 0
    }

    /// Number of decoded PCM samples per channel in this packet (`0` on the initial priming packet).
    #[must_use]
    pub const fn samples(&self) -> usize {
        self.samples
    }

    /// Returns the decoded sample slice for `channel`, or `None` if `channel >= self.len()`.
    #[must_use]
    pub fn get(&self, channel: usize) -> Option<&'a [f32]> {
        if channel < self.channels {
            let base = channel * self.stride + self.start;
            Some(&self.data[base..base + self.samples])
        } else {
            None
        }
    }

    /// Iterates the `&[f32]` sample slice of each channel (`0..self.len()`).
    #[must_use]
    pub fn iter(&self) -> AudioFrameIter<'a> {
        AudioFrameIter {
            frame: *self,
            next_channel: 0,
        }
    }
}

impl<'a> Index<usize> for AudioFrame<'a> {
    type Output = [f32];

    fn index(&self, channel: usize) -> &'a [f32] {
        self.get(channel).expect("channel index out of bounds")
    }
}

impl core::fmt::Debug for AudioFrame<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AudioFrame")
            .field("channels", &self.channels)
            .field("samples", &self.samples)
            .finish()
    }
}

/// Iterator over the planar `&[f32]` channel slices of an [`AudioFrame`].
#[derive(Clone, Debug)]
pub struct AudioFrameIter<'a> {
    frame: AudioFrame<'a>,
    next_channel: usize,
}

impl<'a> Iterator for AudioFrameIter<'a> {
    type Item = &'a [f32];

    fn next(&mut self) -> Option<&'a [f32]> {
        let slice = self.frame.get(self.next_channel)?;
        self.next_channel += 1;
        Some(slice)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.frame.channels.saturating_sub(self.next_channel);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for AudioFrameIter<'_> {}

impl<'a> IntoIterator for AudioFrame<'a> {
    type Item = &'a [f32];
    type IntoIter = AudioFrameIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &AudioFrame<'a> {
    type Item = &'a [f32];
    type IntoIter = AudioFrameIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Container-agnostic Vorbis I packet decoder for demuxed streams (such as `.ogv` A/V,
/// Matroska/WebM, or custom game archives).
///
/// Construct a decoder from the three raw Vorbis header packets with
/// [`VorbisPacketDecoder::from_headers`] (or incrementally from `ogg_nrp::Packet`s with
/// `VorbisHeaderUnpacker` when the `ogg` feature is enabled), then feed raw audio packets to
/// [`VorbisPacketDecoder::decode_packet`] or [`VorbisPacketDecoder::decode_packet_i16_interleaved`].
///
/// ```
/// use rustb_vorbis::VorbisPacketDecoder;
///
/// let (ident, comment, setup, packets) = rustb_vorbis::__doctest_tiny_packets();
/// let mut decoder = VorbisPacketDecoder::from_headers(&ident, &comment, &setup).unwrap();
/// assert_eq!(decoder.info().channels, 1);
///
/// let mut total = 0usize;
/// for packet in &packets {
///     let frame = decoder.decode_packet(packet).unwrap();
///     total += frame.samples();
/// }
/// assert!(total > 0);
/// ```
pub struct VorbisPacketDecoder {
    io_state: IoState,
    setup: Setup,
    state: DecoderState,
}

impl core::fmt::Debug for VorbisPacketDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VorbisPacketDecoder")
            .field("info", &self.info())
            .field("sample_offset", &self.sample_offset())
            .finish_non_exhaustive()
    }
}

impl VorbisPacketDecoder {
    /// Initializes a packet decoder from the three raw Vorbis headers: identification (`0x01`),
    /// comment (`0x03`), and setup (`0x05`).
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::InvalidFirstPage`] if `ident` is not a valid 30-byte Vorbis I
    /// identification header, [`VorbisError::TooManyChannels`] if the channel count exceeds
    /// [`crate::MAX_CHANNELS`], [`VorbisError::InvalidSetup`] if `comment` or `setup` is
    /// malformed, or [`VorbisError::OutOfMemory`] if setup tables exceed the setup memory budget.
    pub fn from_headers(
        ident: &[u8],
        comment: &[u8],
        setup: &[u8],
    ) -> Result<VorbisPacketDecoder, VorbisError> {
        Self::from_headers_with_pi(ident, comment, setup, Pi::default())
    }

    /// [`VorbisPacketDecoder::from_headers`], selecting which `stb_vorbis` `M_PI` table variant to
    /// match.
    ///
    /// # Errors
    ///
    /// Returns a [`VorbisError`] if any of the three header packets is malformed or exceeds
    /// resource limits.
    pub fn from_headers_with_pi(
        ident: &[u8],
        comment: &[u8],
        setup: &[u8],
        pi: Pi,
    ) -> Result<VorbisPacketDecoder, VorbisError> {
        let setup = setup::start_packet_decoder(ident, comment, setup, pi)?;
        let state = DecoderState::new(&setup);
        let mut io_state = IoState::new_packet_mode();
        io_state.first_decode = true;
        io_state.headers_read = true;
        Ok(VorbisPacketDecoder {
            io_state,
            setup,
            state,
        })
    }

    /// Stream format parameters.
    #[must_use]
    pub fn info(&self) -> VorbisInfo {
        VorbisInfo {
            sample_rate: self.setup.sample_rate,
            channels: self.setup.channels,
            max_frame_size: self.setup.blocksize[1] >> 1,
        }
    }

    /// Raw vendor string bytes from the comment header.
    #[must_use]
    pub fn vendor(&self) -> &[u8] {
        &self.setup.vendor
    }

    /// Vendor string from the comment header as UTF-8, if valid UTF-8.
    #[must_use]
    pub fn vendor_str(&self) -> Option<&str> {
        core::str::from_utf8(&self.setup.vendor).ok()
    }

    /// Raw `"NAME=value"` comment entries from the comment header.
    #[must_use]
    pub fn comments(&self) -> &[Vec<u8>] {
        &self.setup.comments
    }

    /// Iterates valid UTF-8 `"KEY=value"` entries from the comment header as `(key, value)` pairs.
    #[must_use]
    pub fn comment_tags(&self) -> CommentTags<'_> {
        CommentTags::new(&self.setup.comments)
    }

    /// Sample offset of the next frame to be decoded, when known.
    #[must_use]
    pub fn sample_offset(&self) -> Option<u32> {
        self.state
            .current_loc_valid
            .then_some(self.state.current_loc)
    }

    /// Returns `channel`'s decoded float samples from the most recently decoded packet.
    #[must_use]
    pub fn frame(&self, channel: usize) -> &[f32] {
        self.state.frame_channel(channel, self.setup.blocksize[1])
    }

    /// Resets synthesis overlap-add state after seeking in an external container.
    ///
    /// Call this after jumping to a new position in a container stream so the next audio packet
    /// primes the MDCT window cleanly without blending stale samples from before the seek.
    pub fn reset_after_seek(&mut self) {
        self.io_state.first_decode = false;
        self.io_state.error = None;
        self.state.reset_after_discontinuity();
    }

    fn decode_raw_inner(
        &mut self,
        packet: &[u8],
        granulepos: Option<u32>,
        eos: bool,
    ) -> Result<usize, VorbisError> {
        self.state.channel_buffer_start = 0;
        self.state.channel_buffer_end = 0;

        // Per Vorbis I spec section 4.3.1, a 0-byte audio packet produces no output.
        if packet.is_empty() {
            return Ok(0);
        }

        self.io_state.reset_for_packet();
        if let Some(gp) = granulepos {
            self.io_state.end_seg_with_known_loc = 0;
            self.io_state.known_loc_for_packet = gp;
        }
        if eos {
            self.io_state.page_flag = 4;
        }

        let decoded = {
            let mut io = Io::new_memory(&mut self.io_state, packet);
            vorbis_decode_packet(&mut io, &self.setup, &mut self.state)
        };

        let Some((len, left, right)) = decoded else {
            if self.io_state.packet_bytes == 0 && self.io_state.valid_bits == EOP {
                return Ok(0);
            }
            return Err(self.io_state.error.unwrap_or(VorbisError::InvalidStream));
        };

        let samples = vorbis_finish_frame(&self.setup, &mut self.state, len, left, right);
        self.state.channel_buffer_start = left;
        self.state.channel_buffer_end = left + samples;
        Ok(samples.max(0) as usize)
    }

    fn current_audio_frame(&self) -> AudioFrame<'_> {
        let (start, end) = self.state.frame_range(self.setup.blocksize[1]);
        AudioFrame::new(
            &self.state.channel_buffers.data,
            self.state.channel_buffers.stride,
            self.setup.channels,
            start,
            end - start,
        )
    }

    /// Decodes a single raw Vorbis audio packet and returns a planar [`AudioFrame`] view over the
    /// decoded float samples.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::BadPacketType`] if `packet` is a Vorbis header packet rather than an
    /// audio packet, or [`VorbisError::InvalidStream`] if the packet header/bitstream is invalid.
    pub fn decode_packet(&mut self, packet: &[u8]) -> Result<AudioFrame<'_>, VorbisError> {
        self.decode_raw_inner(packet, None, false)?;
        Ok(self.current_audio_frame())
    }

    /// Decodes a single raw Vorbis audio packet into interleaved 16-bit PCM samples for all stream
    /// channels, returning the number of samples per channel written into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::BadPacketType`] or [`VorbisError::InvalidStream`] if `packet` cannot
    /// be decoded.
    pub fn decode_packet_i16_interleaved(
        &mut self,
        packet: &[u8],
        output: &mut [i16],
    ) -> Result<usize, VorbisError> {
        self.decode_packet_short_interleaved(self.setup.channels, packet, output)
    }

    /// Decodes a single raw Vorbis audio packet into interleaved 16-bit PCM samples for `channels`
    /// output channels (applying `stb_vorbis`'s mono/stereo down-mixing when `channels` differs from
    /// the stream's channel count), returning the number of samples per channel written.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::BadPacketType`] or [`VorbisError::InvalidStream`] if `packet` cannot
    /// be decoded.
    pub fn decode_packet_short_interleaved(
        &mut self,
        channels: usize,
        packet: &[u8],
        output: &mut [i16],
    ) -> Result<usize, VorbisError> {
        if channels == 0 {
            self.decode_raw_inner(packet, None, false)?;
            return Ok(0);
        }
        let mut len = self.decode_raw_inner(packet, None, false)?;
        len = len.min(output.len() / channels);
        if len != 0 {
            let start = self.state.frame_range(self.setup.blocksize[1]).0;
            if channels == 1 {
                samples::convert_samples_short(
                    &mut [output],
                    0,
                    self.setup.channels,
                    &self.state.channel_buffers,
                    start,
                    len,
                );
            } else {
                samples::convert_channels_short_interleaved(
                    channels,
                    output,
                    self.setup.channels,
                    &self.state.channel_buffers,
                    start,
                    len,
                );
            }
        }
        Ok(len)
    }

    /// Decodes an [`ogg_nrp::Packet`] (honoring its `granulepos` and `e_o_s` flags for exact
    /// end-of-stream sample trimming and post-seek sample offset recovery) and returns a planar
    /// [`AudioFrame`].
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::BadPacketType`] if `packet` is a header packet, or
    /// [`VorbisError::InvalidStream`] if `packet` is malformed.
    #[cfg(feature = "ogg")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ogg")))]
    pub fn decode_ogg_packet(
        &mut self,
        packet: &ogg_nrp::Packet<'_>,
    ) -> Result<AudioFrame<'_>, VorbisError> {
        let gp = ogg_granulepos_u32(packet.granulepos);
        self.decode_raw_inner(packet.packet, gp, packet.eos())?;
        Ok(self.current_audio_frame())
    }

    /// Decodes an [`ogg_nrp::Packet`] into interleaved 16-bit PCM samples for all stream channels,
    /// honoring `granulepos` and `e_o_s` for exact end-of-stream trimming.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::BadPacketType`] or [`VorbisError::InvalidStream`] if `packet` cannot
    /// be decoded.
    #[cfg(feature = "ogg")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ogg")))]
    pub fn decode_ogg_packet_i16_interleaved(
        &mut self,
        packet: &ogg_nrp::Packet<'_>,
        output: &mut [i16],
    ) -> Result<usize, VorbisError> {
        let channels = self.setup.channels;
        if channels == 0 {
            return Ok(0);
        }
        let gp = ogg_granulepos_u32(packet.granulepos);
        let mut len = self.decode_raw_inner(packet.packet, gp, packet.eos())?;
        len = len.min(output.len() / channels);
        if len != 0 {
            let start = self.state.frame_range(self.setup.blocksize[1]).0;
            if channels == 1 {
                samples::convert_samples_short(
                    &mut [output],
                    0,
                    channels,
                    &self.state.channel_buffers,
                    start,
                    len,
                );
            } else {
                samples::convert_channels_short_interleaved(
                    channels,
                    output,
                    channels,
                    &self.state.channel_buffers,
                    start,
                    len,
                );
            }
        }
        Ok(len)
    }
}

#[cfg(feature = "ogg")]
fn ogg_granulepos_u32(granulepos: i64) -> Option<u32> {
    if granulepos < 0 {
        None
    } else if granulepos > i64::from(u32::MAX) {
        Some(0xffff_fffe)
    } else {
        Some(granulepos as u32)
    }
}

/// Incremental collector for the three Vorbis header [`ogg_nrp::Packet`]s of a logical Ogg stream,
/// producing a ready-to-use [`VorbisPacketDecoder`] once the setup header arrives.
///
/// Designed to compose directly with [`ogg_nrp::OggDemuxer`] (and `theora_nrp` for `.ogv` video
/// playback).
#[cfg(feature = "ogg")]
#[cfg_attr(docsrs, doc(cfg(feature = "ogg")))]
#[derive(Clone, Debug)]
pub struct VorbisHeaderUnpacker {
    pi: Pi,
    ident: Option<Vec<u8>>,
    comment: Option<Vec<u8>>,
    complete: bool,
}

#[cfg(feature = "ogg")]
impl Default for VorbisHeaderUnpacker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "ogg")]
impl VorbisHeaderUnpacker {
    /// Creates a new unpacker using [`Pi::default`].
    #[must_use]
    pub const fn new() -> Self {
        Self::with_pi(Pi::Double)
    }

    /// Creates a new unpacker configured with `pi`.
    #[must_use]
    pub const fn with_pi(pi: Pi) -> Self {
        Self {
            pi,
            ident: None,
            comment: None,
            complete: false,
        }
    }

    /// Returns `true` if `packet` is a beginning-of-stream Vorbis identification header packet.
    #[must_use]
    pub fn is_vorbis_bos(packet: &ogg_nrp::Packet<'_>) -> bool {
        packet.bos() && packet.packet.len() == 30 && packet.packet.starts_with(b"\x01vorbis")
    }

    /// How many header packets are still needed (`3`, `2`, `1`, or `0` once complete).
    #[must_use]
    pub const fn headers_needed(&self) -> usize {
        if self.complete {
            0
        } else if self.comment.is_some() {
            1
        } else if self.ident.is_some() {
            2
        } else {
            3
        }
    }

    /// Feeds the next Vorbis header [`ogg_nrp::Packet`]. Returns `Ok(None)` after the
    /// identification and comment headers, and `Ok(Some(VorbisPacketDecoder))` once the setup
    /// header has been unpacked.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::InvalidFirstPage`] if the first packet is not a valid Vorbis BOS
    /// identification header, or [`VorbisError::InvalidSetup`] / [`VorbisError::OutOfMemory`] if
    /// subsequent headers are out of order or malformed.
    pub fn feed_header(
        &mut self,
        packet: &ogg_nrp::Packet<'_>,
    ) -> Result<Option<VorbisPacketDecoder>, VorbisError> {
        if self.complete {
            return Err(VorbisError::InvalidSetup);
        }
        if self.ident.is_none() {
            if !packet.bos()
                || packet.packet.len() != 30
                || !packet.packet.starts_with(b"\x01vorbis")
            {
                return Err(VorbisError::InvalidFirstPage);
            }
            self.ident = Some(packet.packet.to_vec());
            return Ok(None);
        }
        if self.comment.is_none() {
            if !packet.packet.starts_with(b"\x03vorbis") {
                return Err(VorbisError::InvalidSetup);
            }
            self.comment = Some(packet.packet.to_vec());
            return Ok(None);
        }
        if !packet.packet.starts_with(b"\x05vorbis") {
            return Err(VorbisError::InvalidSetup);
        }
        let ident = self.ident.take().ok_or(VorbisError::InvalidSetup)?;
        let comment = self.comment.take().ok_or(VorbisError::InvalidSetup)?;
        let decoder =
            VorbisPacketDecoder::from_headers_with_pi(&ident, &comment, packet.packet, self.pi)?;
        self.complete = true;
        Ok(Some(decoder))
    }
}
