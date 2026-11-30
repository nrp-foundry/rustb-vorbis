//! An Ogg Vorbis decoder: a port to Rust of Sean Barrett's
//! [`stb_vorbis`](https://github.com/nothings/stb) (version 1.22), function for function.
//!
//! It keeps `stb_vorbis`'s behaviour, order of float operations included, so it gives the same
//! samples as the C library does, to the bit. It has no mandatory dependencies and no `unsafe`.
//!
//! ```
//! # let file = rustb_vorbis::__doctest_tiny_ogg();
//! let mut vorbis = rustb_vorbis::Vorbis::open(&file).unwrap();
//! let info = vorbis.info();
//! let mut samples = vec![0i16; 4096 * info.channels];
//! let mut total_frames = 0usize;
//! loop {
//!     let frames = vorbis.get_samples_short_interleaved(info.channels, &mut samples);
//!     if frames == 0 {
//!         break;
//!     }
//!     total_frames += frames;
//! }
//! assert!(total_frames > 0);
//! ```
//!
//! Three decoding interfaces are provided:
//!
//! - [`Vorbis`], `stb_vorbis`'s "pull" API: opening, the stream's information and comments,
//!   decoding by frame or by any number of samples as floats or 16-bit integers (with its down-mix
//!   to mono and stereo), seeking, and the stream's length. The file is either held in memory
//!   ([`Vorbis::open`], available in `#![no_std]` + `alloc`) or, with the default `std` feature,
//!   read from disk as it is decoded (`Vorbis::open_filename`, `Vorbis::open_file`,
//!   `Vorbis::open_file_section`, `Vorbis::open_file_section_bounded`).
//! - [`VorbisPush`], `stb_vorbis`'s "push" API: the decoder is handed the file a piece at a time,
//!   as the bytes arrive, and gives a frame whenever it has the whole of one.
//! - [`VorbisPacketDecoder`], a container-agnostic raw packet decoder for demuxed Vorbis streams
//!   (such as multiplexed `.ogv` video, WebM/Matroska, or custom archives), plus
//!   `VorbisHeaderUnpacker` when the optional `ogg` feature (`ogg_nrp`) is enabled.
//!
//! Both Vorbis I floor types — Floor 1 (piecewise linear) and legacy Floor 0 (Bark-scale LSP) —
//! are supported, and the entire in-memory pull, push, and packet decoding API (including seeking
//! and the optional `ogg` bridge) works in `#![no_std]` + `alloc` (`default-features = false`).
//!
//! `stb_vorbis`'s tables depend a little on how it is built, and so do its samples in their last
//! bits: [`Pi`] chooses which build to be the same as.
//!
//! Where `stb_vorbis` would read or write outside its buffers on a broken file, this stops or
//! reads zeros instead; on files that are valid the two agree.

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![forbid(unsafe_code)]
// The code follows stb_vorbis's line for line, and these are its shapes.
#![allow(
    clippy::needless_range_loop,
    clippy::collapsible_if,
    clippy::manual_range_contains,
    clippy::manual_rotate,
    clippy::implicit_saturating_sub,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]

extern crate alloc;

mod codebook;
mod decode;
mod io;
pub(crate) mod math;
mod mdct;
mod packet;
mod push;
mod samples;
mod seek;
mod setup;
mod tables;

use alloc::vec;
use alloc::vec::Vec;
use decode::{DecoderState, vorbis_decode_packet, vorbis_finish_frame};
#[cfg(feature = "std")]
use io::FileIo;
use io::{Io, IoState, ProbedPage};
use setup::Setup;
#[cfg(feature = "std")]
use std::io::{Read, Seek, SeekFrom};
#[cfg(feature = "std")]
use std::path::Path;

#[cfg(feature = "ogg")]
#[cfg_attr(docsrs, doc(cfg(feature = "ogg")))]
pub use packet::VorbisHeaderUnpacker;
pub use packet::{AudioFrame, AudioFrameIter, VorbisPacketDecoder};
pub use push::{PushFrame, VorbisPush};

/// The most channels a stream may have (`STB_VORBIS_MAX_CHANNELS`).
pub const MAX_CHANNELS: usize = 16;

/// Default upper bound (64 MiB) on cumulative heap allocations made while parsing Vorbis headers.
pub const DEFAULT_MAX_SETUP_BYTES: usize = 64 * 1024 * 1024;

/// Why a file could not be opened, decoded or searched: `stb_vorbis`'s `STBVorbisError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VorbisError {
    /// Not a real error: [`VorbisPush`] needs more of the file than it was handed.
    NeedMoreData = 1,
    /// Can't mix the push and pull APIs. (Here they are separate types, so this can't happen.)
    InvalidApiMixing = 2,
    /// Not enough memory (or setup/output allocation exceeded limits).
    OutOfMemory = 3,
    /// The stream uses an unsupported feature.
    FeatureNotSupported = 4,
    /// More than [`MAX_CHANNELS`] channels.
    TooManyChannels = 5,
    /// The file could not be opened (or is 2 GiB or larger).
    FileOpenFailure = 6,
    /// Can't seek in a file of unknown length.
    SeekWithoutLength = 7,
    /// The file is truncated.
    UnexpectedEof = 10,
    /// Seek past the end of the file.
    SeekInvalid = 11,

    /// The Vorbis setup header is corrupt or invalid.
    InvalidSetup = 20,
    /// An audio packet or stream structure is corrupt or invalid.
    InvalidStream = 21,

    /// Expected an `"OggS"` page capture pattern, and did not find one.
    MissingCapturePattern = 30,
    /// Unsupported Ogg stream structure version (must be 0).
    InvalidStreamStructureVersion = 31,
    /// An Ogg page's continued-packet flag does not match packet state.
    ContinuedPacketFlagInvalid = 32,
    /// An Ogg page belongs to a different logical stream serial number.
    IncorrectStreamSerialNumber = 33,
    /// The first Ogg page is not a valid Vorbis identification header.
    InvalidFirstPage = 34,
    /// Expected an audio packet (leading bit 0), got a non-audio packet.
    BadPacketType = 35,
    /// Could not find the last Ogg page to determine stream length.
    CantFindLastPage = 36,
    /// Seeking to the requested sample failed.
    SeekFailed = 37,
    /// Ogg Skeleton (`fishead`) streams are not supported directly by [`Vorbis::open`].
    OggSkeletonNotSupported = 38,
}

impl VorbisError {
    /// `stb_vorbis`'s integer code for the error.
    #[must_use]
    pub const fn code(self) -> i32 {
        self as i32
    }

    /// Converts an `stb_vorbis` integer error code back into [`VorbisError`], or `None` if `code`
    /// does not correspond to a known variant.
    #[must_use]
    pub const fn from_code(code: i32) -> Option<Self> {
        match code {
            1 => Some(Self::NeedMoreData),
            2 => Some(Self::InvalidApiMixing),
            3 => Some(Self::OutOfMemory),
            4 => Some(Self::FeatureNotSupported),
            5 => Some(Self::TooManyChannels),
            6 => Some(Self::FileOpenFailure),
            7 => Some(Self::SeekWithoutLength),
            10 => Some(Self::UnexpectedEof),
            11 => Some(Self::SeekInvalid),
            20 => Some(Self::InvalidSetup),
            21 => Some(Self::InvalidStream),
            30 => Some(Self::MissingCapturePattern),
            31 => Some(Self::InvalidStreamStructureVersion),
            32 => Some(Self::ContinuedPacketFlagInvalid),
            33 => Some(Self::IncorrectStreamSerialNumber),
            34 => Some(Self::InvalidFirstPage),
            35 => Some(Self::BadPacketType),
            36 => Some(Self::CantFindLastPage),
            37 => Some(Self::SeekFailed),
            38 => Some(Self::OggSkeletonNotSupported),
            _ => None,
        }
    }
}

impl core::fmt::Display for VorbisError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let text = match self {
            VorbisError::NeedMoreData => "more data is needed",
            VorbisError::InvalidApiMixing => "the push and pull APIs can't be mixed",
            VorbisError::OutOfMemory => "not enough memory",
            VorbisError::FeatureNotSupported => "the stream uses an unsupported feature",
            VorbisError::TooManyChannels => "the stream has too many channels",
            VorbisError::FileOpenFailure => "the file could not be opened",
            VorbisError::SeekWithoutLength => "can't seek in a stream of unknown length",
            VorbisError::UnexpectedEof => "the file ends too early",
            VorbisError::SeekInvalid => "seek past the end of the stream",
            VorbisError::InvalidSetup => "the Vorbis setup header is invalid",
            VorbisError::InvalidStream => "the Vorbis stream is invalid",
            VorbisError::MissingCapturePattern => "an Ogg page does not start where one should",
            VorbisError::InvalidStreamStructureVersion => "unknown Ogg stream structure version",
            VorbisError::ContinuedPacketFlagInvalid => {
                "an Ogg page's continued-packet flag is wrong"
            }
            VorbisError::IncorrectStreamSerialNumber => {
                "an Ogg page has another stream's serial number"
            }
            VorbisError::InvalidFirstPage => {
                "the first Ogg page is not a Vorbis identification header"
            }
            VorbisError::BadPacketType => "a packet is not an audio packet",
            VorbisError::CantFindLastPage => "the last Ogg page could not be found",
            VorbisError::SeekFailed => "the seek failed",
            VorbisError::OggSkeletonNotSupported => "Ogg Skeleton streams are not supported",
        };
        f.write_str(text)
    }
}

impl core::error::Error for VorbisError {}

/// Which `stb_vorbis` build's trigonometric tables to match. Its tables are made with the C
/// library's `M_PI`, and where the library's headers don't have that, with a constant of its own,
/// which is a `float`: the samples then differ in their last bits (and now and then a 16-bit
/// sample by one).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Pi {
    /// `M_PI` from `<math.h>`, a `double`: `stb_vorbis` as gcc and clang build it (Linux, macOS,
    /// MinGW), as C or as C++.
    #[default]
    Double,
    /// `stb_vorbis`'s own `3.14159265358979323846264f`, in a C program: as Microsoft's compiler
    /// builds it, unless `_USE_MATH_DEFINES` is set.
    Float,
    /// `stb_vorbis`'s own `3.14159265358979323846264f`, in a C++ program (the file included in,
    /// or compiled as, C++): the angles of some tables are then floats, and C++ takes their
    /// `cos` and `sin` with the float functions (`cosf`, `sinf`) where C takes the double ones.
    FloatCpp,
}

/// Iterator over valid UTF-8 `"KEY=value"` user comments in a Vorbis comment header.
#[derive(Clone, Debug)]
pub struct CommentTags<'a> {
    comments: core::slice::Iter<'a, Vec<u8>>,
}

impl<'a> CommentTags<'a> {
    pub(crate) fn new(comments: &'a [Vec<u8>]) -> Self {
        Self {
            comments: comments.iter(),
        }
    }
}

impl<'a> Iterator for CommentTags<'a> {
    type Item = (&'a str, &'a str);

    fn next(&mut self) -> Option<Self::Item> {
        for raw in self.comments.by_ref() {
            if let Ok(text) = core::str::from_utf8(raw)
                && let Some(pair) = text.split_once('=')
            {
                return Some(pair);
            }
        }
        None
    }
}

#[cfg(feature = "std")]
impl Vorbis<'static> {
    /// Opens an Ogg Vorbis file on disk by its name (`stb_vorbis_open_filename`). The file is
    /// read as it is decoded, not all at once, so a long file takes no more memory than a
    /// short one.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::FileOpenFailure`] if the file cannot be opened or is 2 GiB or
    /// larger, or another [`VorbisError`] if the Vorbis headers are invalid.
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn open_filename<P: AsRef<Path>>(filename: P) -> Result<Vorbis<'static>, VorbisError> {
        Vorbis::open_filename_with_pi(filename, Pi::default())
    }

    /// [`Vorbis::open_filename`], for the samples of one build of `stb_vorbis` or another.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::FileOpenFailure`] if the file cannot be opened or is 2 GiB or
    /// larger, or another [`VorbisError`] if the Vorbis headers are invalid.
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn open_filename_with_pi<P: AsRef<Path>>(
        filename: P,
        pi: Pi,
    ) -> Result<Vorbis<'static>, VorbisError> {
        let file = std::fs::File::open(filename).map_err(|_| VorbisError::FileOpenFailure)?;
        Vorbis::open_file_with_pi(file, pi)
    }
}

/// Basic stream parameters (`stb_vorbis_info`, without its C memory figures).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VorbisInfo {
    /// Audio sample rate in Hz.
    pub sample_rate: u32,
    /// Number of audio channels (`1..=MAX_CHANNELS`).
    pub channels: usize,
    /// The maximum number of PCM samples per channel a single frame can yield.
    pub max_frame_size: usize,
}

/// A pull-mode decoder over an Ogg Vorbis stream held in memory or read from a seekable reader
/// (`stb_vorbis`'s `stb_vorbis *` from `stb_vorbis_open_memory` / `stb_vorbis_open_file`).
pub struct Vorbis<'a> {
    pub(crate) io_state: IoState,
    pub(crate) data: &'a [u8],
    #[cfg(feature = "std")]
    pub(crate) file: Option<FileIo<'a>>,
    pub(crate) setup: Setup,
    pub(crate) state: DecoderState,
    pub(crate) p_last: ProbedPage,
    pub(crate) total_samples: u32,
}

impl core::fmt::Debug for Vorbis<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Vorbis")
            .field("info", &self.info())
            .field("sample_offset", &self.sample_offset())
            .field("file_offset", &self.file_offset())
            .field("is_eof", &self.is_eof())
            .finish_non_exhaustive()
    }
}

impl<'a> Vorbis<'a> {
    #[inline]
    pub(crate) fn io(&mut self) -> Io<'_, 'a> {
        Io {
            state: &mut self.io_state,
            data: self.data,
            #[cfg(feature = "std")]
            file: self.file.as_mut(),
            #[cfg(not(feature = "std"))]
            _marker: core::marker::PhantomData,
        }
    }

    pub(crate) fn vorbis_pump_first_frame(&mut self) -> bool {
        let decoded = {
            let mut io = Io {
                state: &mut self.io_state,
                data: self.data,
                #[cfg(feature = "std")]
                file: self.file.as_mut(),
                #[cfg(not(feature = "std"))]
                _marker: core::marker::PhantomData,
            };
            vorbis_decode_packet(&mut io, &self.setup, &mut self.state)
        };
        match decoded {
            Some((len, left, right)) => {
                vorbis_finish_frame(&self.setup, &mut self.state, len, left, right);
                true
            }
            None => false,
        }
    }

    /// Opens a whole Ogg Vorbis file in memory (`stb_vorbis_open_memory`): reads its headers and
    /// prepares to decode from its start.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::FileOpenFailure`] if `data` exceeds `i32::MAX` bytes, or another
    /// [`VorbisError`] if the Ogg/Vorbis headers are invalid.
    pub fn open(data: &'a [u8]) -> Result<Vorbis<'a>, VorbisError> {
        Vorbis::open_with_pi(data, Pi::default())
    }

    /// [`Vorbis::open`], for the samples of one build of `stb_vorbis` or another.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::FileOpenFailure`] if `data` exceeds `i32::MAX` bytes, or another
    /// [`VorbisError`] if the Ogg/Vorbis headers are invalid.
    pub fn open_with_pi(data: &'a [u8], pi: Pi) -> Result<Vorbis<'a>, VorbisError> {
        // (stb_vorbis takes the length as an int, and keeps places in the file in 32 bits.)
        if data.len() > i32::MAX as usize {
            return Err(VorbisError::FileOpenFailure);
        }
        let mut io_state = IoState::new();
        let setup = {
            let mut io = Io::new_memory(&mut io_state, data);
            setup::start_decoder(&mut io, pi)?
        };
        let state = DecoderState::new(&setup);
        let mut vorbis = Vorbis {
            io_state,
            data,
            #[cfg(feature = "std")]
            file: None,
            setup,
            state,
            p_last: ProbedPage::default(),
            total_samples: 0,
        };
        vorbis.vorbis_pump_first_frame();
        Ok(vorbis)
    }

    /// Opens an Ogg Vorbis stream read incrementally from `file` (`stb_vorbis_open_file`): the
    /// stream runs from `file`'s current position to its end.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::FileOpenFailure`] if seeking fails, the current position is past the
    /// end of the stream, or the stream reaches 2 GiB or beyond; or another [`VorbisError`] if the
    /// headers are invalid.
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn open_file<R: Read + Seek + Send + Sync + 'a>(
        file: R,
    ) -> Result<Vorbis<'a>, VorbisError> {
        Vorbis::open_file_with_pi(file, Pi::default())
    }

    /// [`Vorbis::open_file`], for the samples of one build of `stb_vorbis` or another.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::FileOpenFailure`] if seeking fails, `start > end`, or the file
    /// offset/length exceeds `i32::MAX` (2 GiB); or another [`VorbisError`] if the headers are
    /// invalid.
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn open_file_with_pi<R: Read + Seek + Send + Sync + 'a>(
        mut file: R,
        pi: Pi,
    ) -> Result<Vorbis<'a>, VorbisError> {
        let length = (|| {
            let start = file.stream_position()?;
            let end = file.seek(SeekFrom::End(0))?;
            file.seek(SeekFrom::Start(start))?;
            let Some(len) = end.checked_sub(start) else {
                return Err(std::io::Error::from(std::io::ErrorKind::InvalidInput));
            };
            if end > i32::MAX as u64 {
                return Err(std::io::Error::from(std::io::ErrorKind::InvalidInput));
            }
            Ok::<u32, std::io::Error>(len as u32)
        })()
        .map_err(|_| VorbisError::FileOpenFailure)?;
        Vorbis::open_file_section_inner(file, length, pi, false)
    }

    /// Opens an Ogg Vorbis stream that is a part of a file on disk
    /// (`stb_vorbis_open_file_section`): it starts where `file` is now and is `length` bytes
    /// long. Matching `stb_vorbis`, `length` bounds stream-length probing and seeking while
    /// sequential page reads continue until EOS or physical EOF; use
    /// [`Vorbis::open_file_section_bounded`] to also hard-cap underlying reads to `length` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::FileOpenFailure`] if `file`'s start position cannot be determined or
    /// exceeds `u32::MAX`, or another [`VorbisError`] if the headers are invalid.
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn open_file_section<R: Read + Seek + Send + Sync + 'a>(
        file: R,
        length: u32,
    ) -> Result<Vorbis<'a>, VorbisError> {
        Vorbis::open_file_section_with_pi(file, length, Pi::default())
    }

    /// [`Vorbis::open_file_section`], for the samples of one build of `stb_vorbis` or another.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::FileOpenFailure`] if `file`'s start position cannot be determined or
    /// exceeds `u32::MAX`, or another [`VorbisError`] if the headers are invalid.
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn open_file_section_with_pi<R: Read + Seek + Send + Sync + 'a>(
        file: R,
        length: u32,
        pi: Pi,
    ) -> Result<Vorbis<'a>, VorbisError> {
        Vorbis::open_file_section_inner(file, length, pi, false)
    }

    /// Opens an embedded Ogg Vorbis section of `length` bytes starting at `file`'s current
    /// position, strictly clamping all reads and seeks so no byte past `start + length` is ever
    /// read from `file`.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::FileOpenFailure`] if `file`'s start position cannot be determined or
    /// exceeds `u32::MAX`, or another [`VorbisError`] if the headers within those `length` bytes
    /// are truncated or invalid.
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn open_file_section_bounded<R: Read + Seek + Send + Sync + 'a>(
        file: R,
        length: u32,
    ) -> Result<Vorbis<'a>, VorbisError> {
        Vorbis::open_file_section_bounded_with_pi(file, length, Pi::default())
    }

    /// [`Vorbis::open_file_section_bounded`], for the samples of one build of `stb_vorbis` or
    /// another.
    ///
    /// # Errors
    ///
    /// Returns [`VorbisError::FileOpenFailure`] if `file`'s start position cannot be determined or
    /// exceeds `u32::MAX`, or another [`VorbisError`] if the headers are invalid.
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn open_file_section_bounded_with_pi<R: Read + Seek + Send + Sync + 'a>(
        file: R,
        length: u32,
        pi: Pi,
    ) -> Result<Vorbis<'a>, VorbisError> {
        Vorbis::open_file_section_inner(file, length, pi, true)
    }

    #[cfg(feature = "std")]
    fn open_file_section_inner<R: Read + Seek + Send + Sync + 'a>(
        mut file: R,
        length: u32,
        pi: Pi,
        bounded: bool,
    ) -> Result<Vorbis<'a>, VorbisError> {
        let start = file
            .stream_position()
            .ok()
            .and_then(|start| u32::try_from(start).ok())
            .ok_or(VorbisError::FileOpenFailure)?;
        let mut io_state = IoState::new();
        let mut file_io = FileIo::new(alloc::boxed::Box::new(file), start, length, bounded);
        let setup = {
            let mut io = Io {
                state: &mut io_state,
                data: &[],
                file: Some(&mut file_io),
            };
            setup::start_decoder(&mut io, pi)?
        };
        let state = DecoderState::new(&setup);
        let mut vorbis = Vorbis {
            io_state,
            data: &[],
            file: Some(file_io),
            setup,
            state,
            p_last: ProbedPage::default(),
            total_samples: 0,
        };
        vorbis.vorbis_pump_first_frame();
        Ok(vorbis)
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
        core::str::from_utf8(&self.setup.vendor).ok()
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

    /// Whether the decoder has reached the end of the stream and all buffered samples have been
    /// consumed.
    #[must_use]
    pub fn is_eof(&self) -> bool {
        (self.io_state.eof || self.io_state.eos) && self.frame_left() == 0
    }

    /// The last error, which this forgets (`stb_vorbis_get_error`).
    pub fn take_error(&mut self) -> Option<VorbisError> {
        self.io_state.error.take()
    }

    /// The sample the next frame starts at, when that is known (`stb_vorbis_get_sample_offset`).
    #[must_use]
    pub fn sample_offset(&self) -> Option<u32> {
        self.state
            .current_loc_valid
            .then_some(self.state.current_loc)
    }

    /// Where in the file the decoder is (`stb_vorbis_get_file_offset`).
    #[must_use]
    pub fn file_offset(&self) -> u32 {
        if self.io_state.push_mode || self.io_state.packet_mode {
            return 0;
        }
        #[cfg(feature = "std")]
        if let Some(file) = &self.file {
            return file.pos.wrapping_sub(u64::from(file.start)) as u32;
        }
        self.io_state.pos as u32
    }

    /// Decodes the next frame (`stb_vorbis_get_frame_float`) and gives the number of samples
    /// in it for each channel; [`Vorbis::frame`] has them. 0 at the end of the stream; a frame
    /// can also hold no samples (the first one does), and the decoder then goes on.
    pub fn get_frame_float(&mut self) -> usize {
        let decoded = {
            let mut io = Io {
                state: &mut self.io_state,
                data: self.data,
                #[cfg(feature = "std")]
                file: self.file.as_mut(),
                #[cfg(not(feature = "std"))]
                _marker: core::marker::PhantomData,
            };
            vorbis_decode_packet(&mut io, &self.setup, &mut self.state)
        };
        let Some((len, left, right)) = decoded else {
            self.state.channel_buffer_start = 0;
            self.state.channel_buffer_end = 0;
            return 0;
        };
        let len = vorbis_finish_frame(&self.setup, &mut self.state, len, left, right);
        self.state.channel_buffer_start = left;
        self.state.channel_buffer_end = left + len;
        len.max(0) as usize
    }

    /// A channel's samples of the current frame that have not been handed out yet.
    #[must_use]
    pub fn frame(&self, channel: usize) -> &[f32] {
        self.state.frame_channel(channel, self.setup.blocksize[1])
    }

    fn frame_range(&self) -> (usize, usize) {
        self.state.frame_range(self.setup.blocksize[1])
    }

    fn frame_left(&self) -> usize {
        self.state.frame_left(self.setup.blocksize[1])
    }

    /// Decodes the next frame into 16-bit samples, a slice for each channel wanted
    /// (`stb_vorbis_get_frame_short`): at most as many samples as the shortest slice holds.
    /// Gives the number of samples written to each.
    pub fn get_frame_short(&mut self, buffers: &mut [&mut [i16]]) -> usize {
        let room = buffers.iter().map(|buffer| buffer.len()).min().unwrap_or(0);
        let len = self.get_frame_float().min(room);
        if len != 0 {
            let start = self.frame_range().0;
            samples::convert_samples_short(
                buffers,
                0,
                self.setup.channels,
                &self.state.channel_buffers,
                start,
                len,
            );
        }
        len
    }

    /// Decodes the next frame into interleaved 16-bit samples for `num_c` channels
    /// (`stb_vorbis_get_frame_short_interleaved`). Gives the number of samples per channel.
    pub fn get_frame_short_interleaved(&mut self, num_c: usize, buffer: &mut [i16]) -> usize {
        if num_c == 0 {
            return 0;
        }
        if num_c == 1 {
            return self.get_frame_short(&mut [buffer]);
        }
        let mut len = self.get_frame_float();
        if len != 0 {
            len = len.min(buffer.len() / num_c);
            if len != 0 {
                let start = self.frame_range().0;
                samples::convert_channels_short_interleaved(
                    num_c,
                    buffer,
                    self.setup.channels,
                    &self.state.channel_buffers,
                    start,
                    len,
                );
            }
        }
        len
    }

    /// Fills `buffer` with interleaved 16-bit samples for `channels` channels, decoding as
    /// many frames as that takes (`stb_vorbis_get_samples_short_interleaved`). Gives the
    /// number of samples per channel; less than asked at the end of the stream.
    pub fn get_samples_short_interleaved(&mut self, channels: usize, buffer: &mut [i16]) -> usize {
        if channels == 0 {
            return 0;
        }
        let len = buffer.len() / channels;
        let mut n = 0usize;
        while n < len {
            let k = self.frame_left().min(len - n);
            if k != 0 {
                let start = self.frame_range().0;
                samples::convert_channels_short_interleaved(
                    channels,
                    &mut buffer[n * channels..],
                    self.setup.channels,
                    &self.state.channel_buffers,
                    start,
                    k,
                );
            }
            n += k;
            self.state.channel_buffer_start += k as i32;
            if n == len {
                break;
            }
            if !self.next_frame() {
                break;
            }
        }
        n
    }

    /// Fills a slice of 16-bit samples for each channel wanted (`stb_vorbis_get_samples_short`).
    /// Gives the number of samples written to each.
    pub fn get_samples_short(&mut self, buffers: &mut [&mut [i16]]) -> usize {
        let len = buffers.iter().map(|buffer| buffer.len()).min().unwrap_or(0);
        let mut n = 0usize;
        while n < len {
            let k = self.frame_left().min(len - n);
            if k != 0 {
                let start = self.frame_range().0;
                samples::convert_samples_short(
                    buffers,
                    n,
                    self.setup.channels,
                    &self.state.channel_buffers,
                    start,
                    k,
                );
            }
            n += k;
            self.state.channel_buffer_start += k as i32;
            if n == len {
                break;
            }
            if !self.next_frame() {
                break;
            }
        }
        n
    }

    /// Fills `buffer` with interleaved float samples for `channels` channels
    /// (`stb_vorbis_get_samples_float_interleaved`); channels the stream doesn't have are
    /// silent, and ones it has beyond `channels` are left out. Gives the number of samples per
    /// channel.
    pub fn get_samples_float_interleaved(&mut self, channels: usize, buffer: &mut [f32]) -> usize {
        if channels == 0 {
            return 0;
        }
        let len = buffer.len() / channels;
        let z = self.setup.channels.min(channels);
        let mut n = 0usize;
        let mut at = 0usize;
        while n < len {
            let k = self.frame_left().min(len - n);
            let start = self.frame_range().0;
            for j in 0..k {
                for i in 0..z {
                    buffer[at] = self.state.channel_buffers.channel_slice(i)[start + j];
                    at += 1;
                }
                for _ in z..channels {
                    buffer[at] = 0.0;
                    at += 1;
                }
            }
            n += k;
            self.state.channel_buffer_start += k as i32;
            if n == len {
                break;
            }
            if !self.next_frame() {
                break;
            }
        }
        n
    }

    /// Fills a slice of float samples for each channel wanted (`stb_vorbis_get_samples_float`).
    /// Gives the number of samples written to each.
    pub fn get_samples_float(&mut self, buffers: &mut [&mut [f32]]) -> usize {
        let num_samples = buffers.iter().map(|buffer| buffer.len()).min().unwrap_or(0);
        let z = self.setup.channels.min(buffers.len());
        let mut n = 0usize;
        while n < num_samples {
            let k = self.frame_left().min(num_samples - n);
            if k != 0 {
                let start = self.frame_range().0;
                for (i, buffer) in buffers.iter_mut().enumerate() {
                    if i < z {
                        let src = &self.state.channel_buffers.channel_slice(i)[start..start + k];
                        buffer[n..n + k].copy_from_slice(src);
                    } else {
                        buffer[n..n + k].fill(0.0);
                    }
                }
            }
            n += k;
            self.state.channel_buffer_start += k as i32;
            if n == num_samples {
                break;
            }
            if !self.next_frame() {
                break;
            }
        }
        n
    }

    fn next_frame(&mut self) -> bool {
        self.get_frame_float() != 0
    }
}

/// Decodes a whole file in memory to interleaved 16-bit samples (`stb_vorbis_decode_memory`):
/// `(channels, sample rate, samples)`.
///
/// # Errors
///
/// Returns a [`VorbisError`] if opening the stream fails or if growing the decoded sample buffer
/// runs out of memory ([`VorbisError::OutOfMemory`]).
pub fn decode_memory(data: &[u8]) -> Result<(usize, u32, Vec<i16>), VorbisError> {
    decode_memory_with_pi(data, Pi::default())
}

/// [`decode_memory`], for the samples of one build of `stb_vorbis` or another.
///
/// # Errors
///
/// Returns a [`VorbisError`] if opening the stream fails or if growing the decoded sample buffer
/// runs out of memory ([`VorbisError::OutOfMemory`]).
pub fn decode_memory_with_pi(data: &[u8], pi: Pi) -> Result<(usize, u32, Vec<i16>), VorbisError> {
    decode_all(Vorbis::open_with_pi(data, pi)?)
}

/// Decodes a whole file on disk to interleaved 16-bit samples (`stb_vorbis_decode_filename`):
/// `(channels, sample rate, samples)`.
///
/// # Errors
///
/// Returns a [`VorbisError`] if opening the file fails or if growing the decoded sample buffer
/// runs out of memory ([`VorbisError::OutOfMemory`]).
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn decode_filename<P: AsRef<Path>>(filename: P) -> Result<(usize, u32, Vec<i16>), VorbisError> {
    decode_filename_with_pi(filename, Pi::default())
}

/// [`decode_filename`], for the samples of one build of `stb_vorbis` or another.
///
/// # Errors
///
/// Returns a [`VorbisError`] if opening the file fails or if growing the decoded sample buffer
/// runs out of memory ([`VorbisError::OutOfMemory`]).
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn decode_filename_with_pi<P: AsRef<Path>>(
    filename: P,
    pi: Pi,
) -> Result<(usize, u32, Vec<i16>), VorbisError> {
    decode_all(Vorbis::open_filename_with_pi(filename, pi)?)
}

/// Decodes everything a decoder has from where it is to the end, using fallible capacity growth.
fn decode_all(mut vorbis: Vorbis) -> Result<(usize, u32, Vec<i16>), VorbisError> {
    let info = vorbis.info();
    let limit = info
        .channels
        .checked_mul(4096)
        .ok_or(VorbisError::OutOfMemory)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(limit)
        .map_err(|_| VorbisError::OutOfMemory)?;
    samples.resize(limit, 0i16);
    let mut offset = 0usize;
    loop {
        let n = vorbis.get_frame_short_interleaved(info.channels, &mut samples[offset..]);
        if n == 0 {
            break;
        }
        offset += n * info.channels;
        if samples.len() - offset < limit {
            let add = samples.len();
            samples
                .try_reserve_exact(add)
                .map_err(|_| VorbisError::OutOfMemory)?;
            samples.resize(samples.len() + add, 0);
        }
    }
    samples.truncate(offset);
    Ok((info.channels, info.sample_rate, samples))
}

/// Bit-packer used to synthesize minimal in-memory Vorbis streams for runnable doctests.
#[doc(hidden)]
struct BitPack {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitPack {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write(&mut self, mut val: u32, mut count: u8) {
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

    fn write_bytes(&mut self, slice: &[u8]) {
        for &b in slice {
            self.write(u32::from(b), 8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

/// Builds `(ident, comment, setup, audio_packets)` for a minimal spec-valid 1-channel 44.1 kHz
/// Vorbis stream so doctests can execute completely in memory without touching the filesystem.
#[doc(hidden)]
#[must_use]
pub fn __doctest_tiny_packets() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<Vec<u8>>) {
    // 1. Identification header (30 bytes): 1 channel, 44100 Hz, blocksize 64 & 64 (2^6).
    let mut ident = Vec::with_capacity(30);
    ident.push(1);
    ident.extend_from_slice(b"vorbis");
    ident.extend_from_slice(&0u32.to_le_bytes()); // version
    ident.push(1); // channels = 1
    ident.extend_from_slice(&44100u32.to_le_bytes()); // sample_rate
    ident.extend_from_slice(&0u32.to_le_bytes()); // bitrate_max
    ident.extend_from_slice(&0u32.to_le_bytes()); // bitrate_nom
    ident.extend_from_slice(&0u32.to_le_bytes()); // bitrate_min
    ident.push((6 << 4) | 6); // blocksize_0 = 64, blocksize_1 = 64
    ident.push(1); // framing = 1

    // 2. Comment header: vendor "rustb", 1 comment "TITLE=tiny".
    let mut comment = Vec::new();
    comment.push(3);
    comment.extend_from_slice(b"vorbis");
    comment.extend_from_slice(&5u32.to_le_bytes());
    comment.extend_from_slice(b"rustb");
    comment.extend_from_slice(&1u32.to_le_bytes());
    comment.extend_from_slice(&10u32.to_le_bytes());
    comment.extend_from_slice(b"TITLE=tiny");
    comment.push(1); // framing = 1

    // 3. Minimal Setup header: 1 codebook (2 entries of length 1), 1 Floor1 (0 partitions),
    //    1 Residue (type 1, begin=0, end=0), 1 Mapping, 1 Mode (blockflag 0).
    let mut setup = BitPack::new();
    setup.write(5, 8);
    setup.write_bytes(b"vorbis");
    // codebook_count - 1 = 0 (1 codebook)
    setup.write(0, 8);
    setup.write_bytes(&[0x42, 0x43, 0x56]); // sync
    setup.write(1, 16); // dimensions = 1
    setup.write(2, 24); // entries = 2
    setup.write(0, 1); // ordered = 0
    setup.write(0, 1); // sparse = 0
    setup.write(0, 5); // entry 0 length = 1
    setup.write(0, 5); // entry 1 length = 1
    setup.write(0, 4); // lookup_type = 0
    // time domain transforms: count - 1 = 0, value = 0
    setup.write(0, 6);
    setup.write(0, 16);
    // floors: count - 1 = 0, floor_type = 1
    setup.write(0, 6);
    setup.write(1, 16);
    setup.write(0, 5); // partitions = 0
    setup.write(0, 2); // multiplier - 1 = 0 (multiplier 1, range 256)
    setup.write(4, 4); // rangebits = 4
    // residues: count - 1 = 0, residue_type = 1
    setup.write(0, 6);
    setup.write(1, 16);
    setup.write(0, 24); // begin = 0
    setup.write(0, 24); // end = 0
    setup.write(0, 24); // part_size - 1 = 0
    setup.write(0, 6); // classifications - 1 = 0
    setup.write(0, 8); // classbook = 0
    setup.write(0, 3); // cascade low = 0
    setup.write(0, 1); // cascade high_flag = 0
    // mappings: count - 1 = 0, mapping_type = 0
    setup.write(0, 6);
    setup.write(0, 16);
    setup.write(0, 1); // submaps = 1
    setup.write(0, 1); // coupling = 0
    setup.write(0, 2); // reserved = 0
    setup.write(0, 8); // time discard
    setup.write(0, 8); // submap_floor[0] = 0
    setup.write(0, 8); // submap_residue[0] = 0
    // modes: count - 1 = 0
    setup.write(0, 6);
    setup.write(0, 1); // blockflag = 0
    setup.write(0, 16); // windowtype = 0
    setup.write(0, 16); // transformtype = 0
    setup.write(0, 8); // mapping = 0
    setup.write(1, 1); // framing = 1
    let setup = setup.finish();

    // 4. Three minimal audio packets (packet_type=0, mode=0 (0 bits), floor_nonzero=1, y0=128, y1=128).
    let mut pkt = BitPack::new();
    pkt.write(0, 1); // audio packet
    pkt.write(1, 1); // floor nonzero = 1
    pkt.write(200, 8); // y0
    pkt.write(200, 8); // y1
    let p = pkt.finish();
    (ident, comment, setup, vec![p.clone(), p.clone(), p])
}

/// Wraps [`__doctest_tiny_packets`] into a valid CRC-checked Ogg Vorbis byte stream for doctests.
#[doc(hidden)]
#[must_use]
pub fn __doctest_tiny_ogg() -> Vec<u8> {
    fn ogg_page(flag: u8, granule: u64, serial: u32, seq: u32, packets: &[&[u8]]) -> Vec<u8> {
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
        let mut page = Vec::with_capacity(27 + segments.len() + body.len());
        page.extend_from_slice(b"OggS");
        page.push(0); // version
        page.push(flag);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&serial.to_le_bytes());
        page.extend_from_slice(&seq.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes()); // crc placeholder
        page.push(segments.len() as u8);
        page.extend_from_slice(&segments);
        page.extend_from_slice(&body);
        let mut crc = 0u32;
        for &b in &page {
            crc = seek::crc32_update(crc, b);
        }
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        page
    }

    let (ident, comment, setup, packets) = __doctest_tiny_packets();
    let serial = 0x1234_5678;
    let mut out = Vec::new();
    out.extend_from_slice(&ogg_page(0x02, 0, serial, 0, &[&ident]));
    out.extend_from_slice(&ogg_page(0x00, 0, serial, 1, &[&comment, &setup]));
    let refs: Vec<&[u8]> = packets.iter().map(Vec::as_slice).collect();
    out.extend_from_slice(&ogg_page(0x04, 64, serial, 2, &refs));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_core_error<E: core::error::Error>(err: &E) {
        assert!(err.source().is_none());
    }

    #[test]
    fn no_std_vorbis_pull_seek_push_and_packet_decode() {
        assert_core_error(&VorbisError::InvalidSetup);

        // 1. Decode synthetic Ogg & raw packets across all three Pi modes.
        let tiny_ogg = __doctest_tiny_ogg();
        for pi in [Pi::Double, Pi::Float, Pi::FloatCpp] {
            let (ch, rate, pcm) = decode_memory_with_pi(&tiny_ogg, pi).unwrap();
            assert_eq!((ch, rate, pcm.len()), (1, 44100, 64));
        }

        let (ident, comment, setup, packets) = __doctest_tiny_packets();
        let mut pkt_dec = VorbisPacketDecoder::from_headers(&ident, &comment, &setup).unwrap();
        let mut pkt_samples = 0usize;
        for pkt in &packets {
            pkt_samples += pkt_dec.decode_packet(pkt).unwrap().samples();
        }
        assert_eq!(pkt_samples, 64);

        // 2. Decode real stereo 48 kHz Vorbis audio from memory (exercises MDCT, Floor 1,
        //    residue, seeking, and VorbisPush under soft_math when `std` is disabled).
        let stereo = include_bytes!("../tests/data/stereo_48k_q5.ogg");
        let (ch, rate, whole_pcm) = decode_memory(stereo).unwrap();
        assert_eq!((ch, rate, whole_pcm.len()), (2, 48000, 96000));
        let peak = whole_pcm.iter().map(|&s| i32::from(s).abs()).max().unwrap();
        assert!(peak > 5000);

        let mut pull = Vorbis::open(stereo).unwrap();
        assert_eq!(pull.stream_length_in_samples(), 48000);
        pull.seek(24_000).unwrap();
        let mut mid = [0i16; 512];
        let got = pull.get_samples_short_interleaved(2, &mut mid);
        assert_eq!(got, 256);
        assert_eq!(&mid[..], &whole_pcm[48_000..48_512]);

        let (mut push, mut pos) = VorbisPush::open(stereo).unwrap();
        let mut push_samples = 0usize;
        while pos < stereo.len() {
            let step = push.decode_frame(&stereo[pos..]);
            assert!(step.bytes_used > 0);
            pos += step.bytes_used;
            push_samples += step.samples;
        }
        assert_eq!(push_samples, 48000);
    }
}
