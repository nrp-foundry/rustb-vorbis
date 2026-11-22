//! The three Vorbis headers (`stb_vorbis`'s `start_decoder`): identification, comments, and the
//! setup header with its codebooks, floors, residues, mappings and modes.

use crate::codebook::{Codebook, ilog, read_codebook};
use crate::io::{EOP, Io};
use crate::mdct::BlockTables;
use crate::{DEFAULT_MAX_SETUP_BYTES, Pi, VorbisError};

const VORBIS_PACKET_ID: i32 = 1;
const VORBIS_PACKET_COMMENT: i32 = 3;
const VORBIS_PACKET_SETUP: i32 = 5;

/// Tracks cumulative setup allocations against a byte budget so hostile headers cannot trigger
/// multi-gigabyte allocations or 32-bit capacity overflows.
pub(crate) struct SetupBudget {
    remaining: usize,
}

impl SetupBudget {
    #[inline]
    pub const fn new(limit: usize) -> Self {
        Self { remaining: limit }
    }

    #[inline]
    pub fn charge(&mut self, bytes: usize) -> Result<(), VorbisError> {
        self.remaining = self
            .remaining
            .checked_sub(bytes)
            .ok_or(VorbisError::OutOfMemory)?;
        Ok(())
    }

    pub fn alloc_vec<T: Clone>(&mut self, len: usize, fill: T) -> Result<Vec<T>, VorbisError> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(VorbisError::OutOfMemory)?;
        self.charge(bytes)?;
        let mut vec = Vec::new();
        vec.try_reserve_exact(len)
            .map_err(|_| VorbisError::OutOfMemory)?;
        vec.resize(len, fill);
        Ok(vec)
    }

    pub fn alloc_vec_with_capacity<T>(&mut self, cap: usize) -> Result<Vec<T>, VorbisError> {
        let bytes = cap
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(VorbisError::OutOfMemory)?;
        self.charge(bytes)?;
        let mut vec = Vec::new();
        vec.try_reserve_exact(cap)
            .map_err(|_| VorbisError::OutOfMemory)?;
        Ok(vec)
    }
}

/// Floor type 0: a Bark-scale Line Spectral Pair (LSP) filter curve (Vorbis I spec section 6.2).
pub(crate) struct Floor0 {
    pub order: u8,
    pub bark_map_size: u16,
    pub amplitude_bits: u8,
    pub amplitude_offset: u8,
    pub book_list: Vec<u8>,
    /// Precomputed Bark-scale map (length `blocksize[k] / 2 + 1`, ending with `-1`) for short
    /// and long blocks.
    pub bark_maps: [Vec<i32>; 2],
}

/// Floor type 1: a curve through points, drawn as line segments.
pub(crate) struct Floor1 {
    pub partitions: u8,
    pub partition_class_list: [u8; 32],
    pub class_dimensions: [u8; 16],
    pub class_subclasses: [u8; 16],
    pub class_masterbooks: [u8; 16],
    pub subclass_books: [[i16; 8]; 16],
    pub xlist: [u16; 31 * 8 + 2],
    pub sorted_order: [u8; 31 * 8 + 2],
    pub neighbors: [[u8; 2]; 31 * 8 + 2],
    pub multiplier: u8,
    pub rangebits: u8,
    pub values: i32,
}

pub(crate) enum Floor {
    Floor0(Floor0),
    Floor1(Box<Floor1>),
}

pub(crate) struct Residue {
    pub begin: u32,
    pub end: u32,
    pub part_size: u32,
    #[allow(dead_code)]
    pub classifications: u8,
    pub classbook: u8,
    pub classdata_entries: usize,
    pub classwords: usize,
    /// Flattened `classdata_entries * classwords` classification table.
    pub classdata: Vec<u8>,
    pub books: Vec<[i16; 8]>,
    /// How many of the eight passes there is anything to decode in: the last one that any
    /// classification has a codebook for, and at least the first, which reads the
    /// classifications. `stb_vorbis` goes through all eight, finding nothing to do in the rest.
    pub passes: usize,
}

impl Residue {
    #[inline(always)]
    pub fn classdata_row(&self, index: usize) -> Option<&[u8]> {
        if index >= self.classdata_entries {
            return None;
        }
        let start = index * self.classwords;
        Some(&self.classdata[start..start + self.classwords])
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct MappingChannel {
    pub magnitude: u8,
    pub angle: u8,
    pub mux: u8,
}

pub(crate) struct Mapping {
    pub coupling_steps: u16,
    pub chan: Vec<MappingChannel>,
    pub submaps: u8,
    pub submap_floor: [u8; 15],
    pub submap_residue: [u8; 15],
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Mode {
    pub blockflag: u8,
    pub mapping: u8,
}

/// Parsed Identification header fields.
#[derive(Clone, Copy)]
pub(crate) struct IdentHeader {
    pub sample_rate: u32,
    pub channels: usize,
    pub blocksize: [usize; 2],
}

/// What the headers say, and the tables made from it.
pub(crate) struct Setup {
    pub sample_rate: u32,
    pub channels: usize,
    pub vendor: Vec<u8>,
    pub comments: Vec<Vec<u8>>,
    pub blocksize: [usize; 2],
    pub codebooks: Vec<Codebook>,
    pub floors: Vec<Floor>,
    pub residue_types: Vec<u16>,
    pub residues: Vec<Residue>,
    pub mappings: Vec<Mapping>,
    pub modes: Vec<Mode>,
    pub tables: [BlockTables; 2],
    /// The most points any Floor 1 configuration has.
    pub longest_floorlist: usize,
    /// The largest `order` any Floor 0 configuration has.
    pub longest_floor0_order: usize,
    pub first_audio_page_offset: u32,
}

fn vorbis_validate(data: &[u8]) -> bool {
    data == b"vorbis"
}

/// Vorbis I specification `bark(x)` critical-band rate function (section 6.2.2).
fn bark(f: f64) -> f64 {
    13.1 * (0.00074 * f).atan() + 2.24 * (0.000_000_018_5 * f * f).atan() + 0.0001 * f
}

fn build_bark_map(
    n: usize,
    rate: u16,
    bark_map_size: u16,
    budget: &mut SetupBudget,
) -> Result<Vec<i32>, VorbisError> {
    let mut map = budget.alloc_vec(n + 1, 0i32)?;
    let nyquist_bark = bark(0.5 * f64::from(rate));
    let scale = f64::from(bark_map_size) / nyquist_bark;
    let max_entry = i32::from(bark_map_size) - 1;
    let rate_over_2n = f64::from(rate) / (2.0 * n as f64);
    for (i, slot) in map[..n].iter_mut().enumerate() {
        let foobar = (bark(i as f64 * rate_over_2n) * scale).floor() as i32;
        *slot = foobar.clamp(0, max_entry);
    }
    map[n] = -1;
    Ok(map)
}

fn read_floor0(
    f: &mut Io,
    codebook_count: i32,
    blocksize: [usize; 2],
    budget: &mut SetupBudget,
) -> Result<Floor0, VorbisError> {
    let order = f.get_bits(8) as u8;
    let rate = f.get_bits(16) as u16;
    let bark_map_size = f.get_bits(16) as u16;
    let amplitude_bits = f.get_bits(6) as u8;
    let amplitude_offset = f.get_bits(8) as u8;
    let num_books = f.get_bits(4) as usize + 1;

    if f.valid_bits == EOP || rate == 0 || bark_map_size == 0 || amplitude_bits > 63 {
        return Err(VorbisError::InvalidSetup);
    }

    let mut book_list = budget.alloc_vec_with_capacity(num_books)?;
    for _ in 0..num_books {
        let book = f.get_bits(8) as u8;
        if f.valid_bits == EOP || i32::from(book) >= codebook_count {
            return Err(VorbisError::InvalidSetup);
        }
        book_list.push(book);
    }

    let bark_maps = [
        build_bark_map(blocksize[0] >> 1, rate, bark_map_size, budget)?,
        build_bark_map(blocksize[1] >> 1, rate, bark_map_size, budget)?,
    ];

    Ok(Floor0 {
        order,
        bark_map_size,
        amplitude_bits,
        amplitude_offset,
        book_list,
        bark_maps,
    })
}

/// only run while parsing the header (3 times)
fn neighbors(x: &[u16], n: usize) -> (u8, u8) {
    let mut low = -1i32;
    let mut high = 65536i32;
    let (mut plow, mut phigh) = (0u8, 0u8);
    for (i, &val) in x.iter().enumerate().take(n) {
        let xi = i32::from(val);
        if xi > low && xi < i32::from(x[n]) {
            plow = i as u8;
            low = xi;
        }
        if xi < high && xi > i32::from(x[n]) {
            phigh = i as u8;
            high = xi;
        }
    }
    (plow, phigh)
}

/// A length-prefixed string of the comment header.
///
/// `stb_vorbis` allocates the length the header gives, whatever it is, and past the end of the
/// packet fills it with bytes of 255. This keeps the bytes the packet has, and is in the same
/// place in the file afterwards.
fn read_comment(f: &mut Io, budget: &mut SetupBudget) -> Result<Vec<u8>, VorbisError> {
    let len = f.get32_packet();
    // (stb_vorbis's allocation of len + 1 bytes fails.)
    if len < 0 || len == i32::MAX {
        return Err(VorbisError::OutOfMemory);
    }
    let mut text = Vec::new();
    for idx in 0..len as usize {
        let byte = f.get8_packet();
        if byte == EOP {
            if f.last_seg || f.packet_mode {
                // The packet is over: every byte from here on would be the same.
                break;
            }
            continue;
        }
        if idx.trailing_zeros() >= 12 {
            let chunk = ((len as usize) - idx).min(4096);
            budget.charge(chunk)?;
            text.try_reserve(chunk)
                .map_err(|_| VorbisError::OutOfMemory)?;
        }
        text.push(byte as u8);
    }
    Ok(text)
}

fn read_floor1(f: &mut Io, codebook_count: i32) -> Result<Box<Floor1>, VorbisError> {
    let mut g = Box::new(Floor1 {
        partitions: 0,
        partition_class_list: [0; 32],
        class_dimensions: [0; 16],
        class_subclasses: [0; 16],
        class_masterbooks: [0; 16],
        subclass_books: [[0; 8]; 16],
        xlist: [0; 250],
        sorted_order: [0; 250],
        neighbors: [[0; 2]; 250],
        multiplier: 0,
        rangebits: 0,
        values: 0,
    });
    let mut max_class = -1i32;
    g.partitions = f.get_bits(5) as u8;
    for j in 0..usize::from(g.partitions) {
        g.partition_class_list[j] = f.get_bits(4) as u8;
        max_class = max_class.max(i32::from(g.partition_class_list[j]));
    }
    for j in 0..=max_class {
        let j = j as usize;
        g.class_dimensions[j] = f.get_bits(3) as u8 + 1;
        g.class_subclasses[j] = f.get_bits(2) as u8;
        if g.class_subclasses[j] != 0 {
            g.class_masterbooks[j] = f.get_bits(8) as u8;
            if i32::from(g.class_masterbooks[j]) >= codebook_count {
                return Err(VorbisError::InvalidSetup);
            }
        }
        for k in 0..(1usize << g.class_subclasses[j]) {
            g.subclass_books[j][k] = f.get_bits(8) as i16 - 1;
            if i32::from(g.subclass_books[j][k]) >= codebook_count {
                return Err(VorbisError::InvalidSetup);
            }
        }
    }
    g.multiplier = f.get_bits(2) as u8 + 1;
    g.rangebits = f.get_bits(4) as u8;
    g.xlist[0] = 0;
    g.xlist[1] = (1u32 << g.rangebits) as u16;
    g.values = 2;
    for j in 0..usize::from(g.partitions) {
        let c = usize::from(g.partition_class_list[j]);
        for _ in 0..g.class_dimensions[c] {
            g.xlist[g.values as usize] = f.get_bits(i32::from(g.rangebits)) as u16;
            g.values += 1;
        }
    }
    // precompute the sorting
    let values = g.values as usize;
    let mut points: Vec<(u16, u16)> = (0..values).map(|j| (g.xlist[j], j as u16)).collect();
    points.sort_by_key(|point| point.0);
    if points.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(VorbisError::InvalidSetup);
    }
    for (j, point) in points.iter().enumerate() {
        g.sorted_order[j] = point.1 as u8;
    }
    // precompute the neighbors
    for j in 2..values {
        let (low, high) = neighbors(&g.xlist, j);
        g.neighbors[j] = [low, high];
    }
    Ok(g)
}

fn read_residue(
    f: &mut Io,
    codebooks: &[Codebook],
    budget: &mut SetupBudget,
) -> Result<(u16, Residue), VorbisError> {
    let codebook_count = codebooks.len() as i32;
    let mut residue_cascade = [0u8; 64];
    let residue_type = f.get_bits(16) as u16;
    if residue_type > 2 {
        return Err(VorbisError::InvalidSetup);
    }
    let begin = f.get_bits(24);
    let end = f.get_bits(24);
    if end < begin {
        return Err(VorbisError::InvalidSetup);
    }
    let part_size = f.get_bits(24) + 1;
    let classifications = f.get_bits(6) as u8 + 1;
    let classbook = f.get_bits(8) as u8;
    if i32::from(classbook) >= codebook_count {
        return Err(VorbisError::InvalidSetup);
    }
    for cascade in residue_cascade
        .iter_mut()
        .take(usize::from(classifications))
    {
        let mut high_bits = 0u8;
        let low_bits = f.get_bits(3) as u8;
        if f.get_bits(1) != 0 {
            high_bits = f.get_bits(5) as u8;
        }
        *cascade = high_bits.wrapping_mul(8).wrapping_add(low_bits);
    }
    let mut books = budget.alloc_vec(usize::from(classifications), [0i16; 8])?;
    for (j, row_books) in books.iter_mut().enumerate() {
        for (k, book) in row_books.iter_mut().enumerate() {
            if residue_cascade[j] & (1 << k) != 0 {
                *book = f.get_bits(8) as i16;
                if i32::from(*book) >= codebook_count {
                    return Err(VorbisError::InvalidSetup);
                }
            } else {
                *book = -1;
            }
        }
    }
    // Precompute flattened classifications table to avoid inner-loop mod/divide and
    // per-row heap allocations.
    let book = &codebooks[usize::from(classbook)];
    let classdata_entries = book.entries.max(0) as usize;
    let classwords = book.dimensions.max(0) as usize;
    let total_classdata = classdata_entries
        .checked_mul(classwords)
        .ok_or(VorbisError::OutOfMemory)?;
    let mut classdata = budget.alloc_vec(total_classdata, 0u8)?;
    if classwords > 0 {
        for j in 0..classdata_entries {
            let mut temp = j as i32;
            let row = &mut classdata[j * classwords..(j + 1) * classwords];
            for k in (0..classwords).rev() {
                row[k] = (temp % i32::from(classifications)) as u8;
                temp /= i32::from(classifications);
            }
        }
    }
    let passes = (1..8)
        .rev()
        .find(|&pass| books.iter().any(|row_books| row_books[pass] >= 0))
        .map_or(1, |last| last + 1);
    Ok((
        residue_type,
        Residue {
            begin,
            end,
            part_size,
            classifications,
            classbook,
            classdata_entries,
            classwords,
            classdata,
            books,
            passes,
        },
    ))
}

fn read_mapping(
    f: &mut Io,
    channels: usize,
    floor_count: usize,
    residue_count: usize,
) -> Result<Mapping, VorbisError> {
    let mapping_type = f.get_bits(16);
    if mapping_type != 0 {
        return Err(VorbisError::InvalidSetup);
    }
    let mut m = Mapping {
        coupling_steps: 0,
        chan: vec![MappingChannel::default(); channels],
        submaps: 1,
        submap_floor: [0; 15],
        submap_residue: [0; 15],
    };
    if f.get_bits(1) != 0 {
        m.submaps = f.get_bits(4) as u8 + 1;
    } else {
        m.submaps = 1;
    }
    if f.get_bits(1) != 0 {
        m.coupling_steps = f.get_bits(8) as u16 + 1;
        if usize::from(m.coupling_steps) > channels {
            return Err(VorbisError::InvalidSetup);
        }
        for k in 0..usize::from(m.coupling_steps) {
            m.chan[k].magnitude = f.get_bits(ilog(channels as i32 - 1)) as u8;
            m.chan[k].angle = f.get_bits(ilog(channels as i32 - 1)) as u8;
            if usize::from(m.chan[k].magnitude) >= channels
                || usize::from(m.chan[k].angle) >= channels
                || m.chan[k].magnitude == m.chan[k].angle
            {
                return Err(VorbisError::InvalidSetup);
            }
        }
    } else {
        m.coupling_steps = 0;
    }

    // reserved field
    if f.get_bits(2) != 0 {
        return Err(VorbisError::InvalidSetup);
    }
    if m.submaps > 1 {
        for chan in m.chan.iter_mut().take(channels) {
            chan.mux = f.get_bits(4) as u8;
            if chan.mux >= m.submaps {
                return Err(VorbisError::InvalidSetup);
            }
        }
    } else {
        // @SPECIFICATION: this case is missing from the spec
        for chan in m.chan.iter_mut().take(channels) {
            chan.mux = 0;
        }
    }
    for j in 0..usize::from(m.submaps) {
        f.get_bits(8); // discard
        m.submap_floor[j] = f.get_bits(8) as u8;
        m.submap_residue[j] = f.get_bits(8) as u8;
        if usize::from(m.submap_floor[j]) >= floor_count
            || usize::from(m.submap_residue[j]) >= residue_count
        {
            return Err(VorbisError::InvalidSetup);
        }
    }
    Ok(m)
}

/// Parses the 30-byte Vorbis identification header body from `f`.
fn parse_ident_fields(f: &mut Io) -> Result<IdentHeader, VorbisError> {
    if i32::from(f.get8()) != VORBIS_PACKET_ID {
        return Err(VorbisError::InvalidFirstPage);
    }
    let mut header = [0u8; 6];
    if !f.getn(&mut header) {
        return Err(VorbisError::UnexpectedEof);
    }
    if !vorbis_validate(&header) {
        return Err(VorbisError::InvalidFirstPage);
    }
    // vorbis_version
    if f.get32() != 0 {
        return Err(VorbisError::InvalidFirstPage);
    }
    let channels = usize::from(f.get8());
    if channels == 0 {
        return Err(VorbisError::InvalidFirstPage);
    }
    if channels > crate::MAX_CHANNELS {
        return Err(VorbisError::TooManyChannels);
    }
    let sample_rate = f.get32();
    if sample_rate == 0 {
        return Err(VorbisError::InvalidFirstPage);
    }
    f.get32(); // bitrate_maximum
    f.get32(); // bitrate_nominal
    f.get32(); // bitrate_minimum
    let x = f.get8();
    let (log0, log1) = (x & 15, x >> 4);
    let blocksize = [1usize << log0, 1usize << log1];
    if !(6..=13).contains(&log0) || !(6..=13).contains(&log1) || log0 > log1 {
        return Err(VorbisError::InvalidSetup);
    }

    // framing_flag
    let x = f.get8();
    if x & 1 == 0 {
        return Err(VorbisError::InvalidFirstPage);
    }

    Ok(IdentHeader {
        sample_rate,
        channels,
        blocksize,
    })
}

/// Parses the Vorbis comment header packet from `f`.
fn parse_comment_packet(
    f: &mut Io,
    budget: &mut SetupBudget,
) -> Result<(Vec<u8>, Vec<Vec<u8>>), VorbisError> {
    if f.get8_packet() != VORBIS_PACKET_COMMENT {
        return Err(VorbisError::InvalidSetup);
    }
    let mut header = [0u8; 6];
    for slot in &mut header {
        *slot = f.get8_packet() as u8;
    }
    if !vorbis_validate(&header) {
        return Err(VorbisError::InvalidSetup);
    }
    // file vendor
    let vendor = read_comment(f, budget)?;
    // user comments
    let comment_list_length = f.get32_packet();
    if comment_list_length >= 1 << 28 {
        return Err(VorbisError::OutOfMemory);
    }
    let mut comments = Vec::new();
    for idx in 0..comment_list_length.max(0) as usize {
        if idx.trailing_zeros() >= 10 {
            let chunk = ((comment_list_length as usize) - idx).min(1024);
            budget.charge(chunk * std::mem::size_of::<Vec<u8>>())?;
            comments
                .try_reserve(chunk)
                .map_err(|_| VorbisError::OutOfMemory)?;
        }
        comments.push(read_comment(f, budget)?);
    }

    // framing_flag
    let x = f.get8_packet();
    if x & 1 == 0 {
        return Err(VorbisError::InvalidSetup);
    }
    Ok((vendor, comments))
}

/// Parses the Vorbis setup header packet from `f` and builds [`Setup`].
fn parse_setup_packet(
    f: &mut Io,
    ident: IdentHeader,
    vendor: Vec<u8>,
    comments: Vec<Vec<u8>>,
    pi: Pi,
    budget: &mut SetupBudget,
) -> Result<Setup, VorbisError> {
    if f.get8_packet() != VORBIS_PACKET_SETUP {
        return Err(VorbisError::InvalidSetup);
    }
    let mut header = [0u8; 6];
    for slot in &mut header {
        *slot = f.get8_packet() as u8;
    }
    if !vorbis_validate(&header) {
        return Err(VorbisError::InvalidSetup);
    }

    // codebooks
    let codebook_count = f.get_bits(8) as usize + 1;
    budget.charge(codebook_count * std::mem::size_of::<Codebook>())?;
    let mut codebooks = Vec::with_capacity(codebook_count);
    for _ in 0..codebook_count {
        codebooks.push(read_codebook(f, budget)?);
    }

    // time domain transfers (notused)
    let x = (f.get_bits(6) as u8).wrapping_add(1);
    for _ in 0..x {
        if f.get_bits(16) != 0 {
            return Err(VorbisError::InvalidSetup);
        }
    }

    // Floors
    let floor_count = f.get_bits(6) as usize + 1;
    let mut floors = Vec::with_capacity(floor_count);
    let mut longest_floorlist = 0usize;
    let mut longest_floor0_order = 0usize;
    for _ in 0..floor_count {
        let floor_type = f.get_bits(16);
        match floor_type {
            0 => {
                let floor0 = read_floor0(f, codebook_count as i32, ident.blocksize, budget)?;
                longest_floor0_order = longest_floor0_order.max(usize::from(floor0.order));
                floors.push(Floor::Floor0(floor0));
            }
            1 => {
                budget.charge(std::mem::size_of::<Floor1>())?;
                let floor1 = read_floor1(f, codebook_count as i32)?;
                longest_floorlist = longest_floorlist.max(floor1.values as usize);
                floors.push(Floor::Floor1(floor1));
            }
            _ => return Err(VorbisError::InvalidSetup),
        }
    }

    // Residue
    let residue_count = f.get_bits(6) as usize + 1;
    let mut residue_types = Vec::with_capacity(residue_count);
    let mut residues = Vec::with_capacity(residue_count);
    for _ in 0..residue_count {
        let (residue_type, residue) = read_residue(f, &codebooks, budget)?;
        residue_types.push(residue_type);
        residues.push(residue);
    }

    let mapping_count = f.get_bits(6) as usize + 1;
    let mut mappings = Vec::with_capacity(mapping_count);
    for _ in 0..mapping_count {
        mappings.push(read_mapping(f, ident.channels, floor_count, residue_count)?);
    }

    // Modes
    let mode_count = f.get_bits(6) as usize + 1;
    let mut modes = Vec::with_capacity(mode_count);
    for _ in 0..mode_count {
        let blockflag = f.get_bits(1) as u8;
        let windowtype = f.get_bits(16);
        let transformtype = f.get_bits(16);
        let mapping = f.get_bits(8) as u8;
        if windowtype != 0 || transformtype != 0 || usize::from(mapping) >= mapping_count {
            return Err(VorbisError::InvalidSetup);
        }
        modes.push(Mode { blockflag, mapping });
    }

    if f.packet_mode && f.get_bits(1) == 0 {
        return Err(VorbisError::InvalidSetup);
    }

    f.flush_packet();

    let tables = [
        BlockTables::new(ident.blocksize[0], pi),
        BlockTables::new(ident.blocksize[1], pi),
    ];

    let first_audio_page_offset = if !f.packet_mode && f.next_seg == -1 {
        f.file_offset()
    } else {
        0
    };
    f.headers_read = true;

    Ok(Setup {
        sample_rate: ident.sample_rate,
        channels: ident.channels,
        vendor,
        comments,
        blocksize: ident.blocksize,
        codebooks,
        floors,
        residue_types,
        residues,
        mappings,
        modes,
        tables,
        longest_floorlist,
        longest_floor0_order,
        first_audio_page_offset,
    })
}

/// Reads the three headers from an Ogg stream, leaving the stream at the first audio packet.
pub(crate) fn start_decoder(f: &mut Io, pi: Pi) -> Result<Setup, VorbisError> {
    start_decoder_with_budget(f, pi, DEFAULT_MAX_SETUP_BYTES)
}

pub(crate) fn start_decoder_with_budget(
    f: &mut Io,
    pi: Pi,
    max_setup_bytes: usize,
) -> Result<Setup, VorbisError> {
    let mut budget = SetupBudget::new(max_setup_bytes);
    // first page, first packet
    f.first_decode = true;

    if !f.start_page() {
        return Err(f.error.unwrap_or(VorbisError::MissingCapturePattern));
    }
    // validate page flag
    if f.page_flag & 2 == 0 || f.page_flag & 4 != 0 || f.page_flag & 1 != 0 {
        return Err(VorbisError::InvalidFirstPage);
    }
    // check for expected packet length
    if f.segment_count != 1 {
        return Err(VorbisError::InvalidFirstPage);
    }
    if f.segments[0] != 30 {
        // check for the Ogg skeleton fishead identifying header to refine our error
        let mut header = [0u8; 6];
        if f.segments[0] == 64
            && f.getn(&mut header)
            && &header == b"fishea"
            && f.get8() == b'd'
            && f.get8() == 0
        {
            return Err(VorbisError::OggSkeletonNotSupported);
        }
        return Err(VorbisError::InvalidFirstPage);
    }

    let ident = parse_ident_fields(f)?;

    // second packet!
    if !f.start_page() || !f.start_packet() || f.next_segment() == 0 {
        return Err(f.error.unwrap_or(VorbisError::UnexpectedEof));
    }

    let (vendor, comments) = parse_comment_packet(f, &mut budget)?;

    f.skip(i64::from(f.bytes_in_seg));
    f.bytes_in_seg = 0;

    loop {
        let len = f.next_segment();
        f.skip(i64::from(len));
        f.bytes_in_seg = 0;
        if len == 0 {
            break;
        }
    }

    // third packet!
    if !f.start_packet() {
        return Err(f.error.unwrap_or(VorbisError::UnexpectedEof));
    }

    if f.push_mode && !f.is_whole_packet_present(0) {
        // convert error in ogg header to write type
        if f.error == Some(VorbisError::InvalidStream) {
            f.error = Some(VorbisError::InvalidSetup);
        }
        return Err(f.error.unwrap_or(VorbisError::InvalidSetup));
    }

    parse_setup_packet(f, ident, vendor, comments, pi, &mut budget)
}

/// Parses the three raw Vorbis header packets (`ident`, `comment`, `setup`) without Ogg framing.
pub(crate) fn start_packet_decoder(
    ident_packet: &[u8],
    comment_packet: &[u8],
    setup_packet: &[u8],
    pi: Pi,
) -> Result<Setup, VorbisError> {
    if ident_packet.len() != 30 {
        return Err(VorbisError::InvalidFirstPage);
    }
    let mut budget = SetupBudget::new(DEFAULT_MAX_SETUP_BYTES);
    let mut io_state = crate::io::IoState::new_packet_mode();

    let ident = {
        let mut io = Io {
            state: &mut io_state,
            data: ident_packet,
            file: None,
        };
        parse_ident_fields(&mut io)?
    };

    io_state.reset_for_packet();
    let (vendor, comments) = {
        let mut io = Io {
            state: &mut io_state,
            data: comment_packet,
            file: None,
        };
        parse_comment_packet(&mut io, &mut budget)?
    };

    io_state.reset_for_packet();
    let mut io = Io {
        state: &mut io_state,
        data: setup_packet,
        file: None,
    };
    parse_setup_packet(&mut io, ident, vendor, comments, pi, &mut budget)
}
