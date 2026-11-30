//! Decoding an audio packet: the floors, the residues, channel coupling, the inverse MDCT and
//! the overlap with the frame before (`stb_vorbis`'s `vorbis_decode_packet` and what it calls).

use crate::VorbisError;
use crate::codebook::{
    Codebook, codebook_decode_deinterleave_repeat, decode, decode_raw, element, ilog,
    residue_decode,
};
use crate::io::{EOP, Io};
use crate::math;
use crate::mdct::inverse_mdct;
use crate::setup::{Floor, Floor0, Floor1, Residue, Setup};
use crate::tables::INVERSE_DB_TABLE;
use alloc::vec;
use alloc::vec::Vec;

/// Contiguous planar channel sample buffer (`channels` rows of `stride` floats).
pub(crate) struct ChannelBuffers {
    pub data: Vec<f32>,
    pub stride: usize,
    pub channels: usize,
}

impl ChannelBuffers {
    pub fn new(channels: usize, stride: usize) -> Self {
        Self {
            data: vec![0.0; channels * stride],
            stride,
            channels,
        }
    }

    #[inline(always)]
    pub fn channel(&self, channel: usize) -> Option<&[f32]> {
        if channel < self.channels {
            let start = channel * self.stride;
            Some(&self.data[start..start + self.stride])
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn channel_slice(&self, channel: usize) -> &[f32] {
        let start = channel * self.stride;
        &self.data[start..start + self.stride]
    }

    #[inline(always)]
    pub fn channel_mut(&mut self, channel: usize) -> &mut [f32] {
        let start = channel * self.stride;
        &mut self.data[start..start + self.stride]
    }

    #[inline(always)]
    pub fn two_mut(&mut self, first: usize, second: usize) -> Option<(&mut [f32], &mut [f32])> {
        if first >= self.channels || second >= self.channels || first == second {
            return None;
        }
        let stride = self.stride;
        if first < second {
            let (low, high) = self.data.split_at_mut(second * stride);
            Some((
                &mut low[first * stride..(first + 1) * stride],
                &mut high[..stride],
            ))
        } else {
            let (low, high) = self.data.split_at_mut(first * stride);
            Some((
                &mut high[..stride],
                &mut low[second * stride..(second + 1) * stride],
            ))
        }
    }

    #[inline(always)]
    pub fn iter(&self) -> core::slice::ChunksExact<'_, f32> {
        self.data.chunks_exact(self.stride)
    }

    #[inline(always)]
    pub fn iter_mut(&mut self) -> core::slice::ChunksExactMut<'_, f32> {
        self.data.chunks_exact_mut(self.stride)
    }
}

/// Per-stream synthesis buffers and position tracking shared by `Vorbis`, `VorbisPush`, and
/// `VorbisPacketDecoder`.
pub(crate) struct DecoderState {
    pub channel_buffers: ChannelBuffers,
    pub previous_window: Vec<f32>,
    pub prev_stride: usize,
    pub previous_length: i32,
    pub final_y: Vec<i16>,
    pub final_y_stride: usize,
    pub floor0_lsp: Vec<f32>,
    pub floor0_stride: usize,
    pub floor0_amp: [f32; crate::MAX_CHANNELS],
    pub mdct_scratch: Vec<f32>,
    /// The classifications of the parts of the residue being decoded, a row for each channel:
    /// kept from one packet to the next so that a packet allocates nothing.
    pub residue_scratch: Vec<usize>,

    /// sample location of next frame to decode
    pub current_loc: u32,
    pub current_loc_valid: bool,
    pub discard_samples_deferred: i32,
    pub samples_output: u32,

    /// The samples of the current frame not handed out yet: this range of each channel buffer.
    pub channel_buffer_start: i32,
    pub channel_buffer_end: i32,
}

impl DecoderState {
    pub fn new(setup: &Setup) -> Self {
        let block = setup.blocksize[1];
        let prev_stride = block / 2;
        let final_y_stride = setup.longest_floorlist.max(2);
        let floor0_stride = setup.longest_floor0_order;
        Self {
            channel_buffers: ChannelBuffers::new(setup.channels, block),
            previous_window: vec![0.0; setup.channels * prev_stride],
            prev_stride,
            previous_length: 0,
            final_y: vec![0; setup.channels * final_y_stride],
            final_y_stride,
            floor0_lsp: vec![0.0; setup.channels * floor0_stride],
            floor0_stride,
            floor0_amp: [0.0; crate::MAX_CHANNELS],
            mdct_scratch: vec![0.0; prev_stride],
            residue_scratch: Vec::new(),
            current_loc: 0,
            current_loc_valid: false,
            discard_samples_deferred: 0,
            samples_output: 0,
            channel_buffer_start: 0,
            channel_buffer_end: 0,
        }
    }

    #[inline]
    pub fn frame_range(&self, max_blocksize: usize) -> (usize, usize) {
        let start = (self.channel_buffer_start.max(0) as usize).min(max_blocksize);
        let end = (self.channel_buffer_end.max(0) as usize).clamp(start, max_blocksize);
        (start, end)
    }

    #[inline]
    pub fn frame_left(&self, max_blocksize: usize) -> usize {
        let (start, end) = self.frame_range(max_blocksize);
        end - start
    }

    #[inline]
    pub fn frame_channel(&self, channel: usize, max_blocksize: usize) -> &[f32] {
        let (start, end) = self.frame_range(max_blocksize);
        self.channel_buffers
            .channel(channel)
            .map_or(&[], |buffer| &buffer[start..end])
    }

    pub fn reset_after_discontinuity(&mut self) {
        self.previous_length = 0;
        self.discard_samples_deferred = 0;
        self.current_loc_valid = false;
        self.samples_output = 0;
        self.channel_buffer_start = 0;
        self.channel_buffer_end = 0;
    }
}

fn predict_point(x: i32, x0: i32, x1: i32, y0: i32, y1: i32) -> i32 {
    let dy = y1 - y0;
    let adx = x1 - x0;
    let err = dy.abs().wrapping_mul(x - x0);
    let off = if adx != 0 { err / adx } else { 0 };
    if dy < 0 { y0 - off } else { y0 + off }
}

#[inline]
fn draw_line(output: &mut [f32], x0: i32, y0: i32, mut x1: i32, y1: i32, n: i32) {
    let dy = y1 - y0;
    let adx = x1 - x0;
    let mut ady = dy.abs();
    let x = x0;
    let mut y = y0;
    let mut err = 0;
    let base = dy / adx;
    let sy = if dy < 0 { base - 1 } else { base + 1 };
    ady -= base.abs() * adx;
    if x1 > n {
        x1 = n;
    }
    if x < x1 {
        let Some((first, rest)) = output[x as usize..x1 as usize].split_first_mut() else {
            return;
        };
        *first *= INVERSE_DB_TABLE[(y & 255) as usize];
        for value in rest {
            err += ady;
            let over = err >= adx;
            err -= if over { adx } else { 0 };
            y += if over { sy } else { base };
            *value *= INVERSE_DB_TABLE[(y & 255) as usize];
        }
    }
}

/// Floor type 1 curve of a channel, multiplied into its spectrum.
fn do_floor1(g: &Floor1, n: usize, target: &mut [f32], final_y: &[i16]) {
    let n2 = (n >> 1) as i32;
    let multiplier = i32::from(g.multiplier);
    let mut lx = 0i32;
    let mut ly = i32::from(final_y[0]) * multiplier;
    for q in 1..g.values as usize {
        let j = usize::from(g.sorted_order[q]);
        if final_y[j] >= 0 {
            let hy = i32::from(final_y[j]) * multiplier;
            let hx = i32::from(g.xlist[j]);
            if lx != hx {
                draw_line(target, lx, ly, hx, hy, n2);
            }
            lx = hx;
            ly = hy;
        }
    }
    if lx < n2 {
        let level = INVERSE_DB_TABLE[(ly & 255) as usize];
        for value in &mut target[lx as usize..n2 as usize] {
            *value *= level;
        }
    }
}

/// Floor type 0 Bark-scale LSP curve synthesis (Vorbis I spec section 6.2.3), multiplied into
/// the channel's residue spectrum.
fn do_floor0(g: &Floor0, blockflag: usize, n2: usize, target: &mut [f32], lsp: &[f32], amp: f32) {
    let m = usize::from(g.order);
    let mut cos_lsp = [0.0f32; 256];
    for (dst, &angle) in cos_lsp[..m].iter_mut().zip(lsp) {
        *dst = 2.0 * math::cos_f32(angle);
    }
    let map = &g.bark_maps[blockflag];
    let ln = f32::from(g.bark_map_size);
    let ampd_b = f32::from(g.amplitude_offset);
    let pi_over_ln = core::f32::consts::PI / ln;
    let even_pairs = m & !1;
    let is_odd = (m & 1) != 0;

    let mut i = 0usize;
    while i < n2 {
        let k = map[i];
        let w = math::cos_f32(pi_over_ln * k as f32).clamp(-1.0, 1.0);
        let twow = 2.0 * w;
        let mut p = 0.5f32;
        let mut q = 0.5f32;
        let mut j = 0usize;
        while j < even_pairs {
            q *= cos_lsp[j] - twow;
            p *= cos_lsp[j + 1] - twow;
            j += 2;
        }
        if is_odd {
            q *= cos_lsp[m - 1] - twow;
            q *= q;
            p = p * p * (4.0 - twow * twow).max(0.0);
        } else {
            q = q * q * (2.0 + twow).max(0.0);
            p = p * p * (2.0 - twow).max(0.0);
        }
        let denom = math::sqrt_f32(p + q);
        let linear_floor_value = if denom > 0.0 {
            math::exp_f32((amp / denom - ampd_b) * 0.115_129_25_f32)
        } else {
            0.0
        };
        while i < n2 && map[i] == k {
            target[i] *= linear_floor_value;
            i += 1;
        }
    }
}

/// `n` is 1/2 of the blocksize -- specification: "Correct per-vector decode length is [n]/2".
#[allow(clippy::too_many_arguments)]
fn decode_residue(
    f: &mut Io,
    codebooks: &[Codebook],
    r: &Residue,
    rtype: u16,
    buffers: &mut ChannelBuffers,
    residue_buffers: &[Option<usize>],
    n: usize,
    do_not_decode: &[bool],
    channels: usize,
    part_classdata: &mut Vec<usize>,
) {
    let ch = residue_buffers.len() as i32;
    let classbook = &codebooks[usize::from(r.classbook)];
    let classwords = classbook.dimensions;
    let actual_size = if rtype == 2 { n as u32 * 2 } else { n as u32 };
    let limit_r_begin = r.begin.min(actual_size);
    let limit_r_end = r.end.min(actual_size);
    let n_read = (limit_r_end - limit_r_begin) as i32;
    let part_read = n_read / r.part_size as i32;
    let part_size = r.part_size as i32;
    let row_length = part_read.max(0) as usize;
    part_classdata.clear();
    part_classdata.resize(row_length * channels.max(1), 0);

    for i in 0..ch as usize {
        if !do_not_decode[i]
            && let Some(channel) = residue_buffers[i]
        {
            buffers.channel_mut(channel)[..n].fill(0.0);
        }
    }

    if rtype == 2 && ch != 1 {
        if do_not_decode[..ch as usize].iter().all(|&skip| skip) {
            return;
        }
        for pass in 0..r.passes {
            let mut pcount = 0i32;
            let mut class_set = 0usize;
            let split = |z: i32| {
                if ch == 2 {
                    (z & 1, z >> 1)
                } else {
                    (z % ch, z / ch)
                }
            };
            if ch >= 2 {
                while pcount < part_read {
                    let z = (r.begin as i32).wrapping_add(pcount.wrapping_mul(part_size));
                    let (mut c_inter, mut p_inter) = split(z);
                    if pass == 0 {
                        let q = decode(f, classbook);
                        if q == EOP {
                            return;
                        }
                        part_classdata[class_set] = q as usize;
                    }
                    let mut i = 0;
                    while i < classwords && pcount < part_read {
                        let mut z = (r.begin as i32).wrapping_add(pcount.wrapping_mul(part_size));
                        let Some(row) = r.classdata_row(part_classdata[class_set]) else {
                            return;
                        };
                        let c = usize::from(row[i as usize]);
                        let b = r.books[c][pass];
                        if b >= 0 {
                            let book = &codebooks[b as usize];
                            if !codebook_decode_deinterleave_repeat(
                                f,
                                book,
                                buffers,
                                residue_buffers,
                                ch,
                                &mut c_inter,
                                &mut p_inter,
                                n as i32,
                                part_size,
                            ) {
                                return;
                            }
                        } else {
                            z = z.wrapping_add(part_size);
                            (c_inter, p_inter) = split(z);
                        }
                        i += 1;
                        pcount += 1;
                    }
                    class_set += 1;
                }
            }
        }
        return;
    }

    for pass in 0..r.passes {
        let mut pcount = 0i32;
        let mut class_set = 0usize;
        while pcount < part_read {
            if pass == 0 {
                for j in 0..ch as usize {
                    if !do_not_decode[j] {
                        let temp = decode(f, classbook);
                        if temp == EOP {
                            return;
                        }
                        part_classdata[j * row_length + class_set] = temp as usize;
                    }
                }
            }
            let mut i = 0;
            while i < classwords && pcount < part_read {
                for j in 0..ch as usize {
                    if !do_not_decode[j] {
                        let Some(row) = r.classdata_row(part_classdata[j * row_length + class_set])
                        else {
                            return;
                        };
                        let c = usize::from(row[i as usize]);
                        let b = r.books[c][pass];
                        if b >= 0 {
                            let Some(channel) = residue_buffers[j] else {
                                continue;
                            };
                            let offset =
                                (r.begin as i32).wrapping_add(pcount.wrapping_mul(part_size));
                            let book = &codebooks[b as usize];
                            if !residue_decode(
                                f,
                                book,
                                buffers.channel_mut(channel),
                                offset,
                                part_size,
                                rtype,
                            ) {
                                return;
                            }
                        }
                    }
                }
                i += 1;
                pcount += 1;
            }
            class_set += 1;
        }
    }
}

/// A packet's window: where the overlap with the previous frame starts and ends, and the same
/// for the next, with the packet's mode.
pub(crate) struct PacketStart {
    pub left_start: i32,
    #[allow(dead_code)]
    pub left_end: i32,
    pub right_start: i32,
    pub right_end: i32,
    pub mode: usize,
}

/// Reads the start of the next audio packet: its mode and window.
pub(crate) fn vorbis_decode_initial(
    f: &mut Io,
    setup: &Setup,
    state: &mut DecoderState,
) -> Option<PacketStart> {
    state.channel_buffer_start = 0;
    state.channel_buffer_end = 0;

    loop {
        if f.eof {
            return None;
        }
        if !f.maybe_start_packet() {
            return None;
        }
        // check packet type
        let packet_type = f.get_bits(1);
        if f.valid_bits == EOP {
            if f.packet_bytes == 0 && !f.push_mode && !f.packet_mode {
                continue;
            }
            return None;
        }
        if packet_type != 0 {
            if f.push_mode || f.packet_mode {
                f.error(VorbisError::BadPacketType);
                return None;
            }
            // (A header packet in the audio: skipped.)
            while f.get8_packet() != EOP {}
            continue;
        }
        break;
    }

    let mode_count = setup.modes.len() as i32;
    let i = f.get_bits(ilog(mode_count - 1)) as i32;
    if f.valid_bits == EOP || i >= mode_count {
        return None;
    }
    let mode = i as usize;
    let m = setup.modes[mode];
    let (blocksize_0, blocksize_1) = (setup.blocksize[0] as i32, setup.blocksize[1] as i32);
    let (n, prev, next);
    if m.blockflag != 0 {
        n = blocksize_1;
        prev = f.get_bits(1);
        next = f.get_bits(1);
        if f.valid_bits == EOP {
            return None;
        }
    } else {
        prev = 0;
        next = 0;
        n = blocksize_0;
    }

    // WINDOWING
    let window_center = n >> 1;
    let (left_start, left_end) = if m.blockflag != 0 && prev == 0 {
        ((n - blocksize_0) >> 2, (n + blocksize_0) >> 2)
    } else {
        (0, window_center)
    };
    let (right_start, right_end) = if m.blockflag != 0 && next == 0 {
        ((n * 3 - blocksize_0) >> 2, (n * 3 + blocksize_0) >> 2)
    } else {
        (window_center, n)
    };
    Some(PacketStart {
        left_start,
        left_end,
        right_start,
        right_end,
        mode,
    })
}

/// Decodes the body of an audio packet. Gives `(len, left_start)`.
pub(crate) fn vorbis_decode_packet_rest(
    f: &mut Io,
    setup: &Setup,
    state: &mut DecoderState,
    start: &PacketStart,
) -> (i32, i32) {
    let DecoderState {
        channel_buffers,
        final_y,
        final_y_stride,
        floor0_lsp,
        floor0_stride,
        floor0_amp,
        mdct_scratch,
        residue_scratch,
        ..
    } = state;
    let m = setup.modes[start.mode];
    let blockflag = usize::from(m.blockflag);
    let n = setup.blocksize[blockflag];
    let map = &setup.mappings[usize::from(m.mapping)];
    let channels = setup.channels;
    let mut left_start = start.left_start;
    let (right_start, right_end) = (start.right_start, start.right_end);

    // FLOORS
    let n2 = n >> 1;
    let mut zero_channel = [false; crate::MAX_CHANNELS];

    for (i, zero_ch) in zero_channel.iter_mut().enumerate().take(channels) {
        let s = usize::from(map.chan[i].mux);
        match &setup.floors[usize::from(map.submap_floor[s])] {
            Floor::Floor1(g) => {
                if f.get_bits(1) != 0 {
                    const RANGE_LIST: [i32; 4] = [256, 128, 86, 64];
                    let mut step2_flag = [false; 256];
                    let range = RANGE_LIST[usize::from(g.multiplier - 1)];
                    let mut offset = 2usize;
                    let chan_final_y = &mut final_y[i * *final_y_stride..(i + 1) * *final_y_stride];
                    chan_final_y[0] = f.get_bits(ilog(range) - 1) as i16;
                    chan_final_y[1] = f.get_bits(ilog(range) - 1) as i16;
                    for j in 0..usize::from(g.partitions) {
                        let pclass = usize::from(g.partition_class_list[j]);
                        let cdim = usize::from(g.class_dimensions[pclass]);
                        let cbits = i32::from(g.class_subclasses[pclass]);
                        let csub = (1 << cbits) - 1;
                        let mut cval = 0i32;
                        if cbits != 0 {
                            let c = &setup.codebooks[usize::from(g.class_masterbooks[pclass])];
                            cval = decode(f, c);
                        }
                        for _ in 0..cdim {
                            let book = g.subclass_books[pclass][(cval & csub) as usize];
                            cval >>= cbits;
                            if book >= 0 {
                                let c = &setup.codebooks[book as usize];
                                chan_final_y[offset] = decode(f, c) as i16;
                            } else {
                                chan_final_y[offset] = 0;
                            }
                            offset += 1;
                        }
                    }
                    if f.valid_bits == EOP {
                        *zero_ch = true;
                        continue;
                    }
                    step2_flag[0] = true;
                    step2_flag[1] = true;
                    for j in 2..g.values as usize {
                        let low = usize::from(g.neighbors[j][0]);
                        let high = usize::from(g.neighbors[j][1]);
                        let pred = predict_point(
                            i32::from(g.xlist[j]),
                            i32::from(g.xlist[low]),
                            i32::from(g.xlist[high]),
                            i32::from(chan_final_y[low]),
                            i32::from(chan_final_y[high]),
                        );
                        let val = i32::from(chan_final_y[j]);
                        let highroom = range - pred;
                        let lowroom = pred;
                        let room = if highroom < lowroom {
                            highroom * 2
                        } else {
                            lowroom * 2
                        };
                        if val != 0 {
                            step2_flag[low] = true;
                            step2_flag[high] = true;
                            step2_flag[j] = true;
                            let y = if val >= room {
                                if highroom > lowroom {
                                    val - lowroom + pred
                                } else {
                                    pred - val + highroom - 1
                                }
                            } else if val & 1 != 0 {
                                pred - ((val + 1) >> 1)
                            } else {
                                pred + (val >> 1)
                            };
                            chan_final_y[j] = y as i16;
                        } else {
                            step2_flag[j] = false;
                            chan_final_y[j] = pred as i16;
                        }
                    }

                    // defer final floor computation until _after_ residue
                    for j in 0..g.values as usize {
                        if !step2_flag[j] {
                            chan_final_y[j] = -1;
                        }
                    }
                } else {
                    *zero_ch = true;
                }
            }
            Floor::Floor0(g) => {
                let amp_raw = f.get_bits64(g.amplitude_bits);
                if f.valid_bits == EOP || amp_raw == 0 {
                    *zero_ch = true;
                    continue;
                }
                let maxval = (1u64 << g.amplitude_bits) - 1;
                floor0_amp[i] =
                    (amp_raw as f64 / maxval as f64 * f64::from(g.amplitude_offset)) as f32;
                let booknum = f.get_bits(ilog(g.book_list.len() as i32)) as usize;
                if f.valid_bits == EOP || booknum >= g.book_list.len() {
                    *zero_ch = true;
                    continue;
                }
                let order = usize::from(g.order);
                if order > 0 {
                    let book = &setup.codebooks[usize::from(g.book_list[booknum])];
                    if book.lookup_type == 0 || book.dimensions <= 0 {
                        *zero_ch = true;
                        continue;
                    }
                    let dim = book.dimensions as usize;
                    let chan_lsp = &mut floor0_lsp[i * *floor0_stride..i * *floor0_stride + order];
                    let mut last = 0.0f32;
                    let mut j = 0usize;
                    let mut failed = false;
                    while j < order {
                        let z = decode_raw(f, book);
                        if z < 0 {
                            failed = true;
                            break;
                        }
                        let base = z.wrapping_mul(book.dimensions);
                        let mut end_val = last;
                        for k in 0..dim {
                            let val = element(book, base.wrapping_add(k as i32)) + last;
                            if j + k < order {
                                chan_lsp[j + k] = val;
                            }
                            end_val = val;
                        }
                        last = end_val;
                        j += dim;
                    }
                    if failed || f.valid_bits == EOP {
                        *zero_ch = true;
                    }
                }
            }
        }
    }

    // re-enable coupled channels if necessary
    let really_zero_channel = zero_channel;
    for i in 0..usize::from(map.coupling_steps) {
        let (magnitude, angle) = (
            usize::from(map.chan[i].magnitude),
            usize::from(map.chan[i].angle),
        );
        if !zero_channel[magnitude] || !zero_channel[angle] {
            zero_channel[magnitude] = false;
            zero_channel[angle] = false;
        }
    }

    // RESIDUE DECODE
    for i in 0..map.submaps {
        let mut residue_buffers = [None; crate::MAX_CHANNELS];
        let mut do_not_decode = [false; crate::MAX_CHANNELS];
        let mut ch = 0usize;
        for (j, &zero_ch) in zero_channel.iter().enumerate().take(channels) {
            if map.chan[j].mux == i {
                if zero_ch {
                    do_not_decode[ch] = true;
                    residue_buffers[ch] = None;
                } else {
                    do_not_decode[ch] = false;
                    residue_buffers[ch] = Some(j);
                }
                ch += 1;
            }
        }
        let r = usize::from(map.submap_residue[usize::from(i)]);
        decode_residue(
            f,
            &setup.codebooks,
            &setup.residues[r],
            setup.residue_types[r],
            channel_buffers,
            &residue_buffers[..ch],
            n2,
            &do_not_decode,
            channels,
            residue_scratch,
        );
    }

    // INVERSE COUPLING
    for i in (0..usize::from(map.coupling_steps)).rev() {
        let Some((m, a)) = channel_buffers.two_mut(
            usize::from(map.chan[i].magnitude),
            usize::from(map.chan[i].angle),
        ) else {
            continue;
        };
        for (m, a) in m[..n2].iter_mut().zip(&mut a[..n2]) {
            let (magnitude, angle) = (*m, *a);
            let other = if (magnitude > 0.0) == (angle > 0.0) {
                magnitude - angle
            } else {
                magnitude + angle
            };
            let to_angle = angle > 0.0;
            *m = if to_angle { magnitude } else { other };
            *a = if to_angle { other } else { magnitude };
        }
    }

    // finish decoding the floors
    for (i, &really_zero) in really_zero_channel.iter().enumerate().take(channels) {
        let target = channel_buffers.channel_mut(i);
        if really_zero {
            target[..n2].fill(0.0);
        } else {
            let s = usize::from(map.chan[i].mux);
            match &setup.floors[usize::from(map.submap_floor[s])] {
                Floor::Floor1(g) => {
                    let chan_final_y = &final_y[i * *final_y_stride..(i + 1) * *final_y_stride];
                    do_floor1(g, n, target, chan_final_y);
                }
                Floor::Floor0(g) => {
                    let order = usize::from(g.order);
                    let chan_lsp = &floor0_lsp[i * *floor0_stride..i * *floor0_stride + order];
                    do_floor0(g, blockflag, n2, target, chan_lsp, floor0_amp[i]);
                }
            }
        }
    }

    // INVERSE MDCT
    for buffer in channel_buffers.iter_mut().take(channels) {
        inverse_mdct(buffer, n, &setup.tables[blockflag], mdct_scratch);
    }

    // flush any unread trailing bits in the packet
    f.flush_packet();

    let n = n as i32;
    let n2 = n2 as i32;
    if f.first_decode {
        state.current_loc = 0u32.wrapping_sub(n2 as u32);
        state.discard_samples_deferred = n - right_end;
        state.current_loc_valid = true;
        f.first_decode = false;
    } else if state.discard_samples_deferred != 0 {
        if state.discard_samples_deferred >= right_start - left_start {
            state.discard_samples_deferred -= right_start - left_start;
            left_start = right_start;
        } else {
            left_start += state.discard_samples_deferred;
            state.discard_samples_deferred = 0;
        }
    }

    // check if we have ogg information about the sample # for this packet
    if f.last_seg_which == f.end_seg_with_known_loc {
        // if we have a valid current loc, and this is final:
        if state.current_loc_valid && (f.page_flag & 4) != 0 {
            let current_end = f.known_loc_for_packet;
            // then let's infer the size of the (probably) short final frame
            if current_end
                < state
                    .current_loc
                    .wrapping_add((right_end - left_start) as u32)
            {
                let mut len = if current_end < state.current_loc {
                    0
                } else {
                    current_end.wrapping_sub(state.current_loc) as i32
                };
                len = len.wrapping_add(left_start);
                if len > right_end {
                    len = right_end;
                }
                state.current_loc = state.current_loc.wrapping_add(len as u32);
                return (len, left_start);
            }
        }
        state.current_loc = f
            .known_loc_for_packet
            .wrapping_sub((n2 - left_start) as u32);
        state.current_loc_valid = true;
    }
    if state.current_loc_valid {
        state.current_loc = state
            .current_loc
            .wrapping_add((right_start - left_start) as u32);
    }

    (right_end, left_start)
}

/// Decodes the next packet: `(len, left, right)`.
pub(crate) fn vorbis_decode_packet(
    f: &mut Io,
    setup: &Setup,
    state: &mut DecoderState,
) -> Option<(i32, i32, i32)> {
    let start = vorbis_decode_initial(f, setup, state)?;
    let (len, left) = vorbis_decode_packet_rest(f, setup, state, &start);
    Some((len, left, start.right_start))
}

/// Overlaps the frame just decoded with the one before, and keeps its right half for the
/// next. Gives the number of samples now ready, from `left` on.
pub(crate) fn vorbis_finish_frame(
    setup: &Setup,
    state: &mut DecoderState,
    len: i32,
    left: i32,
    mut right: i32,
) -> i32 {
    if state.previous_length != 0 {
        let n = state.previous_length;
        let w = if n << 1 == setup.blocksize[0] as i32 {
            &setup.tables[0].window
        } else if n << 1 == setup.blocksize[1] as i32 {
            &setup.tables[1].window
        } else {
            return 0;
        };
        let (n, left) = (n as usize, left.max(0) as usize);
        let w = &w[..n.min(w.len())];
        let prev_stride = state.prev_stride;
        for (buffer, previous) in state
            .channel_buffers
            .iter_mut()
            .zip(state.previous_window.chunks_exact(prev_stride))
        {
            let buffer = buffer.get_mut(left..).unwrap_or_default();
            for ((value, &before), (&rising, &falling)) in buffer
                .iter_mut()
                .zip(previous)
                .zip(w.iter().zip(w.iter().rev()))
            {
                let (now, earlier) = (*value * rising, before * falling);
                let sum = now + earlier;
                let earlier_is_nan = u32::from(earlier.is_nan()).wrapping_neg();
                *value = f32::from_bits(
                    (earlier.to_bits() & earlier_is_nan) | (sum.to_bits() & !earlier_is_nan),
                );
            }
        }
    }

    let prev = state.previous_length;
    state.previous_length = len - right;

    let prev_stride = state.prev_stride;
    for (previous, buffer) in state
        .previous_window
        .chunks_exact_mut(prev_stride)
        .zip(state.channel_buffers.iter())
    {
        let kept = buffer
            .get(right.max(0) as usize..len.max(0) as usize)
            .unwrap_or_default();
        let count = kept.len().min(previous.len());
        previous[..count].copy_from_slice(&kept[..count]);
    }

    if prev == 0 {
        return 0;
    }

    if len < right {
        right = len;
    }

    state.samples_output = state.samples_output.wrapping_add((right - left) as u32);

    right - left
}
