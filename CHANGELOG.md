# Changelog

## 0.3.0

- **`#![no_std]` decoding.** With default features off, the crate builds for bare-metal and
  WebAssembly targets, using pure-Rust maths (under 1 ULP) in place of `std` while keeping
  `Vorbis::open`, seeking, `decode_memory`, `VorbisPush` and `VorbisPacketDecoder`. The `ogg`
  feature now works without `std` too. Added the `packet_decode` example. Output with the
  default `std` feature is unchanged. Now uses ogg_nrp 0.3.

- **`#![no_std]` targets checked in CI, and fuzzing.** CI now builds with default features
  off for `thumbv7em-none-eabihf` and `wasm32-unknown-unknown`. Added `cargo fuzz` targets
  (`fuzz/`) and a `fuzz_smoke` test, and docs.rs now builds with every feature.

- The repository moved to <https://github.com/nrp-foundry/rustb-vorbis>.

## 0.2.0

- **Container-agnostic packet decoder, `ogg_nrp` bridge and Floor 0.** Added
  `VorbisPacketDecoder` for decoding raw Vorbis identification, comment, setup and audio
  packets from external demuxers (such as `.ogv`, Matroska/WebM or game archives), optional
  `ogg` feature helpers (`VorbisHeaderUnpacker`, `decode_ogg_packet`) backed by `ogg_nrp` 0.2,
  and Vorbis I Floor Type 0 (Bark-scale LSP) decoding, plus `is_eof`, `vendor_str`,
  `comment_tags` and `Debug` implementations.

- **Hardened against hostile headers and chained/multiplexed streams.** Guarded codebook
  multiplicands, residue classifications and whole-file sample buffers with checked
  arithmetic, a setup memory budget and `try_reserve_exact`; fixed push-decoder page-scan
  overflow and 0-byte mid-page segment framing; rewound cleanly on failed
  `peek_decode_initial` seeks; and filtered EOS and foreign serial pages in
  chained/multiplexed streams.

- **Flatter allocations and stricter lints.** Flattened per-channel sample, window, floor and
  residue arrays into contiguous allocations, eliminated per-frame `Vorbis` struct moves in
  `VorbisPush`, and updated to Rust 2024 (`rust-version = "1.100"`) with `clippy::pedantic`
  enforced across all targets.

- Output on valid Vorbis streams is unchanged, matching `stb_vorbis` 1.22 to the bit.

## 0.1.2

- Added reading from a file on disk, which completes the port of stb_vorbis's API:
  `Vorbis::open_filename`, `Vorbis::open_file`, `Vorbis::open_file_section` and
  `decode_filename`. The file is read a few kilobytes at a time as it is decoded.
- Decoding is about twice as fast as in 0.1.1, and now faster than stb_vorbis itself built by
  gcc or clang (the README has the measurements). Among the changes: the inverse MDCT and
  the other per-sample loops no longer check every index, 16-bit samples are converted
  several at a time, the residue has a tight loop for its usual case, and decoding a packet
  allocates nothing.
- The output is unchanged: every sample is still the one stb_vorbis produces.
- The comparison against the C library and the tests now cover the file functions, and
  `compare/bench.c` and `examples/bench.rs` time the two decoders the same way.

## 0.1.1

- Added `VorbisPush`, the port of stb_vorbis's push API, for decoding a file that arrives in
  pieces: `VorbisPush::open`, `decode_frame`, `frame` and `flush`.
- The comparison against the C library (`compare/compare.sh`) and the tests now cover the push
  API as well.
- No changes to the output or behaviour of the existing API.

## 0.1.0

- First release: the port of stb_vorbis's pull API for a file held in memory (`Vorbis`,
  `decode_memory`), with the three builds of stb_vorbis selectable through `Pi`.
