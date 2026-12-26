# Architecture Overview — rustb-vorbis

> Keep this document concise and high-signal so any engineer or coding agent can understand the system in one read. Update it when boundaries or data flows change.

## System Summary

Pure-Rust Vorbis I decoder split into `src/setup.rs` & `src/codebook.rs` (header/Huffman setup), `src/decode.rs` & `src/mdct.rs` (Floor 0/1, residue, and inverse MDCT), `src/math.rs` (`no_std` IEEE-754 libm), and `io.rs`/`push.rs`/`packet.rs`/`seek.rs`.

## Components & Boundaries

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| _TBD_ | _TBD_ | _Populate as core modules are created._ |

## Key Invariants & Contracts

Zero mandatory dependencies, `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` parity via `src/math.rs`, identical FP association order to `stb_vorbis` v1.22, and zero panics/OOB on hostile streams.

## External Integrations & Data Stores

- _List external APIs, databases, queues, or third-party services as they are added._

## Decision History

Significant architectural choices are recorded in [`docs/decisions/`](./decisions/0000-template.md).
