# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A pure Rust H.264 video decoder library. Aims to be a standalone, portable software H.264 decoder (unlike OpenH264 which only supports baseline profile, or FFmpeg's decoder which isn't available as a separate library). Part of the broader rust_media ecosystem.

## Build Commands

This is a Rust project using Cargo:

- **Build:** `cargo build`
- **Test:** `cargo test`
- **Run single test:** `cargo test <test_name>`
- **Lint:** `cargo clippy`
- **Format:** `cargo fmt`
- **Check:** `cargo check`
- **no_std check:** `cargo test --no-default-features` (the `std` feature is on by default; without it the crate is `#![no_std]` + `alloc`)
- **Golden corpus digests:** `cargo test --release -- --ignored golden_corpus_digests` (decodes the full 720p/1080p bench corpus; ignored by default because it is slow)
- **Benchmark:** `cargo run --release --features dev-internals --example bench_decode` (decode-only timing, allocation count, and digest per bench stream; `BENCH_STREAM=<substring>` runs matching streams only, `BENCH_FILE=<path>` times any one stream; `bench_1080p_100f_deblock` is the one stream with deblocking on)
- **Compare against FFmpeg:** `python3 tools/verify_vs_ffmpeg.py testdata/*.h264` (byte-for-byte, in the stream's own chroma format and bit depth, `yuv4xxp10le` for 10-bit; every 4:2:0, 4:2:2 and monochrome test and bench stream should match, only the `unsupported_*` streams fail)
- **Conformance:** `tools/conformance/run.sh` (JVT-AVC_V1 and JVT-FR-EXT through Fluster, cloned into `target/fluster` with ~1 GB of suites downloaded on first run; extra args go to `fluster run`, e.g. `-tv CAPAMA3_Sand_F`). Every 8- and 10-bit 4:2:0, 4:2:2 and 4:0:0 vector passes (199/204, as FFmpeg); the rest (FMO, SP/SI) are listed in `tools/conformance/expected_failures.txt`, and the script fails on any other failure or on a listed vector passing
- **Profile:** `cargo run --release --features profile --example bench_decode -- <iterations>` (pprof flamegraph at `target/profile-1080p-complex.svg`, per-phase timers, top self-time functions; the `profile` feature implies `std` and `dev-internals`)

## Milestones

1. Get simple decoder test case working
2. Finish implementation of decoder
3. Compare performance of decoder against ffmpeg

## Design Decisions

- **Input format:** Both Annex B (start code delimited) and AVCC (length-prefixed, MP4/MKV) are supported via `parse_annex_b` and `parse_avcc`/`parse_avcc_config` in `src/nal.rs`. The decoder itself accepts `NalUnit` values; the choice of parser determines the input format.
- **Streaming API:** The decoder API is streaming — callers feed NAL units incrementally and receive decoded frames as they become available. No requirement to buffer an entire stream upfront.
- **Malformed input:** every value read from the bitstream is checked against its spec range (7.4) where it is parsed, and every loop over bitstream bits or bins has an upper bound. FFmpeg's `AVERROR_INVALIDDATA` checks in `libavcodec/h264_*.c` are the reference list; out-of-range values return `DecodeError::InvalidSyntax` rather than being clamped.
- **Performance:** The decoder should be fast. Prefer efficient algorithms, minimize allocations, and avoid unnecessary copies. Performance relative to ffmpeg's software decoder is a key benchmark.

## Code Structure

The decoder logic is split across several files:

| File | Content |
|------|---------|
| `src/decoder.rs` | `Decoder` (raw decode order), `OrderedDecoder` (display-order wrapper). Slice decoding is split into `prepare_slice` (header, POC, reference lists, weights, geometry; produces a `SlicePlan`) and `run_slice` (PictureState creation/continuation and the MB loop). Finalization helpers: `deblock_picture`, `apply_reference_marking`, `finish_output`. `check_supported` rejects streams other than 8- and 10-bit 4:2:0, 4:2:2 and 4:0:0. `RowSync` is the frame-threading hook in the MB loop |
| `src/decode_cabac.rs` | CABAC MB decode: skip detection, mb_type dispatch, residual decode |
| `src/decode_cavlc.rs` | CAVLC MB decode: P/B inter, intra, residual decode |
| `src/chroma.rs` | Chroma MB decoding shared by CAVLC and CABAC: `predict_chroma_part` (inter prediction of one partition, both planes, weights), `decode_chroma_residual_cavlc`/`_cabac`, `add_chroma_residual` (DC transform, dequant, IDCT onto the prediction in the frame); 4:2:0 and 4:2:2 |
| `src/slice_context.rs` | `SliceContext`/`SliceParams` structs + shared methods (skip, direct, reconstruct, `finalize_mb_info_range`) |
| `src/mv_pred.rs` | MV prediction, spatial/temporal direct mode derivation |
| `src/neighbor.rs` | CABAC neighbor context helpers, nC computation, dequant helpers |
| `src/dpb.rs` | DPB, reference list construction and modification, reference marking, POC. `DecodedPicture` keeps its planes and motion data private: `luma()`/`chroma()` return published rows, `wait_luma`/`wait_chroma`/`motion()` block until data is final (instant for complete pictures) |
| `src/threading.rs` | `ThreadedDecoder`: frame threading with row-level reference sync. Coordinator plans slices (`prepare_slice`) in coded order and inserts each picture into the DPB as an in-progress `DecodedPicture`; workers run `run_slice` with a `RowSync` hook that deblocks (one unit behind decoding, since intra prediction needs unfiltered samples) and publishes final MB rows; output is committed in coded order; reorder buffer mirrors `OrderedDecoder` |
| `src/pixel.rs` | `Pixel` sample-type trait: `u8` (8-bit) and `u16` (10-bit). Planes stay `Vec<u8>` (10-bit samples 2 bytes LE); everything that touches samples (`SliceContext<P>`, chroma, intra cores via `i32`, residual add, deblocking, weighted prediction) is generic and compiled per type, `run_slice` and `filter_frame_inner` dispatch on bit depth. The `u8` methods forward to the SIMD kernels, `u16` to generic scalar code (`inter_pred::*_px`, `simd::scalar` deblock kernels), so the 8-bit path is unchanged. Thresholds and QP ranges use `P::QP_BD_OFFSET`/`P::BIT_DEPTH` |
| `src/picture_sync.rs` | `SharedPlane` (single-writer plane, readers see only the published prefix; the only unsafe code for threading) and `RowProgress` (published MB-row count with blocking waits) |
| `src/simd/` | Motion-compensation and deblocking kernel backends: `scalar.rs` (reference), `neon.rs` (aarch64 default; also the 16-line luma/chroma deblocking filters and the vertical-edge transposes), `x86.rs` (x86_64 default, SSE2 + runtime SSSE3/AVX2/AVX-512 for MC; scalar deblocking), `portable.rs` (`core::simd`, nightly `portable-simd` feature). These kernels are 8-bit (`u8`); 10-bit uses the generic scalar code via `Pixel`. `mod.rs` selects one at compile time; all must be bit-exact with scalar (`kernels_match_scalar` checks them on random input) |

`SliceContext` bundles ~25 mutable per-MB arrays; `SliceParams` bundles read-only slice-level parameters. The `make_ctx!()` macro in `decoder.rs` constructs a `SliceContext` from local variables at each call site for zero-cost method dispatch.

## Public API

The crate exposes a minimal surface area:

- `decoder::Decoder` — low-level streaming decoder; `decode_nal` returns one frame at a time in **decode order**.
- `decoder::OrderedDecoder` — wraps `Decoder` with a built-in reorder buffer; `decode_nal` returns 0+ frames in **display order** (sorted by `(gop_id, pic_order_cnt)`). Recommended for most users — handles GOP tracking and the IDR-count timing pitfall internally. It is generic as `OrderedDecoder<M = ()>`; `decode_nal_with_meta`/`flush_with_meta` return `(Frame, M)` pairs so callers can carry per-picture metadata such as PTS timestamps through B-frame reordering; `OrderedDecoder<()>` has plain `decode_nal`/`flush`.
- `threading::ThreadedDecoder` (`std` feature) — same `decode_nal`/`flush` surface as `OrderedDecoder<()>`, decodes pictures on worker threads, output byte-identical to `OrderedDecoder`. Generic as `ThreadedDecoder<M = ()>` with `decode_nal_with_meta`/`flush_with_meta` returning the same `(Frame, M)` pairs as `OrderedDecoder<M>`; the metadata stays with the picture on the coordinator (a held first field keeps its own, and a field pair takes the first field's) and never reaches a worker, so `M` needs no `Send`. Reference reads wait per row: luma/chroma MC (`luma_mc_stride`, `chroma_mc` taking a `ChromaRef`) wait for the rows they read, direct mode waits for the whole co-located picture via `DecodedPicture::motion()`. New reference-plane reads must go through these accessors (`luma()`, `chroma()` return only published rows).
- `decoder::Frame` — decoded YUV frame with `y`/`u`/`v` planes, `width`, `height`, `pic_order_cnt`, `chroma_format` (`ChromaFormat::Yuv420` or `Yuv422`; `chroma_width()`/`chroma_height()` give the U/V plane size), `bit_depth` (8 or 10; at 10 bits the planes hold 2 bytes per sample, little-endian; `bytes_per_sample()`/`sample()` read either).
- `nal::parse_annex_b` — parser for start-code delimited bitstreams.
- `nal::parse_avcc` + `nal::parse_avcc_config` + `nal::AvccConfig` — parser for length-prefixed bitstreams from MP4/MKV containers.
- `nal::NalUnit`, `nal::NalUnitType` — parsed NAL unit types.
- `nal::parse_sps_info` + `nal::SpsInfo` — stream metadata (dimensions, profile, chroma format, bit depth, colour description, reorder depth) without decoding; works for unsupported formats too.
- `error::DecodeError` — `UnexpectedEof`, `InvalidSyntax(&'static str)`, `Unsupported(&'static str)`.

Everything else is `pub(crate)` or behind the `dev-internals` feature flag.

`Decoder::decode_nal` has a one-picture pipeline delay: a slice that starts a
new picture finalizes and returns the previous picture. The metadata API on
`OrderedDecoder` stores metadata for the picture currently being built and moves
it to the delayed frame when finalization occurs. Metadata passed for non-slice
NALs (SPS/PPS/SEI/etc.) is ignored, and continuation slices keep the metadata
attached by the first slice of that picture.

## Status

Baseline, Main, High, High 10 and High 4:2:2 profile 8- and 10-bit 4:2:0, 4:2:2 and 4:0:0 decoding is complete: I/P/B slices with CAVLC and CABAC, 4x4 and 8x8 transforms with scaling matrices, all partition types, spatial and temporal direct mode, multiple and long-term references with list modification and MMCO, explicit and implicit weighted prediction, multi-slice pictures with per-slice deblocking, and interlaced content (MBAFF and field pictures). Output is byte-identical to FFmpeg on every 4:2:0 test and bench stream (check with `tools/verify_vs_ffmpeg.py`); unit tests pin this with SHA-256 or YUV comparisons against FFmpeg output. Monochrome (4:0:0) streams skip all chroma syntax (`SliceParams::monochrome`) and keep mid-grey chroma planes, so the 4:2:0 pipeline runs unchanged and outputs 4:2:0 like FFmpeg. 4:2:2 chroma (8x16 per MB: 2x4 DC transform at QP'c + 3, 8 AC blocks, quarter-sample vertical chroma MVs, chroma deblocking edges every 4 lines) is handled in `src/chroma.rs` (partition MC, residual parse and reconstruction shared by CAVLC and CABAC), `intra_pred::predict_chroma` and the deblocking filter. 10-bit decoding (`Frame::bit_depth` 10, samples 2 bytes little-endian like FFmpeg's yuv420p10le) runs the same code instantiated for `u16` through the `Pixel` trait (`src/pixel.rs`): QP ranges and chroma QP with QpBdOffset, CABAC mb_qp_delta up to ±32, deblocking alpha/beta/tC0 and weighted offsets scaled by `1 << (BitDepth - 8)`, I_PCM at BitDepth bits; 10-bit MC and deblocking are scalar. Every 8- and 10-bit 4:2:0, 4:2:2 and 4:0:0 vector of the JVT conformance suites decodes to the reference output (`tools/conformance/run.sh`). Other formats are rejected with `DecodeError::Unsupported`. Motion compensation has NEON and x86 SIMD backends, and `ThreadedDecoder` adds frame threading with row-level reference sync. Current performance numbers live in BENCHMARK.md.

### Completed

**Slice Header Parsing** (`src/slice.rs`)
- Full slice header parsing: slice_type, frame_num, pic_order_cnt, slice_qp_delta
- Decoded reference picture marking for IDR and non-IDR slices
- Deblocking filter parameter parsing
- P-slice fields: num_ref_idx_l0_active, ref_pic_list_modification, dec_ref_pic_marking
- B-slice fields: num_ref_idx_l1_active, direct_spatial_mv_pred_flag, L1 ref_pic_list_modification, pred_weight_table (consumed)

**Intra Macroblock Decoding** (`src/decode_cabac.rs`, `src/decode_cavlc.rs`)
- I4x4 macroblocks with all 9 prediction modes
- I16x16 macroblocks with all 4 prediction modes (vertical, horizontal, DC, plane)
- I_PCM macroblocks (raw pixel data, both CAVLC and CABAC with engine reinit)
- Coded Block Pattern (CBP) handling for luma and chroma
- Per-macroblock QP delta
- Intra MBs within P-slices

**Inter Macroblock Decoding** (`src/decode_cabac.rs`, `src/decode_cavlc.rs`)
- P_Skip macroblocks (MV = median predictor, no residual)
- P_L0_16x16 (single 16x16 partition with ref_idx, MVD, residual)
- P_L0_L0_16x8 and P_L0_L0_8x16 (two-partition modes)
- MV prediction with median and directional (match_count) logic
- Inter CBP table, inter scaling lists (indices 3-5)
- P_8x8 with all sub-partition types (8x8, 8x4, 4x8, 4x4) and P_8x8ref0
- B_Skip (spatial/temporal direct mode, per-4x4-block MV derivation, no residual)
- B_Direct_16x16 (spatial/temporal direct mode, per-4x4-block MV derivation + residual)
- B_L0_16x16, B_L1_16x16 (uni-directional), B_Bi_16x16 (bi-directional)
- Dual MV/ref_idx storage (L0 + L1) for B-slice support
- Spatial direct mode: min-positive ref_idx from neighbors, median MV prediction,
  per-4x4-block co-located zero-MV refinement with L0→L1 fallback per spec 8.4.1.2.2
- Temporal direct mode: per-4x4-block co-located MV scaling by POC distance (dist_scale_factor),
  `direct_8x8_inference_flag` support (one MV per 8x8 group from co-located picture)
- Bi-prediction averaging for luma and chroma

**Motion Compensation** (`src/inter_pred.rs`)
- Luma: 6-tap FIR filter for half-pel, bilinear averaging for quarter-pel (all 16 positions per spec Table 8-12)
- Chroma: bilinear interpolation at eighth-pel precision
- Bi-prediction: `bi_pred_avg` pixel averaging of L0 and L1 predictions
- Weighted prediction: `weighted_uni` (explicit P/B), `weighted_bi` (explicit B),
  `weighted_bi_implicit` (implicit B with POC-distance weights)
- Boundary clipping per spec 8.4.2.2.1

**Decoded Picture Buffer** (`src/dpb.rs`)
- Reference picture storage with `Arc<DecodedPicture>` sharing (pictures may still be decoding when inserted by `ThreadedDecoder`)
- Sliding window marking (spec 8.2.5.3)
- POC computation for types 0, 1, 2
- P-slice L0: short-term refs sorted by descending FrameNumWrap (decoding order, not POC; spec 8.2.4.2.1)
- B-slice L0: refs sorted by POC (before current descending, after ascending)
- B-slice L1: refs sorted by POC (after current ascending, before descending)
- `ref_pic_list_modification` (spec 8.2.4.3) with shift+insert+dedup algorithm,
  including idc=2 for long-term reference reordering; the named picture is looked up
  among all short-term references, not just the list being modified
- Long-term reference support: MMCO ops 1-6 (mark ST/LT unused, assign ST→LT,
  set max LT index, clear all, assign current as LT), IDR `long_term_reference_flag`;
  MMCO PicNums from before a frame_num wrap map back to frame_num modulo MaxFrameNum
- Long-term refs appended to reference lists after short-term refs (spec 8.2.4.2)
- Co-located picture MV/ref storage (L0 + L1) for spatial and temporal direct mode

**CAVLC Entropy Decoding** (`src/cavlc.rs`)
- Complete coeff_token VLC tables (nC 0-2, 2-4, 4-8, 8+, chroma DC)
- Trailing ones and level parsing with suffix length adaptation
- Total zeros and run-before VLC tables
- O(1) VLC decode via flat peek-indexed lookup tables (built once via `OnceLock`)

**CABAC Entropy Decoding** (`src/cabac.rs`, `src/cabac_tables.rs`)
- Binary arithmetic decoder: `get_cabac`, `get_cabac_bypass`, `get_cabac_terminate`
- Context state initialization from QP with 1024 contexts (I-slice + 3 P/B variants)
- Syntax element decoders: mb_type, skip, CBP, pred modes, ref_idx, MVD, sub_mb_type, QP delta
- Residual coefficient decoder: significance map + coefficient levels with 8-node state machine
- Per-MB neighbor tracking: CBF (luma LEFT[16]/TOP[16] + chroma), CBP (u16 with DC coded flags),
  chroma pred mode, I16x16 flag — all with proper unavailable-intra defaults (0x7CF)
- P-slice CABAC: P_Skip, P_L0_16x16/16x8/8x16, P_8x8 (all sub-partition types), intra-in-P
- B-slice CABAC: B_Skip (spatial/temporal direct), B_Direct_16x16, B_L0/L1/Bi_16x16,
  B 16x8/8x16 (18 partition variants), B_8x8 (13 sub_mb_types including B_Direct_8x8),
  intra-in-B (I4x4 and I16x16)
- Dual MVD stores (L0 + L1) for B-slice CABAC amvd context
- Category 5 (8x8 luma): no coded_block_flag (CBP bit sufficient), per-position context offsets
- `transform_size_8x8_flag` context: `399 + neighbor_transform_size` with `mb_is_8x8dct` tracking

**NAL Unit Parsing** (`src/nal.rs`)
- Annex B start code detection (3-byte and 4-byte) via `parse_annex_b`
- AVCC length-prefixed parsing (1/2/4-byte length) via `parse_avcc`
- `avcC` MP4 configuration record parsing via `parse_avcc_config`
- Emulation prevention byte removal with zero-copy fast path (`Cow::Borrowed`)
- forbidden_zero_bit validation
- Shared `parse_nal_bytes()` helper used by both Annex B and AVCC paths

**Bitstream Reader** (`src/bitstream.rs`)
- MSB-first bit reading with `read_bit`, `read_bits`, `read_ue`, `read_se`, `read_te`
- Non-consuming `peek_bits(n)` and position-advancing `skip_bits(n)`
- Padded buffer for bounds-check-free `read_bit`

**Intra Prediction** (`src/intra_pred.rs`)
- I16x16: vertical, horizontal, DC, plane (4 modes)
- I4x4: all 9 modes with above-right availability checks
- I8x8: all 9 modes at 8×8 granularity with low-pass filtered reference samples
- Chroma 8x8: DC (per-4x4-quadrant), horizontal, vertical, plane (4 modes)

**Transform & Quantization** (`src/residual.rs`)
- 4x4 inverse integer DCT
- 8x8 inverse integer DCT (High profile)
- 4x4 inverse Hadamard (I16x16 luma DC)
- 2x2 inverse Hadamard (chroma DC); 4:2:0 chroma DC dequant floors with no rounding term (spec 8.5.11.2)
- Dequantization with 4x4 and 8x8 scaling list support (SPS/PPS, fallback to default matrices)

**Deblocking Filter** (`src/deblock.rs`)
- Strong filter (bS=4) and normal filter (bS=1-3) with proper luma/chroma distinction
- Chroma: strong filter modifies only p0/q0 (spec 8.7.2.4); normal filter uses tc=tc0+1 (spec 8.7.2.3)
- Full spec 8.7.2.1 per-4x4-block boundary strength derivation:
  bS=4 (intra MB edge), bS=3 (intra internal), bS=2 (non-zero coefficients),
  bS=1 (different refs or |MV_diff|>=4), bS=0 (none). B-slice dual-list
  straight+swapped comparison. Field MBs and field pictures: vertical MV limit 2
  and bS=3 for intra horizontal MB edges
- 8x8 transform: internal odd edges (positions 4 and 12 within MB) skipped
  per spec 8.7.2.1 — they fall inside 8x8 transform blocks
- MBAFF (`filter_mb_mbaff`, ported from FFmpeg's `ff_h264_filter_mb`): field MBs
  are filtered on their own field lines (`MbGeom`); a left edge to a pair coded the
  other way takes bS/QP per row from the left MB holding that row's neighbour; the
  top edge of a frame MB below a field pair is filtered twice, once per field; a
  field MB's top edge uses the same-parity lines above. Field MB refs compare as
  fields (`ref_poc` holds field POC and parity)
- Each MB uses its own slice's settings (`SliceDeblock` by slice ID), including
  disable_deblocking_filter_idc 2 (no filtering across slice edges); Cr uses
  second_chroma_qp_index_offset
- Row stride is the coded width (planes are cropped only on output)
- Single raster-order pass, so it can run on MB ranges (`filter_mb_range`) for
  incremental deblocking in `ThreadedDecoder`; applied at picture finalization

**Multi-Slice Frame Support** (`src/decoder.rs`, `src/decode_cabac.rs`, `src/decode_cavlc.rs`)
- `PictureState` accumulates decoded MBs across multiple slices of the same picture
- Frame finalization (deblocking, DPB insert) on next picture's first slice or `flush()`
- `mb_slice_id` array tracks which slice each MB belongs to
- All CABAC neighbor context functions check slice boundaries (skip, mb_type, CBP,
  chroma pred, 8x8dct, ref_idx, MVD, coded_block_flag)
- Intra prediction sample availability gated on same-slice membership (spec 6.4.1):
  cross-slice neighbors treated as unavailable for I4x4, I8x8, I16x16 luma and chroma
  prediction in all code paths (CABAC I-slice, CABAC intra-in-P/B, CAVLC I-slice,
  CAVLC intra-in-P/B)
- CAVLC `compute_nc` checks slice boundaries for cross-MB nC derivation
- Slice error recovery: a slice that fails in its macroblock layer keeps the MBs decoded before the error (`run_slice` returns them in `SliceFailure`, as FFmpeg keeps them), and the picture is output; `Decoder::decode_nal` reports only errors that leave no picture; when a new picture's slice header fails after completing the previous picture, the frame is returned and the error on the next frameless call (as in `ThreadedDecoder`). MBs no slice decoded keep `mb_slice_id` `MB_NOT_DECODED`: they are unavailable as neighbours and are not deblocked, as FFmpeg filters only the MBs it decodes. A slice continuing a picture must match its `PictureLayout`, FFmpeg's checks between slices (same SPS by content, PPS transform_8x8_mode_flag, field structure, reference or not; an SPS between slices can otherwise change the MB size or sample format): `run_slice` rejects one that doesn't and `ThreadedDecoder` drops it when planning, so both keep the same slices. No per-slice copy of `PictureState`, so many-slice pictures cost no more than one slice

**MBAFF (Macroblock-Adaptive Frame-Field)** (`src/decoder.rs`, `src/mv_pred.rs`, `src/neighbor.rs`, `src/deblock.rs`, `src/inter_pred.rs`)
- Slice header: `field_pic_flag`, `bottom_field_flag`, `mbaff_frame_flag` parsing
- MB-pair addressing: `mb_idx = pair_addr * 2 + {0=top, 1=bottom}`, pair-based pixel coordinates
- `mb_field_decoding_flag`: per-pair flag decoded via CABAC (contexts 70-72) and CAVLC (1 bit),
  with correct skip/non-skip ordering for I/P/B slices
- MBAFF neighbor derivation (spec 6.4.12.2, Table 6-4): `neighbor::mbaff_neighbor_loc`
  maps a neighbouring sample location to the MB and position holding it, geometrically
  (sample row → pair line → MB of that pair). Every cross-MB lookup goes through it:
  MV prediction (`mbaff_mv_at`, MVy ×2 field→frame, /2 frame→field, ref_idx scaled),
  CABAC contexts (`cabac_amvd` with |mvd| scaling, `cabac_neighbor_ref`, coded_block_flag,
  per-8x8-row luma CBP bits in `cabac_cbp_context`), CAVLC nC, intra 4x4/8x8 mode
  prediction, intra above-left/above-right availability (`intra_corner_avail`)
- `mb_field_decoding_flag` of a pair: inferred at the top MB (left pair, else above
  pair, in the same slice, else frame); CABAC contexts 70-72 count only same-slice
  pairs; for a skipped top MB the bottom MB's skip flag (CABAC) or the flag after the
  skip run (CAVLC) is read first, so the flag decoded with the bottom MB applies to both
- Field-coded MB pair support: per-MB `ly_stride`/`ly_offset`/`lc_stride`/`lc_offset` for
  doubled-stride field pixel layout; field-aware MC via `luma_mc_stride` with `ref_y_offset`
  for top/bottom field reference access; field-aware intra prediction neighbor reads
- Field reference list: `effective_num_ref` doubles ref count for field MBs (each frame ref
  becomes same-parity + opposite-parity field entries); `frame_ref_idx` maps field ref_idx
  to frame-level reference list index (every MC path, CAVLC and CABAC, P, B and direct);
  `mc_params` determines field offset from ref_idx parity; chroma MVs of field MBs get the
  ±2 opposite-parity offset (`chroma_mv_offset`)
- Weighted prediction of field MBs (`WeightContext::mb` → `MbWeights`): explicit weights
  use `ref_idx >> 1`, implicit weights come from per-parity tables over field POCs
  (`SlicePlan::implicit_weights_field`); pictures carry `field_poc` (top/bottom POCs)
- Direct mode: the co-located MB of a pair coded the other way follows spec Table 8-6
  (`colocated_pos`; frame MB → field closer in POC, field MB → top/bottom MB by 8x8 row);
  temporal direct maps the co-located reference to fields, scales by field POCs, and
  doubles or halves the co-located vertical MV (`derive_temporal_direct_blk`)
- Field-coded CABAC contexts: significance/last coefficient flag offsets switch to field
  tables (ctxIdx 277+/338+) per spec Table 9-34, with the field column of Table 9-43 for
  8x8 significance; the field 8x8 scans (CABAC, and the CAVLC 4-way interleave) follow
  spec Table 8-13; field-coded bottom MB "above" neighbor uses same-field MB from above
  pair (not top of current pair)
- POC computation: `min(TopFieldOrderCnt, BottomFieldOrderCnt)` for types 0 and 1
- CABAC end-of-slice: `cabac_terminate` after bottom MBs only

**Error Handling** (`src/error.rs`)
- `DecodeError` enum with `UnexpectedEof`, `InvalidSyntax`, `Unsupported` variants
- Prediction functions use graceful fallback instead of panicking

**Test Coverage**
- Unit tests for each stage (bitstream, CAVLC/CABAC, transforms, intra/inter prediction,
  deblocking, DPB) plus whole-stream tests that compare decoded output against FFmpeg
  (YUV or SHA-256) for every stream in `testdata/`: synthetic CAVLC/CABAC clips, x264
  presets with and without deblocking, High profile, multi-slice, weighted prediction,
  long-term references and POC types from the JM encoder, MBAFF and field pictures
  (including `mbaff_x264_*`: x264 --interlaced streams mixing frame and field pairs),
  non-16-aligned sizes, up to 1080p, and 10-bit (`high10_*`: x264 High 10 / High 4:2:2
  CAVLC, CABAC, MBAFF, monochrome, cropped low QP; SHA-256 of FFmpeg's `yuv4xxp10le`)
- `testdata/unsupported_*.h264`: one tiny stream per rejected format
- `testdata/fuzz_regressions/`: crash inputs replayed to check they don't panic
- `fuzz/`: cargo-fuzz targets (run daily in CI with a cached corpus); `decode_slice_data` and `decode_threaded` damage only the slice NALs of 22 small test streams (`fuzz/common/slice_mutation.rs`) so the macroblock layer is reached behind valid headers
- Frame threading: every test stream decoded serially and at 1, 2 and 4 threads must match
- Ignored (slow) tests over the bench corpus: golden digests per SIMD backend, and
  threaded vs serial

### Not Yet Implemented

- Anything but 8- and 10-bit 4:2:0, 4:2:2 and 4:0:0: 4:4:4, other bit depths (9, 12+, or chroma depth different from luma), and lossless transform bypass. `check_supported` in `decoder.rs` rejects these with `DecodeError::Unsupported` when a slice activates the SPS, so they never decode into wrong pictures (`testdata/unsupported_*.h264` cover each case)
- SP/SI slice types (rejected with `Unsupported` when the slice type is read)
- Redundant pictures (`redundant_pic_cnt > 0`) are skipped, as FFmpeg does (`is_redundant_slice`)
- Slice groups / FMO (returns error)
