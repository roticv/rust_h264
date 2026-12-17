# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Per-picture metadata for `ThreadedDecoder`**: it is now
  `ThreadedDecoder<M = ()>`, and `decode_nal_with_meta`/`flush_with_meta`
  return `(Frame, M)` pairs, the same as `OrderedDecoder<M>`'s on well-formed
  streams, so PTS values or container sample indices stay with the right
  frame. `M` needs no `Send` bound, and `ThreadedDecoder<()>` keeps the plain
  `decode_nal`/`flush`.

### Fixed
- **`OrderedDecoder` keeps the metadata of a held first field**: it stored
  metadata only for the picture being built, so a first field waiting for
  its second field had none of its own. When a broken slice header then
  completed the picture after it, or the stream ended on a lone field,
  `flush` output that field without metadata and panicked (found by fuzzing
  `decode_slice_data`). It now follows `ThreadedDecoder`: a held field
  keeps its own metadata, and a field pair takes its first field's.
- **A damaged slice continuing a picture with another POC no longer makes
  `ThreadedDecoder` differ from the serial decoders**: the serial decoders
  took the frame_num and POC from the picture's last slice but kept the
  first slice's field POCs, while `ThreadedDecoder` took all of them from
  the last slice. Field macroblocks of later pictures that referenced it
  (implicit weights, temporal direct) decoded differently. All numbering
  now comes from the last slice (found by fuzzing `decode_threaded`).
- **A broken header on the slice starting a new picture no longer drops
  the previous picture**: `Decoder` and `OrderedDecoder` complete the
  previous picture before reading the new slice's header, and when that
  header failed (an unknown PPS, say) they returned the error and lost the
  frame. It is now returned, and the error reported on the next call that
  returns no frame, as `ThreadedDecoder` already did (it output the frame,
  so the decoders disagreed).
- **Slices continuing a picture are checked as FFmpeg checks them**: besides
  the picture layout, a continuation slice must use the same SPS (by
  content), the same PPS `transform_8x8_mode_flag`, and the same
  reference/non-reference status as the picture, or it is rejected. Field
  pairs for output also require the same chroma format.
- **The `decode_threaded` fuzz target compares against `OrderedDecoder`**:
  it checked only that `ThreadedDecoder` didn't panic, so output that
  differed from the serial decoder on damaged streams went unnoticed. It
  compares each frame's metadata too.
- **A slice continuing a picture under a different SPS no longer writes past
  its planes**: an SPS sent between a picture's slices could change the bit
  depth, chroma format, size or field structure while keeping the
  macroblock count, and the next slice (first_mb_in_slice > 0) was decoded
  into the picture as if nothing had changed, panicking with an
  out-of-bounds index (found by fuzzing `decode_avcc`). Such a slice is now
  rejected and the picture kept, as FFmpeg rejects it.
- **`ThreadedDecoder` ignores such a slice the same way**: its coordinator
  took the picture's frame_num, POC, nal_ref_idc, MMCO commands and
  structure from the picture's last slice, even when the worker rejected
  that slice, so on such a stream it could mark references differently from
  `OrderedDecoder` and output other pictures. It now drops the slice when
  planning it.
- **Pictures with many slices no longer copy the whole picture per slice**:
  before every slice after the first, the decoder (and each `ThreadedDecoder`
  worker) cloned the picture's state to roll back to if the slice failed. At
  1080p that made 8 slices per picture 22% slower, one slice per macroblock
  row 3.4x slower, and one slice per macroblock (x264 `--slice-max-mbs 1`)
  about 190x slower, 1.4 s per frame. The copy is gone; output of valid
  streams is unchanged.
- **A slice that fails in its macroblock layer keeps what it decoded**: the
  macroblocks before the error stay in the picture, as in FFmpeg, instead of
  the picture being rolled back to before the slice (or dropped, when it was
  the first slice). The picture is output as usual, so `Decoder::decode_nal`
  no longer reports such an error, and no longer drops the previous picture
  when a new picture's first slice fails. Header errors are still reported.
- **Macroblocks no slice decoded are no longer deblocked**: they kept the
  default macroblock data (intra, slice 0), so the filter ran at full
  strength over them; a damaged stream with a few bytes per huge picture
  took seconds to deblock empty pictures. As in FFmpeg, only decoded
  macroblocks are filtered, and undecoded ones are unavailable as neighbours.
  A picture with more than 65534 slices no longer overflows the slice
  counter.
- **Intra 4x4/8x8 mode prediction no longer builds a picture-sized table
  per macroblock**: every I4x4 and I8x8 macroblock allocated and filled one
  flag per macroblock of the picture to look up two neighbours, so an intra
  picture cost time quadratic in its size. The neighbours are now checked
  directly; output is unchanged and the bench streams allocate 2-6x less.
- **8-bit field-coded motion compensation at the picture edge no longer
  copies the whole reference field per block**: for a field macroblock or
  field picture whose block reached past the edge, the field's lines were
  copied into a new buffer on every call, which took seconds per picture at
  large sizes (found as a timeout by the `decode_avcc` fuzz target). The
  field is now read in place with its stride, as the 10-bit path already
  did; output is unchanged.
- **A damaged stream that switches SPS without an IDR no longer reads past
  a reference picture**: references kept from the old SPS stayed in the DPB,
  and two fields of different sizes were paired into a frame reference
  shorter than its stated size, which motion compensation read past (found
  by the `decode_avcc` fuzz target). Pictures of another size, bit depth or
  chroma format are now dropped from the DPB when a slice activates an SPS,
  as FFmpeg drops its references on such a change.
- **`ThreadedDecoder` conceals a failed 10-bit picture with valid samples**:
  a picture whose slices all fail is filled with mid-grey, which was the byte
  128 at every bit depth. At 10 bits that made samples of 0x8080, far above
  1023, and a later picture predicting from them overflowed in intra
  prediction (found by the `decode_threaded` fuzz target). The fill is now
  512 at 10 bits.
- **`ThreadedDecoder` no longer drops ready frames when it reports an error**:
  a worker's macroblock error from an earlier picture, or a slice header
  error on a slice that starts a new picture, discarded the frames the same
  call had gathered. They are now returned, and the error is reported on the
  next call that has no frames. `flush` still drops a pending error.
- **`ThreadedDecoder` no longer waits up to 20 ms for a result it already
  has**: with one thread this delayed every picture. The coordinator counted
  busy workers by finished threads, and a worker sends its result just before
  its thread finishes. It now counts pictures dispatched but not yet reported
  and blocks on the next result.
- **A damaged CABAC motion vector difference no longer overflows**: a long
  run of ones in the bypass bins of its Exp-Golomb prefix overflowed the
  value, a panic in builds with overflow checks. Past the bound FFmpeg uses,
  the slice now ends with `InvalidSyntax` in every build.
- **Damaged macroblock syntax is rejected instead of decoded into a wrong
  picture** (a review against FFmpeg's macroblock-layer checks). Each of these
  now ends the slice with `InvalidSyntax`:
  - a `ref_idx` past the end of its reference list (CAVLC and CABAC); it was
    clamped to the last reference;
  - a CAVLC `mb_skip_run` longer than the picture;
  - a CABAC `mb_qp_delta` past FFmpeg's bound; it was capped and decoding
    went on out of step with the bitstream;
  - a CAVLC `intra_chroma_pred_mode` above 3; it fell back to DC prediction;
  - an I16x16 macroblock with chroma coefficients in a monochrome stream;
  - a `run_before` larger than the zeros left (rejected before too, but only
    once the coefficient position ran out).

### Changed
- **Fuzzing reaches the macroblock layer**: two new targets,
  `decode_slice_data` and `decode_threaded`, damage only the slice data of
  real test streams (22 of them, CAVLC to 4:2:2 and 10-bit), so the
  parameter sets and headers stay valid; `decode_threaded` decodes with
  `ThreadedDecoder`. The fuzz workflow now runs daily, gives the decode
  targets 10 to 15 minutes, and keeps each target's corpus between runs.

## [0.6.1] - 2026-11-02

### Fixed
- **Malformed streams no longer panic or stall the decoder** (found by
  fuzzing and a review against spec section 7.4):
  - SPS, PPS and slice header fields are now checked against their spec
    ranges when parsed, as FFmpeg does. Out-of-range values return
    `InvalidSyntax` instead of overflowing later: `log2_max_frame_num` and
    `log2_max_pic_order_cnt_lsb`, the slice QP, the CAVLC `mb_qp_delta`,
    chroma QP offsets and deblocking offsets. A huge `num_ref_idx_active`
    no longer pads the reference lists to billions of entries.
  - Prediction weights and offsets outside -128..127 are rejected; they
    overflowed the weighted prediction.
  - A frame_num gap after an SPS change without an IDR no longer underflows
    (#3).
  - A CABAC slice that reads more than 2 bytes past its data now stops with
    an error, as in FFmpeg, instead of decoding zeros to the end of the
    picture.
- **Redundant pictures**: `redundant_pic_cnt` was not parsed, so every
  slice header field after it was misread in streams whose PPS sets
  `redundant_pic_cnt_present_flag`. It is now parsed, and slices of
  redundant pictures are skipped, as FFmpeg does, instead of ending the
  primary picture and decoding as an extra one.
- **SP/SI slices** are rejected as `Unsupported` as soon as their slice type
  is read, instead of failing on the header fields only they carry.
- **MMCO 1 and 3 on field pictures** kept only 16 bits of
  `difference_of_pic_nums_minus1`, which may need 17 when MaxFrameNum is
  2^16, so they could unmark or mark the wrong picture.

## [0.6.0] - 2026-10-30

### Added
- **10-bit streams** (High 10 and High 4:2:2 profiles, 4:2:0, 4:2:2 and
  monochrome, progressive and interlaced) now decode instead of being
  rejected. `Frame` has a new `bit_depth` field (8 or 10; code that builds
  `Frame` values must set it): at 10 bits `y`/`u`/`v` hold 2 bytes per
  sample, little-endian, the layout of FFmpeg's `yuv420p10le` /
  `yuv422p10le`; `bytes_per_sample()` and `sample()` read either. The decoder
  is generic over the sample type and compiled once per depth, so 8-bit
  decoding runs the same code and SIMD kernels as before. All 13 10-bit JVT
  conformance vectors pass, for 199 of 204 in all, the same as FFmpeg; the
  other 5 use slice groups (FMO) or SP/SI slices.
- **4:2:2 streams** (High 4:2:2 profile, 8-bit) now decode instead of being
  rejected, progressive and interlaced (MBAFF and field pictures).
  `Frame` has a new `chroma_format` field (`ChromaFormat::Yuv420` or
  `Yuv422`; code that builds `Frame` values must set it) and
  `chroma_width()`/`chroma_height()`; 4:2:2 frames have full-height U and V
  planes. Output matches FFmpeg's yuv422p on every 8-bit 4:2:2 JVT
  conformance vector (the other 4:2:2 vectors are 10-bit) and on x264 test
  streams.
- **Monochrome (4:0:0) streams** now decode instead of being rejected. Frames
  keep the 4:2:0 layout with U and V filled with 128, matching FFmpeg's
  output. Both JVT monochrome conformance vectors pass.
- `tools/conformance/run.sh` runs the JVT conformance suites (JVT-AVC_V1,
  JVT-FR-EXT) through Fluster with a new `conformance_decode` example, and
  fails on any result other than the expected unsupported-format vectors.
  Every 8- and 10-bit 4:2:0, 4:2:2 and monochrome vector passes: 199 of
  204 (up from 81 before this release's conformance fixes). The other 5 use
  slice groups (FMO) or SP/SI slices.

### Fixed
- **MBAFF streams from x264 (`--interlaced`)**, which failed with "invalid
  coded_block_pattern" or decoded with corrupted macroblocks, now decode
  byte-identical to FFmpeg. Pairs mixing frame and field coding were handled
  with simplified neighbour rules; they now follow spec Table 6-4 everywhere
  (motion vector prediction, CABAC and CAVLC contexts, intra prediction modes
  and availability). Also fixed for MBAFF:
  - the field flag of skipped macroblocks, and of a skipped top macroblock above
    a coded bottom one;
  - reference fields, explicit and implicit weights, and chroma offsets of field
    macroblocks in every inter path, including CAVLC B slices and direct mode;
  - direct mode with a co-located pair coded the other way, and temporal
    direct for field macroblocks;
  - CABAC 8x8 significance contexts and the CAVLC 8x8 coefficient order in
    field macroblocks;
  - deblocking of field macroblocks and of edges between frame and field
    pairs.
- CAVLC macroblocks with the 8x8 transform deblocked the inner edges of their
  8x8 blocks.
- Fixes found with the JVT conformance suites (run through Fluster):
  - POC types 1 and 2 ignored FrameNumOffset, so POC fell back when frame_num
    wrapped; type 1 also mishandled non-reference pictures, and IDR pictures
    of types 0 and 1 took POC 0 instead of their coded values.
  - Pictures with MMCO 5 kept their POC and frame_num instead of restarting
    at 0, and did not start a new output period, so `OrderedDecoder` and
    `ThreadedDecoder` mixed their output with earlier pictures.
  - Gaps in frame_num (`gaps_in_frame_num_value_allowed_flag`) did not insert
    "non-existing" frames, leaving the wrong references in the DPB.
  - Initial reference lists were not cut to `num_ref_idx_lX_active` before
    modification, and modification of long-term references
    (`modification_of_pic_nums_idc` 2) matched the wrong picture.
  - 8x8 scaling matrices were applied in raster instead of zigzag order;
    absent lists did not follow the fall-back rules (default 8x8 lists, PPS
    lists copying the previous PPS list), and "use default" lists were not
    recognised.
  - Cr was dequantized with `chroma_qp_index_offset` instead of
    `second_chroma_qp_index_offset`.
  - After an I_PCM macroblock the next macroblock's QP was predicted from 0,
    and CABAC CBP contexts treated I_PCM as having no coded blocks.
  - Direct and skipped B macroblocks without `direct_8x8_inference_flag`
    predicted chroma with one motion vector per 8x8 block.
  - Slices always used the first PPS received instead of the one their
    header names.
  - Pictures marking references adaptively (MMCO) also ran the sliding
    window, dropping a reference too many.
  - Spatial direct mode applied the co-located zero-motion rule with a
    long-term RefPicList1[0]; temporal direct scaled motion for long-term
    references and implicit weights weighted them.
  - Field reference lists alternated parity frame by frame instead of
    taking the next field of each parity in turn (spec 8.2.4.2.5).
  - PAFF (streams mixing frame and field pictures): field pictures could
    not reference a decoded frame, nor frame pictures a field pair. The DPB
    now provides each as the other on demand, and direct mode reads the
    co-located motion across the two structures (spec Table 8-6).
  - Field pictures whose fields share a POC confused the two fields in
    temporal direct mode and in deblocking.
  - Direct mode between MBAFF frames and field pictures: an MBAFF frame
    over a field pair, and a field picture over the field macroblocks of an
    MBAFF frame, read the wrong co-located block or reference.
  - With constrained intra prediction in MBAFF frames, the left samples of
    a macroblock's upper and lower halves can come from different
    macroblocks; intra prediction now checks each half (spec 8.3.1.2,
    8.3.4).
  - MMCO commands in field pictures read PicNum and LongTermPicNum as
    frame numbers instead of naming a field; one long-term index given to
    both fields of a frame dropped the first; and commands naming a frame
    decoded as two fields changed only one of them.
  - The sliding window counted a long-term frame and a later short-term
    frame with the same frame_num (after it wrapped) as one frame.
- Temporal direct mode used no motion when the co-located block predicted from
  list 1 only, and identified the co-located references of a multi-slice
  picture through the last slice's reference list.

### Changed
- **Minimum supported Rust version is 1.89**, now declared as
  `rust-version` in Cargo.toml and tested in CI.
- **`Frame` has new public fields, `chroma_format` and `bit_depth`** (see
  4:2:2 and 10-bit above), so code that constructs `Frame` values must set
  them.
- Monochrome and 4:2:2 streams are no longer rejected with
  `DecodeError::Unsupported`, nor are 10-bit streams; 4:4:4, other bit
  depths (9, 12 and up, or chroma at a different depth from luma) and
  lossless still are.
- `bench_decode` times parsing and decoding only. It used to include
  hashing the output, about as long as decoding itself on the 1080p
  streams, so its fps figures were roughly half the decoder's.
  `BENCH_STREAM=<substring>` runs only matching streams, and a new
  `bench_1080p_100f_deblock` stream has the deblocking filter on (the
  others are encoded without it).

### Performance
Decoding is 1.5-2x faster than before this release's speed work, measured
single-threaded on Apple Silicon (decode-only fps, bench streams):

| Stream | Before | After |
|---|---|---|
| 720p P-only | 171 | 337 |
| 720p P-only complex | 355 | 556 |
| 720p B-frames | 188 | 351 |
| 720p B-frames complex | 327 | 489 |
| 1080p | 96 | 184 |
| 1080p complex | 146 | 218 |
| 1080p P-only | 163 | 258 |

The deblocked 1080p stream went from 159 to 192 fps with the deblocking
changes alone. Output is byte-identical throughout.

- NEON (aarch64) kernels for the quarter-pel and 2D half-pel luma filters,
  chroma bilinear interpolation and bi-prediction averaging, which had
  fallen back to scalar code (+36-43% on motion-heavy streams).
- NEON deblocking: each edge is filtered in one call over its 16 lines with
  per-line strength, vertical edges through 8x8 transposes. bS is worked
  out before the filter thresholds, all-zero edges are skipped, and
  internal edges of macroblocks with one motion skip the motion comparison
  (deblocking went from ~26% to ~10% of decode time).
- Predictions and residuals are written into the frame a row at a time
  instead of one bounds-checked sample at a time; P-skip and B-skip copy
  whole rows, and B-skip motion-compensates per 8x8 instead of per 4x4.
- Branch-free, vectorizable 4x4 and 8x8 dequantization.
- CABAC: no bounds checks on each decoded bin, table-driven significance
  map contexts, and residual coefficients decoded into a reused buffer
  instead of a zeroed 1 KB struct per block.
- Short motion-compensation row copies no longer call `memmove`.
- Every SIMD kernel is checked against the scalar reference on random
  input (`kernels_match_scalar`).

## [0.5.0] - 2026-10-28

Thanks to petitstrawberry, codepaws and Brandon Hoult, whose forks and pull
requests contributed several of these changes.

### Added
- **Field pictures** (`field_pic_flag = 1`, PAFF): top and bottom fields are
  decoded as separate pictures and interleaved into frames for output.
- **`threading::ThreadedDecoder`**: frame-threaded decoding with the same
  `decode_nal`/`flush` surface as `OrderedDecoder` and byte-identical output.
  Pictures wait only for the reference rows their motion vectors read, so P-only
  as well as B-frame streams scale (about 1.4-1.8x at 4 threads; see
  BENCHMARK.md). Requires the `std` feature.
- **Per-picture metadata through reordering**: `OrderedDecoder<M>` with
  `decode_nal_with_meta`/`flush_with_meta` returns `(Frame, M)` pairs, so PTS
  values stay with the right frame through B-frame reordering.
- **`nal::parse_sps_info` / `nal::SpsInfo`**: dimensions, profile, chroma format,
  bit depth, colour description and reorder depth from an SPS without decoding.
- **`no_std` + `alloc` support**: the new default `std` feature can be turned
  off.
- **x86-64 SIMD** motion compensation (SSE2, with SSSE3/AVX2/AVX-512 detected at
  runtime), next to the existing NEON backend; optional `core::simd` backend
  behind the nightly-only `portable-simd` feature.
- Cargo features `minifb` (player example), `profile` (pprof and phase timers)
  and `dev-internals` (internal modules for diagnostics; not a stable API).
- `tools/verify_vs_ffmpeg.py`: compares decoded output with FFmpeg byte for byte
  for `.h264` files or any container FFmpeg reads.
- CI for std and no_std builds, an embedded no_std target, rustfmt and clippy.

### Changed
- **Unsupported formats are rejected**: monochrome, 4:2:2, 4:4:4, bit depths
  above 8 and lossless (transform bypass) streams now fail with
  `DecodeError::Unsupported` on every slice instead of decoding into wrong
  pictures.
- `OrderedDecoder` is generic over a metadata type with default `()`; existing
  `decode_nal`/`flush` callers are unaffected.
- A new `std` feature is on by default. Builds that already disable default
  features now get the `no_std` build, without `std::error::Error` for
  `DecodeError`.
- Rust 1.79 or newer is required (inline `const` blocks, raw slice pointer
  `len`).

### Fixed
- **P-slice reference lists** were ordered by POC; they now follow FrameNumWrap
  (decoding order), which matters once B-pictures are references (x264
  B-pyramid, NVENC).
- **Reference list modification** now finds the named picture among all
  short-term references, not only the list being modified (x264 `weightp`
  duplicates references and pushes entries out).
- **MMCO operations** naming a picture from before frame_num wrapped matched
  nothing, leaving a stale reference.
- **Deblocking** used the cropped display width as the row stride, so streams
  cropped on the right were filtered in the wrong place.
- **Deblocking** now uses each slice's own settings, implements
  `disable_deblocking_filter_idc` 2, and uses `second_chroma_qp_index_offset`
  for Cr.
- **4:2:0 chroma DC dequantization** added a rounding term the spec does not
  have; at chroma QP below 6 this was off by one.
- Field-pair output with mismatched field geometry (found by fuzzing).

  Together these make every 4:2:0 test and benchmark stream byte-identical to
  FFmpeg, including x264 streams with B-pyramid, `weightp` and sliced threads
  that previously drifted.

### Performance
- B-skip and direct macroblocks with direct 8x8 inference derive their motion
  once per macroblock, with a whole-macroblock motion compensation fast path
  (+13-18% on B-frame content).
- CABAC residual decoding no longer allocates (88-97% fewer allocations).
- Fewer allocations in CAVLC partition decoding and output cropping.

## [0.4.0] - 2026-04-19

### Added
- **MBAFF (Macroblock-Adaptive Frame-Field) interlaced support** — the decoder
  now handles interlaced H.264 content encoded with `mb_adaptive_frame_field_flag`.
  Both frame-coded and field-coded MB pairs are fully supported:
  - Pair-based MB addressing with `mb_field_decoding_flag` decode (CABAC contexts
    70-72 and CAVLC 1-bit)
  - MBAFF neighbor derivation per spec Tables 6-3/6-4 with y-coordinate remapping
    for all 4 frame/field mode combinations
  - MVy scaling at cross frame/field boundaries (×2 field→frame, /2 frame→field)
  - All CABAC/CAVLC context functions updated for MBAFF pair-based addressing
  - Field-coded pixel layout with doubled stride and field-line offset
  - Field-aware motion compensation via `luma_mc_stride` with per-field reference
    buffer offset for top/bottom field access
  - Field reference lists: `num_ref_idx` doubled for field-coded MBs, `ref_idx`
    maps same-parity and opposite-parity fields
  - Field-coded CABAC significance/last coefficient contexts (ctxIdx 277+/338+
    per spec Table 9-34)
  - Field-coded CABAC neighbor addressing: bottom field MBs use same-field MB
    from above pair (not top of current pair)
  - MBAFF-aware deblocking filter with pair-based iteration and correct
    left/above neighbor addressing
  - MBAFF-aware POC computation: `min(TopFieldOrderCnt, BottomFieldOrderCnt)`
    for POC types 0 and 1
- 15 new MBAFF-specific byte-exact tests covering CAVLC/CABAC, I/P/B slices,
  frame-coded and field-coded pairs, deblocking, High profile 8x8 DCT, and
  implicit weighted bi-prediction. Total test count: 178.

### Fixed
- POC computation for `pic_order_cnt_type` 0 and 1 now correctly returns
  `min(TopFieldOrderCnt, BottomFieldOrderCnt)` instead of just
  `TopFieldOrderCnt`. Fixes implicit weighted bi-prediction for MBAFF
  B-frames with non-zero `delta_pic_order_cnt_bottom`.
- Above-right MV neighbor for MBAFF bottom MBs no longer reads from
  undecoded pairs due to `mb_slice_id` initialization matching
  `this_slice_id=0`. Falls back to above-left correctly.
- **Fuzzing robustness**: fixed multiple integer overflow panics found by
  fuzzing on malformed bitstreams:
  - IDCT 4x4 and 8x8 add/sub overflows (use wrapping arithmetic)
  - POC type 1 multiplication overflow and MSB computation overflow
  - POC shift overflow (clamp shift amount)
  - Dequant DC multiply overflow
  - SPS scaling list delta add overflow
  - Deblocking filter multiply overflow
  - SPS width overflow
- **Bounds checking**: fixed multiple out-of-bounds panics on malformed
  bitstreams:
  - Chroma MC reference plane boundary checks
  - CABAC I_PCM frame buffer index validation
  - Bitstream reader position validation
  - Empty reference list safe indexing
  - CAVLC coefficient position underflow guard
  - Missing bounds/range validation on values from malformed bitstreams

## [0.3.0] - 2026-04-09

### Added
- `OrderedDecoder` — wraps `Decoder` with a built-in reorder buffer that
  emits frames in display order automatically. Handles IDR boundary tracking
  internally, eliminating a common pitfall where callers would tag the last
  B-frame of a GOP with the wrong GOP id and produce visible glitches at
  scene cuts. Recommended for most users.
- AVCC (length-prefixed) NAL parser for MP4/MKV containers:
  - `nal::parse_avcc(data, length_size)` — parse a length-prefixed sample
  - `nal::parse_avcc_config(avcc_box)` — parse an MP4 `avcC` configuration
    record and extract SPS/PPS NALs
  - `nal::AvccConfig` struct exposing `length_size`, `sps_nals`, `pps_nals`
- NEON SIMD acceleration on aarch64 for luma half-pel filters
  (`half_pel_h`, `half_pel_v`, quarter-pel paths) and chroma bilinear
  interpolation. Requires no opt-in — enabled automatically on aarch64.
- Comprehensive doc comments on the entire public API. Crate-level docs,
  module-level intros, and runnable examples render on docs.rs.
- Test for `OrderedDecoder` validating display-order output against the
  manual sort baseline on a real preset_medium stream.

### Changed
- **Performance**: 1080p decode improved from ~48 fps to ~67 fps (28% speedup)
  on Apple Silicon thanks to NEON luma half-pel intrinsics. 1080p @ 60 fps
  target achieved.
- **Performance**: 720p P-only improved from ~186 fps to ~278 fps;
  720p with B-frames from ~190 fps to ~299 fps.
- README.md restructured to lead with `OrderedDecoder` as the recommended
  entry point. The lower-level `Decoder` is documented as an advanced
  option for callers who need raw decode order.
- `parse_annex_b` and AVCC parsers now share a common `parse_nal_bytes`
  helper for NAL header parsing and emulation-prevention removal.

### Fixed
- Build clean on stable Rust with no clippy warnings.

## [0.2.0] - 2026-04-04

### Added
- Initial release on crates.io. Pure Rust H.264 decoder supporting Baseline,
  Main, and High profile (8-bit 4:2:0 progressive) with both CAVLC and CABAC
  entropy coding.
- Full support for I/P/B-frame decoding, multi-reference prediction with
  `ref_pic_list_modification`, multi-slice frames, weighted prediction
  (explicit and implicit), long-term references, MMCO ops 1-6, deblocking
  filter, intra prediction (I4x4/I8x8/I16x16, all 9 modes for 4x4 and 8x8),
  spatial and temporal direct mode for B-slices.
- Annex B bitstream parser (`nal::parse_annex_b`) with zero-copy emulation
  prevention removal.
- 119 unit tests, including 73 byte-exact stream tests against FFmpeg, with
  coverage up to 1080p (CABAC, CABAC+deblock, CAVLC) using SHA-256 hash
  comparison to keep test data small.
- License: dual MIT / Apache-2.0.

### Performance
- ~48 fps at 1080p (mandelbrot content, x264 `--preset medium` bframes=3 ref=2)
- ~186 fps at 720p P-only / ~190 fps at 720p with B-frames
- See `BENCHMARK.md` for detailed profile breakdown and methodology.

### Not implemented
- Interlaced coding (MBAFF, field pictures)
- High 10 / 4:2:2 / 4:4:4 profiles
- SP/SI slice types
- Slice groups / FMO
