//! Frame-level multithreaded decoding with row-level reference
//! synchronization.
//!
//! The macroblock loop is inherently serial within a picture (CABAC and
//! intra/MV prediction depend on already-decoded neighbours), so parallelism
//! comes from decoding several *pictures* at once. [`ThreadedDecoder`] runs
//! all header-level work in coded order on the calling thread: parameter
//! sets, slice headers, POC and reference lists via `prepare_slice`, and
//! reference marking on a DPB of pictures that may still be decoding. Each
//! complete picture is handed to a worker thread.
//!
//! A worker deblocks and publishes its picture one macroblock row at a time
//! (see `RowSync`). Pictures that reference it wait only for the rows they
//! actually read: motion compensation waits for the reference rows its
//! interpolation filter touches, and direct-mode prediction waits for the
//! co-located picture to finish. A P-picture can therefore start while its
//! reference is still being decoded, so even a pure P chain is pipelined.
//!
//! The DPB bookkeeping is exactly the serial [`Decoder`]'s, performed in the
//! same order with the same metadata, and every sample a worker reads is
//! final when read, so the output is bit-identical to the serial decoder.
//! The reorder buffer reproduces [`OrderedDecoder`] semantics, so the
//! display-order frame sequence is the same as well; the tests decode every
//! test stream both ways and compare byte for byte.
//!
//! On streams with macroblock-level decode errors the threaded decoder
//! conceals rather than drops: as in the serial decoder, a slice that fails
//! keeps the macroblocks it decoded before the error, and a picture whose
//! worker panics becomes a mid-grey stand-in. Which errors are reported,
//! and so which frames are output, can then differ from the serial decoder.
//!
//! Field pictures and MBAFF are supported.
//!
//! [`Decoder`]: crate::decoder::Decoder
//! [`OrderedDecoder`]: crate::decoder::OrderedDecoder

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::bitstream::BitstreamReader;
use crate::decoder::{
    apply_reference_marking, decoded_numbering, finish_output, has_mmco5, is_redundant_slice,
    prepare_slice, run_slice, store_parameter_set, Frame, PictureState, RowSync, SlicePlan,
};
use crate::dpb::{DecodedPicture, Dpb, PictureMeta, PictureStructure, PictureWriter};
use crate::error::DecodeError;
use crate::nal::{NalUnit, NalUnitType};
use crate::pps::Pps;
use crate::slice::SliceType;
use crate::sps::Sps;

type WorkerResult = Result<PictureState, DecodeError>;

/// A slice the worker may read after the caller has released its NAL.
struct QueuedSlice {
    plan: SlicePlan,
    rbsp: Vec<u8>,
}

/// Picture currently accumulating slices on the coordinator.
struct OpenPicture<M> {
    seq: u64,
    slices: Vec<QueuedSlice>,
    /// Metadata of the slice that started the picture.
    meta: M,
}

/// H.264 decoder that decodes several pictures concurrently and emits
/// frames in display order: the threaded counterpart of
/// [`OrderedDecoder`](crate::decoder::OrderedDecoder), with byte-identical
/// output.
///
/// ```no_run
/// use rust_h264::threading::ThreadedDecoder;
/// use rust_h264::nal::parse_annex_b;
///
/// let h264 = std::fs::read("input.h264").unwrap();
/// let nals = parse_annex_b(&h264);
/// let mut decoder = ThreadedDecoder::new(4);
/// for nal in &nals {
///     for frame in decoder.decode_nal(nal).unwrap() {
///         println!("POC {}", frame.pic_order_cnt);
///     }
/// }
/// for frame in decoder.flush() {
///     println!("POC {}", frame.pic_order_cnt);
/// }
/// ```
///
/// It is generic as `ThreadedDecoder<M = ()>`, like
/// [`OrderedDecoder<M>`](crate::decoder::OrderedDecoder):
/// [`decode_nal_with_meta`](ThreadedDecoder::decode_nal_with_meta) and
/// [`flush_with_meta`](ThreadedDecoder::flush_with_meta) return `(Frame, M)`
/// pairs, which are the same as `OrderedDecoder`'s on well-formed streams.
/// The metadata stays on the calling thread, so `M` needs no `Send` bound.
pub struct ThreadedDecoder<M = ()> {
    threads: usize,
    sps_table: BTreeMap<u32, Arc<Sps>>,
    pps_table: BTreeMap<u32, Arc<Pps>>,
    /// DPB of pictures that may still be decoding on workers.
    dpb: Dpb,
    open: Option<OpenPicture<M>>,
    next_seq: u64,
    /// Next picture (in coded order) to hand to the output stage.
    commit_next: u64,
    /// Reorder-buffer GOP tag and metadata per dispatched picture.
    gops: HashMap<u64, (u32, M)>,
    results: BTreeMap<u64, WorkerResult>,
    done_tx: Sender<(u64, WorkerResult)>,
    done_rx: Receiver<(u64, WorkerResult)>,
    /// Worker threads not yet joined; a worker sends its result before its
    /// thread finishes, so this can hold more than `unreported` workers.
    inflight: VecDeque<JoinHandle<()>>,
    /// Pictures dispatched whose results have not been received yet.
    unreported: usize,
    /// First field of a field pair awaiting its complement (serial
    /// `Decoder::pending_field` equivalent; handled at commit time).
    pending_field: Option<Frame>,
    /// Metadata of `pending_field`, set exactly when it is: a field pair
    /// takes its first field's metadata, and a lone field keeps its own.
    pending_meta: Option<M>,
    /// Whether the most recent commit produced an output frame.
    last_commit_output: bool,
    first_error: Option<DecodeError>,
    // Display-order reorder buffer with OrderedDecoder semantics.
    buffer: Vec<(u32, Frame, M)>,
    gop_id: u32,
    max_depth: usize,
}

impl<M> ThreadedDecoder<M> {
    /// Create a decoder that keeps up to `threads` pictures decoding
    /// concurrently (clamped to at least 1), with the default reorder depth.
    pub fn new(threads: usize) -> Self {
        Self::with_max_depth(threads, 16)
    }

    /// Like [`new`](Self::new) with an explicit reorder-buffer depth
    /// (see [`OrderedDecoder::with_max_depth`](crate::decoder::OrderedDecoder::with_max_depth)).
    pub fn with_max_depth(threads: usize, max_depth: usize) -> Self {
        let (done_tx, done_rx) = channel();
        Self {
            threads: threads.max(1),
            sps_table: BTreeMap::new(),
            pps_table: BTreeMap::new(),
            dpb: Dpb::new(0),
            open: None,
            next_seq: 0,
            commit_next: 0,
            gops: HashMap::new(),
            results: BTreeMap::new(),
            done_tx,
            done_rx,
            inflight: VecDeque::new(),
            unreported: 0,
            pending_field: None,
            pending_meta: None,
            last_commit_output: false,
            first_error: None,
            buffer: Vec::new(),
            gop_id: 0,
            max_depth: max_depth.max(1),
        }
    }

    /// Number of pictures this decoder may decode concurrently.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Frame rate from the most recently parsed SPS's VUI timing info, as
    /// `(numerator, denominator)`. See [`Decoder::frame_rate`](crate::decoder::Decoder::frame_rate).
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        self.sps_table.values().find_map(|s| s.frame_rate())
    }

    /// Frame rate as a single floating-point value.
    pub fn frame_rate_f64(&self) -> Option<f64> {
        let (n, d) = self.frame_rate()?;
        Some(n as f64 / d as f64)
    }
}

impl ThreadedDecoder<()> {
    /// Feed one NAL unit and return any frames that have become ready, in
    /// display order.
    ///
    /// Errors from slice headers are reported on the call that finds them;
    /// errors from macroblock decoding on a worker are reported on a later
    /// call. An error never discards frames that are ready: when a call has
    /// frames to return it returns them, and the first error pending is
    /// reported on the next call that has none. `flush` drops a pending error.
    pub fn decode_nal(&mut self, nal: &NalUnit) -> Result<Vec<Frame>, DecodeError> {
        Ok(self
            .decode_nal_buffered(nal, ())?
            .into_iter()
            .map(|(frame, _)| frame)
            .collect())
    }

    /// Finish all in-flight pictures and return every remaining frame in
    /// display order. Call once after the last `decode_nal`.
    pub fn flush(&mut self) -> Vec<Frame> {
        self.flush_buffered()
            .into_iter()
            .map(|(frame, _)| frame)
            .collect()
    }
}

impl<M> ThreadedDecoder<M> {
    /// Feed one NAL unit with per-picture metadata and return any frames that
    /// have become ready, in display order, each with its metadata.
    ///
    /// Metadata is taken from the slice NAL that starts a picture and ignored
    /// for other NALs; continuation slices keep the metadata of the picture's
    /// first slice, and a field pair keeps the metadata of its first field. On
    /// well-formed streams the pairs are those of
    /// [`OrderedDecoder::decode_nal_with_meta`](crate::decoder::OrderedDecoder::decode_nal_with_meta).
    ///
    /// Errors from slice headers are reported on the call that finds them;
    /// errors from macroblock decoding on a worker are reported on a later
    /// call. An error never discards frames that are ready: when a call has
    /// frames to return it returns them, and the first error pending is
    /// reported on the next call that has none. `flush` drops a pending error.
    pub fn decode_nal_with_meta(
        &mut self,
        nal: &NalUnit,
        meta: M,
    ) -> Result<Vec<(Frame, M)>, DecodeError> {
        self.decode_nal_buffered(nal, meta)
    }

    /// Finish all in-flight pictures and return every remaining frame with its
    /// metadata in display order. Call once after the last
    /// `decode_nal_with_meta`.
    pub fn flush_with_meta(&mut self) -> Vec<(Frame, M)> {
        self.flush_buffered()
    }

    fn decode_nal_buffered(
        &mut self,
        nal: &NalUnit,
        meta: M,
    ) -> Result<Vec<(Frame, M)>, DecodeError> {
        let mut out = Vec::new();
        match nal.nal_unit_type {
            NalUnitType::Sps | NalUnitType::Pps => {
                store_parameter_set(&mut self.sps_table, &mut self.pps_table, &mut self.dpb, nal)?;
            }
            NalUnitType::SliceIdr | NalUnitType::Slice => {
                if is_redundant_slice(&self.sps_table, &self.pps_table, nal) {
                    return Ok(out);
                }
                let mut peek = BitstreamReader::new(&nal.rbsp);
                let first_mb = peek.read_ue().unwrap_or(0);
                let is_new_picture = first_mb == 0;

                if is_new_picture {
                    // Same point at which the serial decoder finalizes the
                    // previous picture.
                    self.close_open_picture();
                    self.pump(&mut out);
                    while self.unreported >= self.threads {
                        self.wait_one_completion();
                        self.pump(&mut out);
                    }
                }

                match prepare_slice(&self.sps_table, &self.pps_table, &mut self.dpb, nal) {
                    // A slice continuing the picture with another layout is
                    // dropped, as run_slice rejects it in the serial decoder;
                    // otherwise its numbering and structure would describe
                    // the picture in the DPB
                    Ok(plan)
                        if plan.header.first_mb_in_slice > 0
                            && self
                                .open
                                .as_ref()
                                .and_then(|open| open.slices.first())
                                .is_some_and(|first| first.plan.layout() != plan.layout()) => {}
                    Ok(plan) => {
                        if self.open.is_none() {
                            let seq = self.next_seq;
                            self.next_seq += 1;
                            self.open = Some(OpenPicture {
                                seq,
                                slices: Vec::new(),
                                meta,
                            });
                        }
                        self.open.as_mut().unwrap().slices.push(QueuedSlice {
                            plan,
                            rbsp: nal.rbsp.to_vec(),
                        });
                    }
                    // The serial decoder swallows a failed continuation slice
                    // when it already holds part of the picture.
                    Err(_) if self.open.is_some() => {}
                    // Frames that are ready are returned first, and the
                    // error is reported on a later call.
                    Err(e) if !out.is_empty() => {
                        self.first_error.get_or_insert(e);
                        return Ok(out);
                    }
                    Err(e) => return Err(e),
                }

                // OrderedDecoder bumps the GOP on every IDR NAL after pushing
                // the previous picture's frame; the open picture closed above
                // was tagged with the pre-bump value.
                if nal.nal_unit_type == NalUnitType::SliceIdr {
                    self.gop_id += 1;
                }
            }
            _ => {}
        }
        self.pump(&mut out);
        if out.is_empty() {
            if let Some(e) = self.first_error.take() {
                return Err(e);
            }
        }
        Ok(out)
    }

    fn flush_buffered(&mut self) -> Vec<(Frame, M)> {
        let closed = self.close_open_picture();
        let mut out = Vec::new();
        while let Some(handle) = self.inflight.pop_front() {
            let _ = handle.join();
            self.pump(&mut out);
        }
        self.pump(&mut out);
        self.first_error = None;
        // Serial flush: finalize the last picture; if that produced no frame,
        // output a lone pending field as a half-height frame.
        if !closed || !self.last_commit_output {
            if let (Some(field), Some(meta)) = (self.pending_field.take(), self.pending_meta.take())
            {
                self.buffer.push((self.gop_id, field, meta));
            }
        }
        self.buffer.sort_by_key(|(g, f, _)| (*g, f.pic_order_cnt));
        out.extend(self.buffer.drain(..).map(|(_, f, m)| (f, m)));
        out
    }

    /// Dispatch the open picture (if any) to a worker. Returns whether a
    /// picture was dispatched.
    fn close_open_picture(&mut self) -> bool {
        let Some(open) = self.open.take() else {
            return false;
        };
        let (Some(first), Some(last)) = (open.slices.first(), open.slices.last()) else {
            return false;
        };

        let (first, last) = (&first.plan, &last.plan);
        // The DPB picture is created now, empty, and filled by the worker.
        // Geometry comes from the slice that creates the PictureState, the
        // rest from the last slice, as in the serial decoder's finalize.
        let (frame_num, pic_order_cnt, field_poc) = decoded_numbering(
            &last.header.mmco_ops,
            last.header.frame_num,
            last.current_poc,
            last.field_poc,
        );
        let meta = PictureMeta {
            width: first.coded_width,
            height: first.coded_height,
            frame_num,
            pic_order_cnt,
            field_poc,
            mb_width: first.mb_width,
            is_intra: last.header.slice_type == SliceType::I,
            structure: if last.header.field_pic_flag {
                if last.header.bottom_field_flag {
                    PictureStructure::BottomField
                } else {
                    PictureStructure::TopField
                }
            } else {
                PictureStructure::Frame
            },
            chroma_422: first.sps.chroma_format_idc == 2,
            sample_bytes: if first.sps.bit_depth_luma_minus8 > 0 {
                2
            } else {
                1
            },
        };
        let (pic, writer) = DecodedPicture::new_in_progress(meta);
        apply_reference_marking(
            &mut self.dpb,
            pic,
            last.nal_unit_type,
            last.nal_ref_idc,
            last.header.frame_num,
            1u32 << (last.sps.log2_max_frame_num_minus4 + 4).min(31),
            last.header.field_pic_flag,
            &last.header.mmco_ops,
            last.header.adaptive_ref_pic_marking,
            last.header.long_term_reference_flag,
        );
        // A picture with MMCO 5 starts a new output period, as in
        // OrderedDecoder: it and later pictures are output after all earlier
        if has_mmco5(&last.header.mmco_ops) {
            self.gop_id += 1;
        }
        self.gops.insert(open.seq, (self.gop_id, open.meta));

        let seq = open.seq;
        let slices = open.slices;
        let done_tx = self.done_tx.clone();
        let handle = std::thread::spawn(move || {
            // A panic drops the writer during unwinding, which completes the
            // picture with stand-in content so no reader waits forever.
            let result = match catch_unwind(AssertUnwindSafe(move || run_picture(slices, writer))) {
                Ok(result) => result,
                Err(_) => {
                    #[cfg(test)]
                    tests::WORKER_PANICS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Err(DecodeError::InvalidSyntax("decode worker panicked"))
                }
            };
            let _ = done_tx.send((seq, result));
        });
        self.inflight.push_back(handle);
        self.unreported += 1;
        true
    }

    /// Collect finished pictures and hand them to the output stage in coded
    /// order, emitting display-ready frames into `out`.
    fn pump(&mut self, out: &mut Vec<(Frame, M)>) {
        while let Ok((seq, res)) = self.done_rx.try_recv() {
            self.results.insert(seq, res);
            self.unreported -= 1;
        }
        self.inflight.retain(|h| !h.is_finished());

        while let Some(res) = self.results.remove(&self.commit_next) {
            let (gop, meta) = self
                .gops
                .remove(&self.commit_next)
                .expect("every dispatched picture has a recorded GOP and metadata");
            self.commit_next += 1;
            match res {
                Ok(ps) => {
                    let is_field = ps.field_pic_flag;
                    match finish_output(ps, &mut self.pending_field) {
                        Some(frame) => {
                            // A second field completes the pair, which keeps
                            // the first field's metadata. A frame picture
                            // keeps its own and leaves a pending field alone.
                            let meta = match (is_field, self.pending_meta.take()) {
                                (true, Some(first)) => first,
                                (false, pending) => {
                                    self.pending_meta = pending;
                                    meta
                                }
                                (true, None) => meta,
                            };
                            self.last_commit_output = true;
                            self.push_frame(gop, frame, meta, out);
                        }
                        None => {
                            // A field held as a first field (or replacing a
                            // stale one) takes this picture's metadata
                            if is_field {
                                self.pending_meta = self.pending_field.as_ref().map(|_| meta);
                            }
                            self.last_commit_output = false;
                        }
                    }
                }
                Err(e) => {
                    if self.first_error.is_none() {
                        self.first_error = Some(e);
                    }
                    self.last_commit_output = false;
                }
            }
        }
    }

    /// Block until a worker result arrives. Callers wait only while a
    /// dispatched picture is unreported, and a worker always sends its result,
    /// even after a panic, so this returns.
    fn wait_one_completion(&mut self) {
        if let Ok((seq, res)) = self.done_rx.recv() {
            self.results.insert(seq, res);
            self.unreported -= 1;
        }
    }

    /// Reorder-buffer push with `OrderedDecoder` semantics. Commits arrive in
    /// coded order, so the first frame of a newer GOP proves every older GOP
    /// is complete: drain them as one POC-sorted batch (what OrderedDecoder
    /// does when the IDR NAL arrives), then push and bound the depth.
    fn push_frame(&mut self, gop: u32, frame: Frame, meta: M, out: &mut Vec<(Frame, M)>) {
        if self.buffer.iter().any(|(g, _, _)| *g < gop) {
            let mut completed = Vec::new();
            let mut remaining = Vec::with_capacity(self.buffer.len());
            for entry in self.buffer.drain(..) {
                if entry.0 < gop {
                    completed.push(entry);
                } else {
                    remaining.push(entry);
                }
            }
            completed.sort_by_key(|(g, f, _)| (*g, f.pic_order_cnt));
            out.extend(completed.into_iter().map(|(_, f, m)| (f, m)));
            self.buffer = remaining;
        }
        self.buffer.push((gop, frame, meta));
        while self.buffer.len() > self.max_depth {
            let idx = self
                .buffer
                .iter()
                .enumerate()
                .min_by_key(|(_, (g, f, _))| (*g, f.pic_order_cnt))
                .map(|(i, _)| i)
                .unwrap();
            let (_, frame, meta) = self.buffer.remove(idx);
            out.push((frame, meta));
        }
    }
}

impl<M> Drop for ThreadedDecoder<M> {
    fn drop(&mut self) {
        // Workers only wait on each other, never on the coordinator, so they
        // all finish on their own.
        while let Some(handle) = self.inflight.pop_front() {
            let _ = handle.join();
        }
    }
}

/// First macroblock index a slice writes (MB-pair addresses with MBAFF).
fn first_mb_index(plan: &SlicePlan) -> usize {
    let first = plan.header.first_mb_in_slice as usize;
    if plan.header.mbaff_frame_flag {
        first * 2
    } else {
        first
    }
}

/// Worker side: decode every slice of one picture, deblocking and publishing
/// rows as they become final, then complete the shared picture.
fn run_picture(slices: Vec<QueuedSlice>, writer: PictureWriter) -> WorkerResult {
    let starts: Vec<usize> = slices
        .iter()
        .map(|slice| first_mb_index(&slice.plan))
        .collect();
    let mut sync = RowSync {
        writer,
        next_unit: 0,
        limit_mb: 0,
    };
    let mut pending: Option<PictureState> = None;
    let mut first_error: Option<DecodeError> = None;
    for (k, slice) in slices.iter().enumerate() {
        // Rows a later slice may still write must not be deblocked or
        // published yet.
        sync.limit_mb = starts[k + 1..].iter().copied().min().unwrap_or(usize::MAX);
        // As in the serial decoder, a failed slice keeps the MBs it decoded
        // before the error, and the picture carries on.
        match run_slice(&slice.plan, &slice.rbsp, pending.take(), Some(&mut sync)) {
            Ok(ps) => pending = Some(ps),
            Err(failure) => {
                pending = Some(*failure.state);
                if first_error.is_none() {
                    first_error = Some(failure.error);
                }
            }
        }
    }
    // With no decoded state, dropping `sync` completes the picture as a
    // stand-in.
    let mut ps = match pending {
        Some(ps) => ps,
        None => return Err(first_error.unwrap_or(DecodeError::InvalidSyntax("empty picture"))),
    };
    sync.finish(&mut ps);
    Ok(ps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::OrderedDecoder;
    use crate::nal::parse_annex_b;
    use std::time::Duration;

    /// Worker panics caught by `catch_unwind`, which would otherwise pass
    /// unnoticed as decode errors.
    pub(super) static WORKER_PANICS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    fn decode_serial(nals: &[NalUnit]) -> Vec<Frame> {
        let mut dec = OrderedDecoder::new();
        let mut frames = Vec::new();
        for nal in nals {
            if let Ok(f) = dec.decode_nal(nal) {
                frames.extend(f);
            }
        }
        frames.extend(dec.flush());
        frames
    }

    fn decode_threaded(nals: &[NalUnit], threads: usize) -> Vec<Frame> {
        let mut dec = ThreadedDecoder::new(threads);
        let mut frames = Vec::new();
        for nal in nals {
            if let Ok(f) = dec.decode_nal(nal) {
                frames.extend(f);
            }
        }
        frames.extend(dec.flush());
        frames
    }

    fn assert_same(name: &str, a: &[Frame], b: &[Frame]) {
        assert_eq!(a.len(), b.len(), "{name}: frame count differs");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(
                (x.width, x.height, x.pic_order_cnt),
                (y.width, y.height, y.pic_order_cnt),
                "{name}: frame {i} geometry/POC differs"
            );
            assert!(
                x.y == y.y && x.u == y.u && x.v == y.v,
                "{name}: frame {i} pixels differ"
            );
        }
    }

    fn all_streams() -> Vec<std::path::PathBuf> {
        let dir = format!("{}/testdata", env!("CARGO_MANIFEST_DIR"));
        let mut v: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "h264"))
            // The bench corpus is covered by the ignored test below.
            .filter(|p| {
                !p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("bench_")
            })
            .collect();
        v.sort();
        v
    }

    fn compare_all(threads: usize) {
        for path in all_streams() {
            let data = std::fs::read(&path).unwrap();
            let nals = parse_annex_b(&data);
            let serial = decode_serial(&nals);
            let threaded = decode_threaded(&nals, threads);
            assert_same(&path.display().to_string(), &serial, &threaded);
        }
    }

    #[test]
    fn threaded_multislice_picture_outlives_caller_payloads() {
        let fixture = include_bytes!("../testdata/ms_cabac_i4_test.h264");
        let expected = decode_serial(&parse_annex_b(fixture));
        assert_eq!(expected.len(), 1);
        let mut decoder = ThreadedDecoder::new(2);
        {
            let input = fixture.to_vec();
            for nal in parse_annex_b(&input) {
                assert!(decoder.decode_nal(&nal).unwrap().is_empty());
            }
        }
        assert_eq!(decoder.open.as_ref().unwrap().slices.len(), 4);
        assert_same("four-slice CABAC picture", &expected, &decoder.flush());
    }

    #[test]
    fn threaded_matches_serial_1_thread() {
        compare_all(1);
    }

    #[test]
    fn threaded_matches_serial_2_threads() {
        compare_all(2);
    }

    #[test]
    fn threaded_matches_serial_4_threads() {
        compare_all(4);
    }

    /// Decode with the NAL's index as metadata: non-slice NALs and
    /// continuation slices must not change which index a frame carries.
    fn decode_serial_meta(nals: &[NalUnit], max_depth: usize) -> Vec<(Frame, usize)> {
        let mut dec = OrderedDecoder::with_max_depth(max_depth);
        let mut frames = Vec::new();
        for (i, nal) in nals.iter().enumerate() {
            if let Ok(f) = dec.decode_nal_with_meta(nal, i) {
                frames.extend(f);
            }
        }
        frames.extend(dec.flush_with_meta());
        frames
    }

    fn decode_threaded_meta(
        nals: &[NalUnit],
        threads: usize,
        max_depth: usize,
    ) -> Vec<(Frame, usize)> {
        let mut dec = ThreadedDecoder::with_max_depth(threads, max_depth);
        let mut frames = Vec::new();
        for (i, nal) in nals.iter().enumerate() {
            if let Ok(f) = dec.decode_nal_with_meta(nal, i) {
                frames.extend(f);
            }
        }
        frames.extend(dec.flush_with_meta());
        frames
    }

    fn compare_all_meta(threads: usize, max_depth: usize) {
        for path in all_streams() {
            let data = std::fs::read(&path).unwrap();
            let nals = parse_annex_b(&data);
            let name = path.display().to_string();
            let serial = decode_serial_meta(&nals, max_depth);
            let threaded = decode_threaded_meta(&nals, threads, max_depth);
            let (serial_frames, serial_meta): (Vec<_>, Vec<_>) = serial.into_iter().unzip();
            let (threaded_frames, threaded_meta): (Vec<_>, Vec<_>) = threaded.into_iter().unzip();
            assert_same(&name, &serial_frames, &threaded_frames);
            assert_eq!(serial_meta, threaded_meta, "{name}: metadata differs");
        }
    }

    #[test]
    fn threaded_meta_matches_serial_1_thread() {
        compare_all_meta(1, 16);
    }

    #[test]
    fn threaded_meta_matches_serial_2_threads() {
        compare_all_meta(2, 16);
    }

    #[test]
    fn threaded_meta_matches_serial_4_threads() {
        compare_all_meta(4, 16);
    }

    /// A small reorder depth evicts from a full buffer on most pictures.
    #[test]
    fn threaded_meta_matches_serial_small_max_depth() {
        compare_all_meta(2, 2);
    }

    /// A flipped SPS bit turns the pictures into fields, and without NALs 15
    /// and 17 (the fields that would pair with it) the IDR field is left
    /// unpaired, followed by frames. The metadata path outputs the same
    /// frames as the plain path: the lone field keeps its own metadata (the
    /// IDR NAL, index 3) and does not pass it to the frame after it.
    #[test]
    fn unpaired_field_keeps_its_metadata() {
        let data = std::fs::read("testdata/cabac_b_test.h264").unwrap();
        let mut nals = parse_annex_b(&data);
        nals[0].rbsp.to_mut()[3] ^= 0x02;
        nals.remove(17);
        nals.remove(15);
        let plain = decode_threaded(&nals, 2);
        assert_eq!(plain.len(), 5);
        assert_eq!(plain[0].height, 32, "the IDR field is output alone");
        let with_meta = decode_threaded_meta(&nals, 2, 16);
        let pocs = |frames: &[Frame]| frames.iter().map(|f| f.pic_order_cnt).collect::<Vec<_>>();
        let (frames, meta): (Vec<_>, Vec<_>) = with_meta.into_iter().unzip();
        assert_eq!(pocs(&frames), pocs(&plain));
        assert_eq!(meta[0], 3, "lone field: {meta:?}");
        let mut distinct = meta.clone();
        distinct.dedup();
        assert_eq!(distinct, meta, "one picture's metadata on two frames");
    }

    #[test]
    #[ignore = "slow: decodes the whole bench corpus twice"]
    fn threaded_matches_serial_bench_corpus() {
        let dir = format!("{}/testdata", env!("CARGO_MANIFEST_DIR"));
        for name in [
            "bench_720p_300f_bframes",
            "bench_720p_300f_bframes_complex",
            "bench_1080p_100f_complex",
            "bench_1080p_100f_ponly",
        ] {
            let data = std::fs::read(format!("{dir}/{name}.h264")).unwrap();
            let nals = parse_annex_b(&data);
            assert_same(name, &decode_serial(&nals), &decode_threaded(&nals, 4));
        }
    }

    /// Readers block until the rows they need are published, see only the
    /// published prefix, and a dropped writer completes the picture.
    #[test]
    fn in_progress_picture_row_publication() {
        let meta = PictureMeta {
            width: 32,
            height: 48,
            frame_num: 0,
            pic_order_cnt: 0,
            field_poc: [0, 0],
            mb_width: 2,
            is_intra: false,
            structure: PictureStructure::Frame,
            chroma_422: false,
            sample_bytes: 1,
        };
        let (pic, mut writer) = DecodedPicture::new_in_progress(meta);
        assert!(pic.luma().is_empty());
        let y = vec![7u8; 32 * 48];
        let c = vec![9u8; 16 * 24];
        let reader = {
            let pic = Arc::clone(&pic);
            std::thread::spawn(move || {
                // Needs luma line 17, i.e. MB row 1.
                pic.wait_luma(32 * 18);
                pic.luma().len()
            })
        };
        std::thread::sleep(Duration::from_millis(20));
        writer.publish(&y, &c, &c, 1);
        assert_eq!(pic.luma().len(), 32 * 16);
        assert_eq!(pic.chroma(0).len(), 16 * 8);
        writer.publish(&y, &c, &c, 2);
        assert!(reader.join().unwrap() >= 32 * 32);
        // The last row is only published by finish/drop.
        writer.publish(&y, &c, &c, 3);
        assert_eq!(pic.luma().len(), 32 * 32);
        drop(writer);
        assert_eq!(pic.luma().len(), 32 * 48);
        assert!(pic.luma()[..32 * 32].iter().all(|&b| b == 7));
        assert!(pic.luma()[32 * 32..].iter().all(|&b| b == 128));
        assert_eq!(pic.motion().ref_idx_l0.len(), 2 * 3 * 16);
    }

    /// Unsupported formats are rejected by the threaded decoder too.
    #[test]
    fn threaded_rejects_unsupported_formats() {
        for name in [
            "unsupported_444",
            "unsupported_420_9bit",
            "unsupported_lossless",
        ] {
            let path = format!("{}/testdata/{}.h264", env!("CARGO_MANIFEST_DIR"), name);
            let data = std::fs::read(&path).unwrap();
            let nals = parse_annex_b(&data);
            let mut dec = ThreadedDecoder::new(2);
            let mut rejected = 0;
            for nal in &nals {
                match dec.decode_nal(nal) {
                    Err(DecodeError::Unsupported(_)) => rejected += 1,
                    Ok(frames) => assert!(frames.is_empty(), "{name}"),
                    Err(e) => panic!("{name}: {e}"),
                }
            }
            assert!(rejected > 0, "{name}");
            assert!(dec.flush().is_empty(), "{name}");
        }
    }

    /// Truncating one slice NAL in the middle of a stream, inside or after its
    /// header, loses that picture only: errors never discard frames that were
    /// ready, whichever thread count and reorder depth.
    #[test]
    fn truncated_slice_keeps_other_pictures() {
        let data = std::fs::read("testdata/p_multi_frame.h264").unwrap();
        let slices: Vec<usize> = parse_annex_b(&data)
            .iter()
            .enumerate()
            .filter(|(_, n)| matches!(n.nal_unit_type, NalUnitType::Slice | NalUnitType::SliceIdr))
            .map(|(i, _)| i)
            .collect();
        let victim = slices[slices.len() / 2];
        let all: Vec<i32> = decode_serial(&parse_annex_b(&data))
            .iter()
            .map(|f| f.pic_order_cnt)
            .collect();
        let lost = all[slices.len() / 2];
        for len in 0..24 {
            for threads in 1..=3 {
                for max_depth in [0, 1, 16] {
                    let mut nals = parse_annex_b(&data);
                    nals[victim].rbsp.to_mut().truncate(len);
                    let mut dec = ThreadedDecoder::with_max_depth(threads, max_depth);
                    let mut got = Vec::new();
                    for nal in &nals {
                        if let Ok(frames) = dec.decode_nal(nal) {
                            got.extend(frames.iter().map(|f| f.pic_order_cnt));
                        }
                    }
                    got.extend(dec.flush().iter().map(|f| f.pic_order_cnt));
                    assert!(
                        all.iter().filter(|&&poc| poc != lost).all(|poc| got.contains(poc)),
                        "cut to {len} bytes, {threads} threads, depth {max_depth}: got {got:?} of {all:?}"
                    );
                }
            }
        }
    }

    /// A broken header on the slice starting a new picture: the picture it
    /// completed is output by every decoder (the serial ones dropped it).
    #[test]
    fn new_picture_header_error_matches_serial() {
        let data = std::fs::read(format!(
            "{}/testdata/fuzz_regressions/new_picture_header_error.h264",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let nals = parse_annex_b(&data);
        let serial = decode_serial(&nals);
        assert_eq!(serial.len(), 2);
        for threads in [1, 2, 4] {
            assert_same(
                &format!("{threads} threads"),
                &serial,
                &decode_threaded(&nals, threads),
            );
        }
    }

    /// Damaged streams that leave a first field held: one when a broken
    /// slice header completes the picture after it, one when the stream
    /// ends. OrderedDecoder kept no metadata for a held field, so outputting
    /// it panicked; both decoders now give a field pair its first field's
    /// metadata and a held field its own.
    #[test]
    fn held_field_meta_matches_serial() {
        for name in [
            "held_field_meta_after_header_error.h264",
            "lone_last_field_meta.h264",
        ] {
            let data = std::fs::read(format!(
                "{}/testdata/fuzz_regressions/{name}",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap();
            let nals = parse_annex_b(&data);
            let serial = decode_serial_meta(&nals, 16);
            assert!(!serial.is_empty());
            let (serial_frames, serial_meta): (Vec<_>, Vec<_>) = serial.into_iter().unzip();
            for threads in [1, 2, 4] {
                let threaded = decode_threaded_meta(&nals, threads, 16);
                let (threaded_frames, threaded_meta): (Vec<_>, Vec<_>) =
                    threaded.into_iter().unzip();
                let what = format!("{name}, {threads} threads");
                assert_same(&what, &serial_frames, &threaded_frames);
                assert_eq!(serial_meta, threaded_meta, "{what}: metadata differs");
            }
        }
    }

    /// A damaged first slice of an MBAFF picture continues the picture
    /// before it with another POC. The serial decoder took that slice's
    /// POC but kept the first slice's field POCs, the coordinator took both
    /// from it, so field MBs of a later B picture referencing it (implicit
    /// weights, temporal direct) decoded differently.
    #[test]
    fn continuation_slice_field_poc_matches_serial() {
        let data = std::fs::read(format!(
            "{}/testdata/fuzz_regressions/continuation_slice_field_poc.h264",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let nals = parse_annex_b(&data);
        let serial = decode_serial(&nals);
        assert_eq!(serial.len(), 23);
        for threads in [1, 2, 4] {
            assert_same(
                &format!("{threads} threads"),
                &serial,
                &decode_threaded(&nals, threads),
            );
        }
    }

    /// A non-reference slice continuing a reference picture under a 10-bit
    /// SPS is rejected (PictureLayout), so the picture stays a reference and
    /// the all-skip P picture after it copies its I_PCM samples (200). The
    /// coordinator used to take the picture's nal_ref_idc and numbering from
    /// that rejected slice, so threaded output lost the reference.
    #[test]
    fn rejected_continuation_slice_matches_serial() {
        let data = std::fs::read(format!(
            "{}/testdata/fuzz_regressions/threaded_rejected_last_slice.h264",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let nals = parse_annex_b(&data);
        let serial = decode_serial(&nals);
        assert_eq!(serial.len(), 3);
        assert!(serial[2].y.iter().all(|&s| s == 200));
        for threads in [1, 2, 4] {
            assert_same(
                &format!("{threads} threads"),
                &serial,
                &decode_threaded(&nals, threads),
            );
        }
    }

    /// Malformed inputs from the fuzz corpus must not hang or panic the
    /// coordinator or its workers.
    #[test]
    fn threaded_survives_fuzz_regressions() {
        let dir = format!("{}/testdata/fuzz_regressions", env!("CARGO_MANIFEST_DIR"));
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            let panics = WORKER_PANICS.load(std::sync::atomic::Ordering::Relaxed);
            let data = std::fs::read(&path).unwrap();
            let mut dec = ThreadedDecoder::new(3);
            if path.extension().is_some_and(|x| x == "h264") {
                for nal in parse_annex_b(&data) {
                    let _ = dec.decode_nal(&nal);
                }
            } else {
                if data.len() < 2 {
                    continue;
                }
                let split = (data[0] as usize).min(data.len() - 1);
                let Ok(cfg) = crate::nal::parse_avcc_config(&data[1..1 + split]) else {
                    continue;
                };
                for nal in cfg.sps_nals.iter().chain(cfg.pps_nals.iter()) {
                    let _ = dec.decode_nal(nal);
                }
                for nal in crate::nal::parse_avcc(&data[1 + split..], cfg.length_size) {
                    let _ = dec.decode_nal(&nal);
                }
            }
            let _ = dec.flush();
            assert_eq!(
                WORKER_PANICS.load(std::sync::atomic::Ordering::Relaxed),
                panics,
                "{}: a decode worker panicked",
                path.display()
            );
        }
    }
}
