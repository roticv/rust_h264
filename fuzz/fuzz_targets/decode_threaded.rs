#![no_main]

//! `ThreadedDecoder` fuzz: the slice-data inputs of `decode_slice_data`,
//! decoded on worker threads. Covers the coordinator (slice planning, DPB
//! insertion of in-progress pictures, commit order, reorder buffer) and the
//! row-level reference waits, which must not panic or deadlock on damage.
//!
//! `ThreadedDecoder` promises output byte-identical to `OrderedDecoder`, on
//! damaged streams too, so each input is also decoded with `OrderedDecoder`
//! and the frames must match.

use libfuzzer_sys::fuzz_target;
use rust_h264::decoder::{Frame, OrderedDecoder};
use rust_h264::threading::ThreadedDecoder;

#[path = "../common/slice_mutation.rs"]
mod slice_mutation;

fuzz_target!(|data: &[u8]| {
    let nals = slice_mutation::mutated_nals(data);

    let mut threaded = ThreadedDecoder::new(3);
    let mut threaded_frames = Vec::new();
    for nal in &nals {
        if let Ok(frames) = threaded.decode_nal(nal) {
            threaded_frames.extend(frames);
        }
    }
    threaded_frames.extend(threaded.flush());

    let mut serial = OrderedDecoder::new();
    let mut serial_frames = Vec::new();
    for nal in &nals {
        if let Ok(frames) = serial.decode_nal(nal) {
            serial_frames.extend(frames);
        }
    }
    serial_frames.extend(serial.flush());

    assert_eq!(
        threaded_frames.len(),
        serial_frames.len(),
        "frame count differs"
    );
    for (i, (t, s)) in threaded_frames.iter().zip(&serial_frames).enumerate() {
        assert!(same(t, s), "frame {i} differs");
    }
});

fn same(a: &Frame, b: &Frame) -> bool {
    (a.width, a.height, a.pic_order_cnt, a.chroma_format, a.bit_depth)
        == (b.width, b.height, b.pic_order_cnt, b.chroma_format, b.bit_depth)
        && a.y == b.y
        && a.u == b.u
        && a.v == b.v
}
