#![no_main]

//! `ThreadedDecoder` fuzz: the slice-data inputs of `decode_slice_data`,
//! decoded on worker threads. Covers the coordinator (slice planning, DPB
//! insertion of in-progress pictures, commit order, reorder buffer) and the
//! row-level reference waits, which must not panic or deadlock on damage.
//!
//! `ThreadedDecoder` promises output byte-identical to `OrderedDecoder`, on
//! damaged streams too, so each input is also decoded with `OrderedDecoder`
//! and the frames must match, each with the same metadata (the index of the
//! NAL it was passed with).

use libfuzzer_sys::fuzz_target;
use rust_h264::decoder::{Frame, OrderedDecoder};
use rust_h264::nal::NalUnit;
use rust_h264::threading::ThreadedDecoder;

#[path = "../common/slice_mutation.rs"]
mod slice_mutation;

fuzz_target!(|data: &[u8]| {
    let nals = slice_mutation::mutated_nals(data);

    let threaded_frames = decode(
        &nals,
        ThreadedDecoder::new(3),
        |d, n, i| d.decode_nal_with_meta(n, i),
        ThreadedDecoder::flush_with_meta,
    );
    let serial_frames = decode(
        &nals,
        OrderedDecoder::new(),
        |d, n, i| d.decode_nal_with_meta(n, i),
        OrderedDecoder::flush_with_meta,
    );

    assert_eq!(
        threaded_frames.len(),
        serial_frames.len(),
        "frame count differs"
    );
    for (i, ((t, tm), (s, sm))) in threaded_frames.iter().zip(&serial_frames).enumerate() {
        assert!(same(t, s), "frame {i} differs");
        assert_eq!(tm, sm, "frame {i} metadata differs");
    }
});

/// Decode with each NAL's index as its metadata.
fn decode<D, E>(
    nals: &[NalUnit],
    mut decoder: D,
    decode_nal: impl Fn(&mut D, &NalUnit, usize) -> Result<Vec<(Frame, usize)>, E>,
    flush: impl Fn(&mut D) -> Vec<(Frame, usize)>,
) -> Vec<(Frame, usize)> {
    let mut frames = Vec::new();
    for (i, nal) in nals.iter().enumerate() {
        if let Ok(f) = decode_nal(&mut decoder, nal, i) {
            frames.extend(f);
        }
    }
    frames.extend(flush(&mut decoder));
    frames
}

fn same(a: &Frame, b: &Frame) -> bool {
    (
        a.width,
        a.height,
        a.pic_order_cnt,
        a.chroma_format,
        a.bit_depth,
    ) == (
        b.width,
        b.height,
        b.pic_order_cnt,
        b.chroma_format,
        b.bit_depth,
    ) && a.y == b.y
        && a.u == b.u
        && a.v == b.v
}
