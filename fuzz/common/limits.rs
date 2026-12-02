//! Picture size cap for the whole-stream fuzz targets.
//!
//! The decoder accepts pictures up to 16384x16384, and a few bytes of input
//! can make it decode and deblock several of them, which takes seconds in
//! the instrumented build and trips libFuzzer's timeout without finding a
//! bug. Like FFmpeg's `max_pixels` in its fuzzer, SPSs coding pictures
//! larger than 1080p are skipped.

use rust_h264::nal::{parse_sps_info, NalUnit, NalUnitType};

/// Coded samples of a 1920x1088 picture.
const MAX_PIXELS: u64 = 1920 * 1088;

/// Whether `nal` is an SPS for pictures above [`MAX_PIXELS`].
pub fn too_large(nal: &NalUnit<'_>) -> bool {
    nal.nal_unit_type == NalUnitType::Sps
        && parse_sps_info(nal).is_ok_and(|info| {
            u64::from(info.coded_width) * u64::from(info.coded_height) > MAX_PIXELS
        })
}
