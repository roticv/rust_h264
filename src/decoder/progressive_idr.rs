use super::{Frame, InputLimitedDecodeError, InputLimitedDecoder};
use crate::bitstream::BitstreamReader;
use crate::nal::{NalUnit, NalUnitType};
use crate::slice::{parse_slice_header, SliceType};

/// Why an input was refused by the progressive single-IDR decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProgressiveIdrModeError {
    /// A coded slice was not an IDR or used data partitioning.
    NonIdrSlice,
    /// An IDR slice was not intra-coded.
    NonIntraSlice,
    /// The SPS selected by the slice allows interlaced pictures.
    InterlacedSequence,
    /// The slice header or its referenced parameter sets could not be read.
    InvalidSliceHeader,
    /// The first coded slice does not start the picture.
    MissingFirstSlice,
    /// The slice starts another picture or disagrees with the admitted picture's identity.
    AdditionalPicture,
    /// Parameter sets cannot change after the picture begins.
    LateParameterSet,
    /// This mode has no rule for the supplied NAL kind.
    UnsupportedNal,
}

impl core::fmt::Display for ProgressiveIdrModeError {
    fn fmt(&self, out: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        out.write_str(match self {
            Self::NonIdrSlice => "expected an IDR slice",
            Self::NonIntraSlice => "expected an intra-coded IDR slice",
            Self::InterlacedSequence => "the selected sequence is interlaced",
            Self::InvalidSliceHeader => "the slice header or its parameter sets are invalid",
            Self::MissingFirstSlice => "the first slice does not start the picture",
            Self::AdditionalPicture => "the input contains more than one picture",
            Self::LateParameterSet => "parameter sets follow the start of the picture",
            Self::UnsupportedNal => "unsupported NAL in a progressive IDR picture",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ProgressiveIdrModeError {}

/// A mode refusal or an ordinary error from the bounded sequential decoder.
#[derive(Debug)]
pub enum ProgressiveIdrDecodeError {
    /// The NAL or picture could not be decoded within the supplied limits.
    Decode(InputLimitedDecodeError),
    /// The NAL does not belong to the supported picture profile.
    Mode(ProgressiveIdrModeError),
}

impl core::fmt::Display for ProgressiveIdrDecodeError {
    fn fmt(&self, out: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Decode(error) => core::fmt::Display::fmt(error, out),
            Self::Mode(error) => core::fmt::Display::fmt(error, out),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ProgressiveIdrDecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(error) => Some(error),
            Self::Mode(error) => Some(error),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PictureIdentity {
    pps: u32,
    frame_num: u32,
    idr_pic_id: Option<u32>,
    pic_order_cnt_lsb: u32,
    delta_pic_order_cnt_bottom: i32,
    delta_pic_order_cnt: [i32; 2],
}

/// Bounded sequential decoding restricted to one progressive, intra-coded IDR picture.
///
/// Supply its parameter sets before the first slice. Continuations must identify the
/// same picture. A mode refusal stops decoding permanently, including on flush.
/// This excludes inter-picture prediction and field assembly from the admitted profile.
/// The picture storage ceiling includes retained SPS and PPS values, the padded readers
/// used to parse those parameter sets, the SPS offset buffer while its reader is live,
/// and the padded readers used to inspect and decode each IDR slice.
/// Replacement admits both old and new parameter payloads while they coexist. Arc headers,
/// map nodes and allocator overhead are outside the byte count.
/// Finalization returns its output without building a reference picture: no later picture
/// in this profile can use one. The budgets do not cover every allocation or all decoder work.
pub struct ProgressiveIdrDecoder {
    inner: InputLimitedDecoder,
    picture: Option<PictureIdentity>,
    finished: bool,
    refusal: Option<ProgressiveIdrModeError>,
}

impl ProgressiveIdrDecoder {
    /// Use the input, tracked picture storage and macroblock ceilings of
    /// [InputLimitedDecoder::new], with parameter payloads added to picture storage.
    pub fn new(
        max_macroblock_visits: usize,
        max_picture_storage_bytes: usize,
        max_nals: usize,
        max_rbsp_bytes: usize,
    ) -> Self {
        let mut inner = InputLimitedDecoder::new(
            max_macroblock_visits,
            max_picture_storage_bytes,
            max_nals,
            max_rbsp_bytes,
        );
        inner
            .inner
            .inner
            .budget
            .picture_storage
            .as_mut()
            .expect("the input-limited decoder has a picture storage budget")
            .parameter_set_bytes = Some(0);
        Self {
            inner,
            picture: None,
            finished: false,
            refusal: None,
        }
    }

    /// Admit and decode one NAL. The accepted picture is only returned by [Self::flush].
    pub fn decode_nal(&mut self, nal: &NalUnit) -> Result<(), ProgressiveIdrDecodeError> {
        self.mode_status()?;
        self.inner
            .admit_nal(nal)
            .map_err(ProgressiveIdrDecodeError::Decode)?;
        if nal.nal_unit_type == NalUnitType::SliceIdr {
            self.admit_slice_reader(nal)
                .map_err(ProgressiveIdrDecodeError::Decode)?;
        }
        let identity = self.admit_mode(nal).map_err(|error| {
            self.refusal = Some(error);
            ProgressiveIdrDecodeError::Mode(error)
        })?;
        if let Some(identity) = identity {
            self.picture = Some(identity);
        }
        let frame = self
            .inner
            .inner
            .decode_nal(nal)
            .map_err(InputLimitedDecodeError::Decode)
            .map_err(ProgressiveIdrDecodeError::Decode)?;
        debug_assert!(frame.is_none());
        Ok(())
    }

    /// Finalize the one picture, if present and no limit or mode refusal occurred.
    pub fn flush(&mut self) -> Result<Option<Frame>, ProgressiveIdrDecodeError> {
        self.mode_status()?;
        self.inner
            .admission_status()
            .map_err(ProgressiveIdrDecodeError::Decode)?;
        let state = &mut self.inner.inner.inner;
        if let Some(picture) = &state.decoder.pending {
            if state.budget.reserve(picture.mb_slice_id.len()) {
                state.budget.admit_picture_storage(|| {
                    state
                        .decoder
                        .live_picture_storage()?
                        .checked_add(picture.progressive_crop_storage_bytes()?)
                });
            }
        }
        self.inner
            .admission_status()
            .map_err(ProgressiveIdrDecodeError::Decode)?;
        let frame = self
            .inner
            .inner
            .inner
            .decoder
            .finish_single_progressive_output();
        self.finished |= frame.is_some();
        Ok(frame)
    }

    fn admit_slice_reader(&mut self, nal: &NalUnit) -> Result<(), InputLimitedDecodeError> {
        let state = &mut self.inner.inner.inner;
        let required = state.decoder.live_picture_storage().and_then(|live| {
            live.checked_add(BitstreamReader::padded_storage_bytes(nal.rbsp.len())?)
        });
        state.budget.admit_picture_storage(|| required);
        self.inner.admission_status()
    }

    fn mode_status(&self) -> Result<(), ProgressiveIdrDecodeError> {
        self.refusal
            .map_or(Ok(()), |error| Err(ProgressiveIdrDecodeError::Mode(error)))
    }

    fn admit_mode(
        &self,
        nal: &NalUnit,
    ) -> Result<Option<PictureIdentity>, ProgressiveIdrModeError> {
        use ProgressiveIdrModeError as Mode;

        match nal.nal_unit_type {
            NalUnitType::Sps | NalUnitType::Pps if self.picture.is_some() => {
                Err(Mode::LateParameterSet)
            }
            NalUnitType::Sps
            | NalUnitType::Pps
            | NalUnitType::Sei
            | NalUnitType::AccessUnitDelimiter
            | NalUnitType::EndOfSequence
            | NalUnitType::EndOfStream
            | NalUnitType::FillerData => Ok(None),
            NalUnitType::Slice
            | NalUnitType::SliceDataA
            | NalUnitType::SliceDataB
            | NalUnitType::SliceDataC => Err(Mode::NonIdrSlice),
            NalUnitType::Other(_) => Err(Mode::UnsupportedNal),
            NalUnitType::SliceIdr => self.admit_idr(nal).map(Some),
        }
    }

    fn admit_idr(&self, nal: &NalUnit) -> Result<PictureIdentity, ProgressiveIdrModeError> {
        use ProgressiveIdrModeError as Mode;

        let mut reader = BitstreamReader::new(&nal.rbsp);
        let first_mb = reader.read_ue().map_err(|_| Mode::InvalidSliceHeader)?;
        if self.finished || (self.picture.is_some() && first_mb == 0) {
            return Err(Mode::AdditionalPicture);
        }
        if self.picture.is_none() && first_mb != 0 {
            return Err(Mode::MissingFirstSlice);
        }
        let slice_type = reader.read_ue().map_err(|_| Mode::InvalidSliceHeader)?;
        if !matches!(slice_type, 2 | 7) {
            return Err(Mode::NonIntraSlice);
        }
        let pps_id = reader.read_ue().map_err(|_| Mode::InvalidSliceHeader)?;
        drop(reader);
        let decoder = &self.inner.inner.inner.decoder;
        let pps = decoder
            .pps_table
            .get(&pps_id)
            .ok_or(Mode::InvalidSliceHeader)?;
        let sps = decoder
            .sps_table
            .get(&pps.seq_parameter_set_id)
            .ok_or(Mode::InvalidSliceHeader)?;
        if !sps.frame_mbs_only_flag {
            return Err(Mode::InterlacedSequence);
        }
        // With progressive IDR and intra coding already checked, this header cannot
        // enter the reference modification, weight-table or adaptive marking loops.
        let (header, _) =
            parse_slice_header(&nal.rbsp, sps, pps, nal.nal_unit_type, nal.nal_ref_idc)
                .map_err(|_| Mode::InvalidSliceHeader)?;
        debug_assert_eq!(header.slice_type, SliceType::I);
        if header.redundant_pic_cnt != 0 {
            return Err(Mode::AdditionalPicture);
        }
        let identity = PictureIdentity {
            pps: pps_id,
            frame_num: header.frame_num,
            idr_pic_id: header.idr_pic_id,
            pic_order_cnt_lsb: header.pic_order_cnt_lsb,
            delta_pic_order_cnt_bottom: header.delta_pic_order_cnt_bottom,
            delta_pic_order_cnt: header.delta_pic_order_cnt,
        };
        if self.picture.is_some_and(|picture| picture != identity) {
            return Err(Mode::AdditionalPicture);
        }
        Ok(identity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::Decoder;
    use crate::nal::parse_annex_b;
    use alloc::vec::Vec;

    const MULTISLICE_IDR: &[u8] = include_bytes!("../../testdata/ms_cabac_i4_test.h264");
    const PROGRESSIVE_P_STREAM: &[u8] = include_bytes!("../../testdata/ms_cavlc_p_test.h264");

    fn decoder_for(nals: &[NalUnit]) -> ProgressiveIdrDecoder {
        let bytes = nals.iter().map(|nal| nal.rbsp.len()).sum();
        ProgressiveIdrDecoder::new(128, 256 * 1024, nals.len(), bytes)
    }

    #[test]
    fn bounded_progressive_idr_accepts_four_cabac_slices() {
        let nals = parse_annex_b(MULTISLICE_IDR);
        assert_eq!(
            nals.iter()
                .filter(|nal| nal.nal_unit_type == NalUnitType::SliceIdr)
                .count(),
            4
        );
        let mut bounded = decoder_for(&nals);
        let mut legacy = Decoder::new();
        for nal in &nals {
            bounded.decode_nal(nal).unwrap();
            assert!(legacy.decode_nal(nal).unwrap().is_none());
        }
        assert_eq!(
            (
                bounded.inner.remaining_nals,
                bounded.inner.remaining_rbsp_bytes
            ),
            (0, 0)
        );
        let bounded_frame = bounded.flush().unwrap().expect("bounded picture");
        let legacy_frame = legacy.flush().expect("legacy picture");
        assert_eq!((bounded_frame.width, bounded_frame.height), (64, 64));
        assert!(
            bounded_frame.y == legacy_frame.y
                && bounded_frame.u == legacy_frame.u
                && bounded_frame.v == legacy_frame.v
        );
        assert_eq!(
            (
                bounded_frame.pic_order_cnt,
                bounded_frame.chroma_format,
                bounded_frame.bit_depth
            ),
            (
                legacy_frame.pic_order_cnt,
                legacy_frame.chroma_format,
                legacy_frame.bit_depth
            )
        );
        assert_eq!(
            bounded
                .inner
                .inner
                .inner
                .decoder
                .dpb
                .picture_storage_bytes(),
            Some(0)
        );
        assert!(legacy.dpb.picture_storage_bytes().unwrap() > 0);
        assert!(bounded.flush().unwrap().is_none());
    }

    #[test]
    fn bounded_progressive_idr_reserves_only_output_storage_at_cropped_flush() {
        use super::super::{
            MacroblockDecodeError, MacroblockLimitExceeded, PictureLimitedDecodeError,
            PictureStorageLimitExceeded,
        };

        let nals = parse_annex_b(include_bytes!("../../testdata/crop_left_top.h264"));
        let mut starts = nals.iter().enumerate().filter(|(_, nal)| {
            matches!(
                nal.nal_unit_type,
                NalUnitType::Slice | NalUnitType::SliceIdr
            ) && BitstreamReader::new(&nal.rbsp).read_ue() == Ok(0)
        });
        let (_, first) = starts.next().expect("first picture");
        assert_eq!(first.nal_unit_type, NalUnitType::SliceIdr);
        let (next, _) = starts.next().expect("next picture");
        let primary = &nals[..next];
        let setup = || {
            let bytes = primary.iter().map(|nal| nal.rbsp.len()).sum();
            let mut bounded =
                ProgressiveIdrDecoder::new(usize::MAX, usize::MAX, primary.len(), bytes);
            for nal in primary {
                bounded.decode_nal(nal).unwrap();
            }
            bounded
        };

        // Set the cap after the feed so the assertion isolates finalization from slice admission.
        let mut exact = setup();
        let state = &mut exact.inner.inner.inner;
        let pending = state
            .decoder
            .pending
            .as_ref()
            .expect("pending cropped picture");
        let crop_bytes = 104 * 64 * 3 / 2;
        assert_eq!(pending.progressive_crop_storage_bytes(), Some(crop_bytes));
        let visits = pending.mb_slice_id.len();
        let storage = state.budget.picture_storage.as_mut().unwrap();
        let required = state.decoder.live_picture_storage().unwrap()
            + storage.parameter_set_bytes.unwrap()
            + crop_bytes;
        storage.limit = required;
        state.budget.remaining = visits;
        let frame = exact
            .flush()
            .unwrap()
            .expect("crop fits at the exact output peak");
        assert_eq!((frame.width, frame.height), (104, 64));
        assert_eq!(exact.inner.inner.inner.budget.remaining, 0);
        assert!(exact.flush().unwrap().is_none());

        let mut legacy = Decoder::new();
        for nal in primary {
            assert!(legacy.decode_nal(nal).unwrap().is_none());
        }
        let legacy_frame = legacy.flush().expect("legacy crop");
        assert_eq!(
            (frame.pic_order_cnt, frame.chroma_format, frame.bit_depth),
            (
                legacy_frame.pic_order_cnt,
                legacy_frame.chroma_format,
                legacy_frame.bit_depth
            )
        );
        assert_eq!(
            (frame.y, frame.u, frame.v),
            (legacy_frame.y, legacy_frame.u, legacy_frame.v)
        );

        let mut short = setup();
        short
            .inner
            .inner
            .inner
            .budget
            .picture_storage
            .as_mut()
            .unwrap()
            .limit = required - 1;
        let refusal = PictureStorageLimitExceeded {
            required: Some(required),
            limit: required - 1,
        };
        assert_eq!(storage_refusal(short.flush()), Some(refusal));
        assert!(short.inner.inner.inner.decoder.pending.is_some());
        assert_eq!(
            short.inner.inner.inner.decoder.dpb.picture_storage_bytes(),
            Some(0)
        );
        assert_eq!(storage_refusal(short.flush()), Some(refusal));

        let mut work_short = setup();
        work_short.inner.inner.inner.budget.remaining = visits - 1;
        for _ in 0..2 {
            assert!(matches!(
                work_short.flush(),
                Err(ProgressiveIdrDecodeError::Decode(InputLimitedDecodeError::Decode(
                    PictureLimitedDecodeError::Decode(MacroblockDecodeError::Limit(
                        MacroblockLimitExceeded { required, remaining },
                    )),
                ))) if required == visits && remaining == visits - 1
            ));
        }
        assert!(work_short.inner.inner.inner.decoder.pending.is_some());
    }

    fn padded_reader_bytes(nal: &NalUnit) -> usize {
        BitstreamReader::new(&nal.rbsp).peek_bytes(usize::MAX).len()
    }

    #[test]
    fn bounded_progressive_idr_reserves_sps_reader_and_offsets_before_storage() {
        let nals = parse_annex_b(include_bytes!("../../testdata/jm_poc_type1_test.h264"));
        let sps = nals
            .iter()
            .find(|nal| nal.nal_unit_type == NalUnitType::Sps)
            .unwrap();
        let parsed = crate::sps::parse_sps(&sps.rbsp).unwrap();
        assert_eq!(parsed.pic_order_cnt_type, 1);
        assert_eq!(parsed.offset_for_ref_frame.len(), 1);
        let offsets = core::mem::size_of::<i32>();
        let parameter = core::mem::size_of::<crate::sps::Sps>() + offsets;
        let reader = padded_reader_bytes(sps);
        let reader_and_offsets = reader + offsets;
        let replacement_peak = parameter + parameter.max(reader_and_offsets);
        let decoder_at = |limit| ProgressiveIdrDecoder::new(0, limit, 3, 3 * sps.rbsp.len());

        for required in [reader, reader_and_offsets] {
            let mut too_short = decoder_at(required - 1);
            let refusal = super::super::PictureStorageLimitExceeded {
                required: Some(required),
                limit: required - 1,
            };
            assert_eq!(storage_refusal(too_short.decode_nal(sps)), Some(refusal));
            assert_eq!(storage_refusal(too_short.flush()), Some(refusal));
            assert!(too_short.inner.inner.inner.decoder.sps_table.is_empty());
        }

        let mut too_short = decoder_at(replacement_peak - 1);
        too_short.decode_nal(sps).unwrap();
        let before =
            too_short.inner.inner.inner.decoder.sps_table[&parsed.seq_parameter_set_id].clone();
        assert_eq!(
            storage_refusal(too_short.decode_nal(sps)),
            Some(super::super::PictureStorageLimitExceeded {
                required: Some(replacement_peak),
                limit: replacement_peak - 1,
            })
        );
        assert!(alloc::sync::Arc::ptr_eq(
            &before,
            &too_short.inner.inner.inner.decoder.sps_table[&parsed.seq_parameter_set_id],
        ));

        let mut exact = decoder_at(replacement_peak);
        for _ in 0..3 {
            exact.decode_nal(sps).unwrap();
        }
        assert_eq!(exact.inner.inner.inner.decoder.sps_table.len(), 1);
    }

    #[test]
    fn bounded_progressive_idr_reserves_pps_reader_with_retained_sps() {
        let nals = parse_annex_b(MULTISLICE_IDR);
        let sps = nals
            .iter()
            .find(|nal| nal.nal_unit_type == NalUnitType::Sps)
            .unwrap();
        let pps = nals
            .iter()
            .find(|nal| nal.nal_unit_type == NalUnitType::Pps)
            .unwrap();
        let parsed = crate::sps::parse_sps(&sps.rbsp).unwrap();
        let retained = core::mem::size_of::<crate::sps::Sps>()
            + parsed.offset_for_ref_frame.len() * core::mem::size_of::<i32>();
        let reader_peak = retained + padded_reader_bytes(pps);
        let install_peak = retained + core::mem::size_of::<crate::pps::Pps>();
        let decoder_at = |limit| {
            let mut decoder =
                ProgressiveIdrDecoder::new(0, limit, 3, sps.rbsp.len() + 2 * pps.rbsp.len());
            decoder.decode_nal(sps).unwrap();
            decoder
        };

        let mut too_short = decoder_at(reader_peak - 1);
        let refusal = super::super::PictureStorageLimitExceeded {
            required: Some(reader_peak),
            limit: reader_peak - 1,
        };
        assert_eq!(storage_refusal(too_short.decode_nal(pps)), Some(refusal));
        assert_eq!(storage_refusal(too_short.decode_nal(pps)), Some(refusal));
        assert_eq!(storage_refusal(too_short.flush()), Some(refusal));
        assert!(too_short.inner.inner.inner.decoder.pps_table.is_empty());
        assert_eq!(too_short.inner.inner.inner.decoder.sps_table.len(), 1);

        let mut exact = decoder_at(reader_peak.max(install_peak));
        exact.decode_nal(pps).unwrap();
        assert_eq!(exact.inner.inner.inner.decoder.pps_table.len(), 1);
    }

    #[test]
    fn bounded_progressive_idr_adds_parameter_sets_and_reader_to_the_first_picture_charge() {
        let nals = parse_annex_b(MULTISLICE_IDR);
        let first = nals
            .iter()
            .position(|nal| nal.nal_unit_type == NalUnitType::SliceIdr)
            .unwrap();
        let headers = &nals[..first];
        let parameters: usize = headers
            .iter()
            .map(|nal| match nal.nal_unit_type {
                NalUnitType::Sps => {
                    let sps = crate::sps::parse_sps(&nal.rbsp).unwrap();
                    core::mem::size_of::<crate::sps::Sps>()
                        + sps.offset_for_ref_frame.len() * core::mem::size_of::<i32>()
                }
                NalUnitType::Pps => core::mem::size_of::<crate::pps::Pps>(),
                _ => 0,
            })
            .sum();
        assert!(headers
            .iter()
            .any(|nal| nal.nal_unit_type == NalUnitType::Sps));
        assert!(headers
            .iter()
            .any(|nal| nal.nal_unit_type == NalUnitType::Pps));

        let mut picture_only = super::super::PictureLimitedDecoder::new(128, 0);
        for nal in headers {
            assert!(picture_only.decode_nal(nal).unwrap().is_none());
        }
        let Err(super::super::PictureLimitedDecodeError::PictureStorage(picture_charge)) =
            picture_only.decode_nal(&nals[first])
        else {
            panic!("the ordinary first slice must need picture storage");
        };
        let reader = padded_reader_bytes(&nals[first]);
        let required = parameters + picture_charge.required.unwrap() + reader;
        let capped = |limit| {
            let mut decoder = ProgressiveIdrDecoder::new(
                128,
                limit,
                nals.len(),
                nals.iter().map(|nal| nal.rbsp.len()).sum(),
            );
            for nal in headers {
                decoder.decode_nal(nal).unwrap();
            }
            decoder
        };

        let reader_peak = parameters + reader;
        let mut header_short = capped(reader_peak - 1);
        let header_refusal = super::super::PictureStorageLimitExceeded {
            required: Some(reader_peak),
            limit: reader_peak - 1,
        };
        assert_eq!(
            storage_refusal(header_short.decode_nal(&nals[first])),
            Some(header_refusal)
        );
        assert!(header_short.picture.is_none());
        assert_eq!(storage_refusal(header_short.flush()), Some(header_refusal));

        let mut one_short = capped(required - 1);
        let refusal = super::super::PictureStorageLimitExceeded {
            required: Some(required),
            limit: required - 1,
        };
        assert_eq!(
            storage_refusal(one_short.decode_nal(&nals[first])),
            Some(refusal)
        );
        assert!(one_short.inner.inner.inner.decoder.pending.is_none());
        assert_eq!(storage_refusal(one_short.flush()), Some(refusal));

        let mut exact = capped(required);
        exact.decode_nal(&nals[first]).unwrap();
        assert!(exact.inner.inner.inner.decoder.pending.is_some());
    }

    #[test]
    fn bounded_progressive_idr_charges_reader_with_continuation_metadata_growth() {
        let nals = parse_annex_b(MULTISLICE_IDR);
        let slices: Vec<_> = nals
            .iter()
            .enumerate()
            .filter(|(_, nal)| nal.nal_unit_type == NalUnitType::SliceIdr)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(slices.len(), 4);
        let next = slices[1];
        // Narrow the test's private limit after the first slice to measure the
        // continuation checkpoint independently of the first-slice peak.
        let prepared = || {
            let mut decoder = decoder_for(&nals);
            for nal in &nals[..next] {
                decoder.decode_nal(nal).unwrap();
            }
            decoder
        };
        let mut exact = prepared();
        let state = &mut exact.inner.inner.inner;
        assert_eq!(
            state
                .decoder
                .pending
                .as_ref()
                .unwrap()
                .slice_deblock
                .capacity(),
            1
        );
        let storage = state.budget.picture_storage.as_mut().unwrap();
        let required = state.decoder.live_picture_storage().unwrap()
            + storage.parameter_set_bytes.unwrap()
            + 2 * core::mem::size_of::<crate::deblock::SliceDeblock>()
            + padded_reader_bytes(&nals[next]);
        storage.limit = required;
        exact.decode_nal(&nals[next]).unwrap();
        exact
            .inner
            .inner
            .inner
            .budget
            .picture_storage
            .as_mut()
            .unwrap()
            .limit = 256 * 1024;
        for nal in &nals[next + 1..] {
            exact.decode_nal(nal).unwrap();
        }
        let mut legacy = Decoder::new();
        for nal in &nals {
            assert!(legacy.decode_nal(nal).unwrap().is_none());
        }
        let accepted = exact.flush().unwrap().expect("bounded picture");
        let baseline = legacy.flush().expect("legacy picture");
        assert!(accepted.y == baseline.y && accepted.u == baseline.u && accepted.v == baseline.v);

        let mut short = prepared();
        short
            .inner
            .inner
            .inner
            .budget
            .picture_storage
            .as_mut()
            .unwrap()
            .limit = required - 1;
        let refusal = super::super::PictureStorageLimitExceeded {
            required: Some(required),
            limit: required - 1,
        };
        assert_eq!(
            storage_refusal(short.decode_nal(&nals[next])),
            Some(refusal)
        );
        assert_eq!(storage_refusal(short.flush()), Some(refusal));
    }

    fn storage_refusal<T>(
        result: Result<T, ProgressiveIdrDecodeError>,
    ) -> Option<super::super::PictureStorageLimitExceeded> {
        match result {
            Err(ProgressiveIdrDecodeError::Decode(InputLimitedDecodeError::Decode(
                super::super::PictureLimitedDecodeError::PictureStorage(refusal),
            ))) => Some(refusal),
            _ => None,
        }
    }

    #[test]
    fn bounded_progressive_idr_refuses_a_normal_non_idr_before_publication() {
        let nals = parse_annex_b(PROGRESSIVE_P_STREAM);
        let first_inter = nals
            .iter()
            .position(|nal| nal.nal_unit_type == NalUnitType::Slice)
            .expect("a stock non-IDR slice");
        let mut bounded = decoder_for(&nals);
        let mut legacy = Decoder::new();
        for nal in &nals[..first_inter] {
            bounded.decode_nal(nal).unwrap();
            assert!(legacy.decode_nal(nal).unwrap().is_none());
        }
        assert!(bounded.picture.is_some());
        assert!(bounded.inner.inner.inner.decoder.pending.is_some());
        assert!(
            legacy.decode_nal(&nals[first_inter]).unwrap().is_some(),
            "the legacy call publishes its prior picture"
        );
        assert!(matches!(
            bounded.decode_nal(&nals[first_inter]),
            Err(ProgressiveIdrDecodeError::Mode(
                ProgressiveIdrModeError::NonIdrSlice
            ))
        ));
        assert!(
            bounded.inner.inner.inner.decoder.pending.is_some(),
            "mode refusal must precede finalization"
        );
        assert!(matches!(
            bounded.flush(),
            Err(ProgressiveIdrDecodeError::Mode(
                ProgressiveIdrModeError::NonIdrSlice
            ))
        ));
    }

    #[test]
    fn bounded_progressive_idr_refuses_a_second_ordinary_picture_start() {
        let nals = parse_annex_b(MULTISLICE_IDR);
        let first = nals
            .iter()
            .find(|nal| nal.nal_unit_type == NalUnitType::SliceIdr)
            .unwrap();
        let mut bounded = ProgressiveIdrDecoder::new(
            128,
            256 * 1024,
            nals.len() + 1,
            nals.iter().map(|nal| nal.rbsp.len()).sum::<usize>() + first.rbsp.len(),
        );
        for nal in &nals {
            bounded.decode_nal(nal).unwrap();
        }
        assert!(matches!(
            bounded.decode_nal(first),
            Err(ProgressiveIdrDecodeError::Mode(
                ProgressiveIdrModeError::AdditionalPicture
            ))
        ));
        assert!(matches!(
            bounded.flush(),
            Err(ProgressiveIdrDecodeError::Mode(
                ProgressiveIdrModeError::AdditionalPicture
            ))
        ));
    }
}
