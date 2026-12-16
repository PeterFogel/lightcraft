//! Whether a Fujifilm JPEG was made from a raw after the shot (the camera's RAW conversion, or a
//! tethered conversion): its maker note's image generation (tag `0x1436`) is 1 then, 0 for a JPEG
//! written when the photo was taken. Such a JPEG often keeps the raw's file name, but it is a
//! photo of its own, not the camera JPEG of a RAW+JPEG pair.

use craft_tiff::Tiff;
use craft_tiff::makernote::{MakerNoteKind, parse_makernote};
use std::io::Read;
use std::path::Path;

/// Maker note tag: 0 = original image, 1 = re-developed from raw.
const IMAGE_GENERATION: u16 = 0x1436;

/// A JPEG's EXIF fits in its first APP1 segment (at most 64 KiB) after the few bytes before it.
const HEAD: u64 = 72 * 1024;

/// Whether the JPEG at `path` says it was made from a raw after the shot. `false` when the file
/// can't be read or holds no Fujifilm maker note.
pub fn redeveloped_from_raw(path: &Path) -> bool {
    let mut head = Vec::new();
    let read = std::fs::File::open(path).and_then(|f| f.take(HEAD).read_to_end(&mut head));
    read.is_ok() && redeveloped_from_raw_bytes(&head)
}

/// [`redeveloped_from_raw`] on a JPEG's bytes (its start is enough).
pub fn redeveloped_from_raw_bytes(bytes: &[u8]) -> bool {
    image_generation(bytes) == Some(1)
}

fn image_generation(bytes: &[u8]) -> Option<u16> {
    let exif = craft_metadata::embedded(bytes).exif?;
    let tiff_bytes = craft_metadata::strip_exif_header(&exif);
    let tiff = Tiff::parse(tiff_bytes).ok()?;
    let ifd0 = tiff.ifds.first()?;
    let entry = ifd0.exif.as_ref()?.get(0x927c)?;
    let make = ifd0.string(0x010f).unwrap_or_default();
    let note = parse_makernote(tiff_bytes, entry.offset, entry.count() as u64, tiff.order, &make)?;
    if note.kind != MakerNoteKind::Fujifilm {
        return None;
    }
    note.ifd.u16(IMAGE_GENERATION)
}

/// A little-endian IFD entry with a SHORT value held inline.
fn short(tag: u16, v: u16) -> [u8; 12] {
    let mut e = [0u8; 12];
    e[0..2].copy_from_slice(&tag.to_le_bytes());
    e[2..4].copy_from_slice(&3u16.to_le_bytes());
    e[4..8].copy_from_slice(&1u32.to_le_bytes());
    e[8..10].copy_from_slice(&v.to_le_bytes());
    e
}

/// A Fujifilm maker note ("FUJIFILM", offset 12, IFD relative to the note).
fn fuji_note(generation: u16) -> Vec<u8> {
    let mut n = b"FUJIFILM".to_vec();
    n.extend_from_slice(&12u32.to_le_bytes());
    n.extend_from_slice(&2u16.to_le_bytes());
    n.extend_from_slice(&short(0x1401, 0x700));
    n.extend_from_slice(&short(IMAGE_GENERATION, generation));
    n.extend_from_slice(&0u32.to_le_bytes());
    n
}

/// An APP1 Exif segment (marker included) with Make = FUJIFILM and a Fujifilm maker note whose
/// image generation is `generation`: for tests that need a camera JPEG or one made from the raw
/// (insert it after a JPEG's SOI).
#[doc(hidden)]
pub fn exif_app1_for_tests(generation: u16) -> Vec<u8> {
    let note = fuji_note(generation);
    let note = note.as_slice();
    // TIFF: header, IFD0 (Make, ExifIFD pointer), Exif IFD (MakerNote), data
    let make = b"FUJIFILM\0";
    let ifd0 = 8u32;
    let exif_ifd = ifd0 + 2 + 2 * 12 + 4;
    let make_at = exif_ifd + 2 + 12 + 4;
    let note_at = make_at + make.len() as u32;
    let mut t = b"II*\0".to_vec();
    t.extend_from_slice(&ifd0.to_le_bytes());
    t.extend_from_slice(&2u16.to_le_bytes());
    let mut e = [0u8; 12];
    e[0..2].copy_from_slice(&0x010fu16.to_le_bytes());
    e[2..4].copy_from_slice(&2u16.to_le_bytes());
    e[4..8].copy_from_slice(&(make.len() as u32).to_le_bytes());
    e[8..12].copy_from_slice(&make_at.to_le_bytes());
    t.extend_from_slice(&e);
    let mut e = [0u8; 12];
    e[0..2].copy_from_slice(&0x8769u16.to_le_bytes());
    e[2..4].copy_from_slice(&4u16.to_le_bytes());
    e[4..8].copy_from_slice(&1u32.to_le_bytes());
    e[8..12].copy_from_slice(&exif_ifd.to_le_bytes());
    t.extend_from_slice(&e);
    t.extend_from_slice(&0u32.to_le_bytes());
    t.extend_from_slice(&1u16.to_le_bytes());
    let mut e = [0u8; 12];
    e[0..2].copy_from_slice(&0x927cu16.to_le_bytes());
    e[2..4].copy_from_slice(&7u16.to_le_bytes());
    e[4..8].copy_from_slice(&(note.len() as u32).to_le_bytes());
    e[8..12].copy_from_slice(&note_at.to_le_bytes());
    t.extend_from_slice(&e);
    t.extend_from_slice(&0u32.to_le_bytes());
    t.extend_from_slice(make);
    t.extend_from_slice(note);
    let mut app1 = b"Exif\0\0".to_vec();
    app1.extend_from_slice(&t);
    let mut j = vec![0xff, 0xe1];
    j.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
    j.extend_from_slice(&app1);
    j
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jpeg(note_generation: u16) -> Vec<u8> {
        let mut j = vec![0xff, 0xd8];
        j.extend_from_slice(&exif_app1_for_tests(note_generation));
        j.extend_from_slice(&[0xff, 0xd9]);
        j
    }

    #[test]
    fn a_jpeg_made_from_the_raw_is_told_from_the_one_taken_with_it() {
        assert_eq!(image_generation(&jpeg(0)), Some(0), "the test JPEG is read");
        assert!(!redeveloped_from_raw_bytes(&jpeg(0)));
        assert!(redeveloped_from_raw_bytes(&jpeg(1)));
        assert!(!redeveloped_from_raw_bytes(b"not a jpeg"));
    }
}
