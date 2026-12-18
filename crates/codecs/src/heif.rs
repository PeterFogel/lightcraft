//! HEIF / HEIC (the iPhone and Mac photo format), read-only.
//!
//! Decoding lives in the optional `craft-heif` crate (heic-rs, a pure-Rust HEVC
//! still-picture decoder, plus a libheif-matching colour conversion), enabled by this crate's
//! `heif` feature — off by default because HEVC is patent-encumbered and whether a build carries
//! an HEVC decoder is the distributor's call (the same policy as the sibling PhotoCraft). Without
//! the feature, HEIF files are still detected and opening one is an [`Error::Unsupported`] error
//! saying so, never a panic.
//!
//! HEIF records orientation in the container (`irot`/`imir`, plus a `clap` crop), not in EXIF,
//! so the decoder applies them and `orientation` is reported as 1: the EXIF Orientation tag only
//! mirrors what the container says, and applying it as well would turn the photo twice.
//! The samples come back as 16-bit RGB in the container's own primaries, with its ICC profile
//! (iPhones: Display P3) or, without one, its `nclx` / VUI colour description; like every decoder
//! here, the colour interpretation happens in [`crate::convert::finish`].

#[cfg(feature = "heif")]
use crate::convert::{Buf, Meta, Model, Raw, finish};
use crate::{DecodeOptions, Decoded, Error, Format, Result};

const F: Format = Format::Heif;

/// The reason given when this build has no HEIF decoder.
#[cfg(not(feature = "heif"))]
pub(crate) const NOT_IN_BUILD: &str = "HEIC/HEIF support isn't included in this build of LightCraft";

#[cfg(not(feature = "heif"))]
pub(crate) fn decode(_bytes: &[u8], _opts: &DecodeOptions) -> Result<Decoded> {
    Err(Error::Unsupported(F, NOT_IN_BUILD))
}

#[cfg(not(feature = "heif"))]
pub(crate) fn header(_bytes: &[u8]) -> Result<(u32, u32, u16)> {
    Err(Error::Unsupported(F, NOT_IN_BUILD))
}

#[cfg(feature = "heif")]
fn err(e: craft_heif::Error) -> Error {
    match e {
        craft_heif::Error::Unsupported(why) => Error::Unsupported(F, why),
        craft_heif::Error::Limit(m) | craft_heif::Error::Malformed(m) => Error::Malformed(F, m),
    }
}

/// The displayed size (container transforms applied, so orientation 1), from the container
/// alone: no picture is decoded.
#[cfg(feature = "heif")]
pub(crate) fn header(bytes: &[u8]) -> Result<(u32, u32, u16)> {
    let info = craft_heif::probe(bytes).map_err(err)?;
    Ok((info.width, info.height, 1))
}

#[cfg(feature = "heif")]
pub(crate) fn decode(bytes: &[u8], opts: &DecodeOptions) -> Result<Decoded> {
    // The container alone: the declared size is checked before any pixel is decoded.
    let info = craft_heif::probe(bytes).map_err(err)?;
    if (info.width as u64).saturating_mul(info.height as u64) > opts.max_pixels {
        return Err(Error::TooLarge(info.width as u64, info.height as u64));
    }
    let options = craft_heif::Options { max_pixels: opts.max_pixels, apply_transforms: true, ..Default::default() };
    // A small decode (a thumbnail or a cataloguing probe) uses the file's own thumbnail image when
    // it is at least as large as asked: iPhones store one of 320 × 240, and decoding it is a
    // hundredth of the work of the 12 MP photo.
    let thumb = match opts.max_size {
        Some((mw, mh)) if mw > 0 && mh > 0 && mw.max(mh) < info.width.max(info.height) => {
            craft_heif::decode_thumbnail(bytes, mw.max(mh), &options).ok().flatten().filter(|t| {
                // Only a thumbnail of the same picture: same orientation and aspect within 1 %.
                let aspect = |w: u32, h: u32| w as f64 / h.max(1) as f64;
                (aspect(t.width, t.height) / aspect(info.width, info.height) - 1.0).abs() < 0.01
            })
        }
        _ => None,
    };
    let mut decoded = match thumb {
        Some(t) => t,
        None => match craft_heif::decode(bytes, &options).map_err(err) {
            Ok(d) => d,
            // 4:2:2 HEIF (Fujifilm, Canon and Sony `.HIF`) heic-rs can't decode yet: on macOS the
            // system's own decoder reads it (see [`system`]).
            Err(Error::Unsupported(_, why)) if system::available() => {
                return system::decode_with(std::path::Path::new(system::SIPS), bytes, opts).map_err(|e| match e {
                    Error::Unsupported(..) | Error::Malformed(..) => Error::Unsupported(F, why),
                    other => other,
                });
            }
            Err(e) => return Err(e),
        },
    };
    let raw = Raw {
        width: decoded.width as usize,
        height: decoded.height as usize,
        model: Model::Rgb,
        alpha: decoded.has_alpha,
        premultiplied: false,
        buf: Buf::U16(std::mem::take(&mut decoded.data)),
        bit_depth: decoded.bit_depth,
    };
    let c = decoded.colour;
    let meta = Meta {
        icc: decoded.icc,
        exif: decoded.exif,
        xmp: decoded.xmp,
        orientation: Some(1),
        // Used when there is no (usable) ICC profile.
        hint: crate::space::SourceSpace::from_cicp(c.primaries, c.transfer),
        ..Default::default()
    };
    finish(F, raw, meta, (info.width, info.height), opts)
}

/// The system's HEIF decoder, for the 4:2:2 HEIF heic-rs can't decode yet (the `.HIF` files
/// Fujifilm, Canon and Sony cameras write). macOS reads them with ImageIO, the decoder Photos and
/// Preview use: `/usr/bin/sips` (part of every macOS) converts the file to a 16-bit TIFF, and that
/// is decoded like any other TIFF. The picture comes back upright (orientation 1), as the
/// built-in HEIF path returns it. Elsewhere (Linux, Windows, the web) there is no fallback, and
/// such a file stays an [`Error::Unsupported`] that names the 4:2:2 limit.
#[cfg(feature = "heif")]
pub(crate) mod system {
    use crate::{DecodeOptions, Decoded, Error, Format, Result};
    use std::path::Path;

    /// Where macOS keeps `sips`.
    pub(crate) const SIPS: &str = "/usr/bin/sips";

    /// Whether this machine has the system decoder (macOS with `sips`).
    pub(crate) fn available() -> bool {
        cfg!(target_os = "macos") && Path::new(SIPS).is_file()
    }

    /// Decode `bytes` (a HEIF) with `program`, which is given sips' arguments
    /// (`-s format tiff [-Z EDGE] IN --out OUT`).
    pub(crate) fn decode_with(program: &Path, bytes: &[u8], opts: &DecodeOptions) -> Result<Decoded> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let stem = std::env::temp_dir().join(format!("lightcraft-heif-{}-{n}", std::process::id()));
        let input = stem.with_extension("heic");
        let output = stem.with_extension("tiff");
        let result = (|| {
            std::fs::write(&input, bytes).map_err(|e| Error::Malformed(Format::Heif, format!("writing a temporary file: {e}")))?;
            let mut cmd = std::process::Command::new(program);
            cmd.args(["-s", "format", "tiff"]);
            // A thumbnail or a preview asks for a small picture: let the system scale it, which
            // is far quicker than writing the whole 40-megapixel picture out.
            if let Some((w, h)) = opts.max_size.filter(|&(w, h)| w > 0 && h > 0) {
                cmd.arg("-Z").arg(w.max(h).to_string());
            }
            cmd.arg(&input).arg("--out").arg(&output);
            let out = cmd.output().map_err(|e| Error::Malformed(Format::Heif, format!("the system HEIF decoder didn't run: {e}")))?;
            if !out.status.success() {
                let why = String::from_utf8_lossy(&out.stderr).trim().to_string();
                return Err(Error::Malformed(Format::Heif, format!("the system HEIF decoder failed: {why}")));
            }
            let tiff = std::fs::read(&output).map_err(|e| Error::Malformed(Format::Heif, format!("the system HEIF decoder wrote nothing: {e}")))?;
            let mut d = crate::decode_unguarded(&tiff, Format::Tiff, opts)?;
            upright(&mut d);
            d.format = Format::Heif;
            Ok(d)
        })();
        let _ = std::fs::remove_file(&input);
        let _ = std::fs::remove_file(&output);
        result
    }

    /// Turn the picture to its displayed orientation, so it matches the built-in HEIF path
    /// (orientation 1, the container's rotation applied).
    fn upright(d: &mut Decoded) {
        let o = lightcraft_geom::Orientation::from_exif(d.orientation);
        if o != lightcraft_geom::Orientation::Normal {
            d.image = d.image.oriented(o);
            d.alpha = d.alpha.take().map(|a| a.oriented(o));
            d.width = d.image.width as u32;
            d.height = d.image.height as u32;
            if o.to_parts().1 % 2 == 1 {
                std::mem::swap(&mut d.source_width, &mut d.source_height);
            }
        }
        d.orientation = 1;
    }
}

#[cfg(test)]
mod tests {
    use crate::{Format, sniff};

    /// The container header both builds recognise, whatever the feature says.
    const HEIC_HEADER: &[u8] = b"\0\0\0\x18ftypheic\0\0\0\0mif1heic";

    #[test]
    fn heif_is_always_recognised() {
        assert_eq!(sniff(HEIC_HEADER), Some(Format::Heif));
    }

    #[test]
    fn can_decode_follows_the_feature() {
        assert_eq!(Format::Heif.can_decode(), cfg!(feature = "heif"));
    }

    #[cfg(not(feature = "heif"))]
    #[test]
    fn without_the_feature_heif_is_a_clear_unsupported_error() {
        let r = crate::decode(HEIC_HEADER, crate::DecodeOptions::default());
        assert!(matches!(&r, Err(crate::Error::Unsupported(Format::Heif, why)) if why.contains("isn't included in this build")), "{r:?}");
        let h = crate::read_header(HEIC_HEADER);
        assert!(matches!(&h, Err(crate::Error::Unsupported(Format::Heif, why)) if why.contains("isn't included in this build")), "{h:?}");
    }

    /// Found by PhotoCraft's `decode_heif` fuzz target: a malformed box makes heic-rs 0.1.1 slice
    /// out of range (`boxes.rs:130`). It must be an error, not a crash.
    #[cfg(feature = "heif")]
    const HEIC_RS_BOX_PANIC: [u8; 72] = [
        0x00, 0x00, 0x00, 0x24, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63, 0x00, 0x00, 0x00, 0x00, 0x6d, 0x69, 0x66, 0x31, 0x4d, 0x69, 0x50,
        0x72, 0x6d, 0x69, 0x61, 0x66, 0x4d, 0x69, 0x48, 0x42, 0x72, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6d, 0x65, 0x74, 0x61, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x75, 0x75, 0x69, 0x64, 0x00, 0x00, 0x00, 0x00, 0x03, 0x08, 0x08, 0x08, 0x00, 0x03, 0x01, 0x03, 0x70,
        0x00, 0xa8, 0x00,
    ];

    #[cfg(feature = "heif")]
    #[test]
    fn a_heic_rs_panic_is_a_malformed_error() {
        let r = crate::decode(&HEIC_RS_BOX_PANIC, crate::DecodeOptions::default());
        assert!(matches!(&r, Err(crate::Error::Malformed(Format::Heif, _))), "{r:?}");
        assert!(crate::read_header(&HEIC_RS_BOX_PANIC).is_err());
    }

    #[cfg(feature = "heif")]
    #[test]
    fn an_image_sequence_is_unsupported() {
        // An ftyp with no meta box: a video track, not a still.
        let r = crate::decode(b"\0\0\0\x18ftypmsf1\0\0\0\0msf1hevc", crate::DecodeOptions::default());
        assert!(matches!(&r, Err(crate::Error::Unsupported(Format::Heif, why)) if why.contains("sequence")), "{r:?}");
    }
    /// A little-endian 16-bit RGB TIFF, `w × h`, with the given EXIF orientation: what sips writes.
    #[cfg(all(unix, feature = "heif"))]
    fn tiff16(w: u16, h: u16, orientation: u16) -> Vec<u8> {
        let pixels: Vec<u8> = (0..u32::from(w) * u32::from(h) * 3).flat_map(|i| ((i * 997) as u16).to_le_bytes()).collect();
        let entries: [(u16, u16, u32, u32); 10] = [
            (256, 3, 1, u32::from(w)),
            (257, 3, 1, u32::from(h)),
            (258, 3, 3, 0), // BitsPerSample: an offset, filled in below
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, 0), // StripOffsets: filled in below
            (274, 3, 1, u32::from(orientation)),
            (277, 3, 1, 3),
            (278, 3, 1, u32::from(h)),
            (279, 4, 1, pixels.len() as u32),
        ];
        let ifd_len = 2 + entries.len() * 12 + 4;
        let bits_at = 8 + ifd_len as u32;
        let pixels_at = bits_at + 6;
        let mut t = b"II*\0\x08\0\0\0".to_vec();
        t.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, kind, count, value) in entries {
            let value = match tag {
                258 => bits_at,
                273 => pixels_at,
                _ => value,
            };
            t.extend_from_slice(&tag.to_le_bytes());
            t.extend_from_slice(&kind.to_le_bytes());
            t.extend_from_slice(&count.to_le_bytes());
            if kind == 3 && count == 1 {
                t.extend_from_slice(&(value as u16).to_le_bytes());
                t.extend_from_slice(&[0, 0]);
            } else {
                t.extend_from_slice(&value.to_le_bytes());
            }
        }
        t.extend_from_slice(&[0; 4]);
        for _ in 0..3 {
            t.extend_from_slice(&16u16.to_le_bytes());
        }
        t.extend_from_slice(&pixels);
        t
    }

    /// The 4:2:2 HEIF heic-rs can't decode (Fujifilm `.HIF`) goes to the system decoder: what it
    /// writes comes back upright, as a HEIF, scaled by the system when a small picture is asked
    /// for; a failing decoder is an error; the temporary files are gone either way. (A stand-in
    /// script plays `sips`, so this runs on every platform.)
    #[cfg(all(unix, feature = "heif"))]
    #[test]
    fn the_system_decoder_reads_what_heic_rs_cannot() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("lc-heif-fake-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = |name: &str, body: &str| {
            let p = dir.join(name);
            std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
            p
        };
        // A portrait shot as the camera stores it: landscape pixels, orientation 6 (turn right).
        let stored = dir.join("stored.tiff");
        std::fs::write(&stored, tiff16(6, 4, 6)).unwrap();
        let args = dir.join("args");
        // sips' arguments: -s format tiff [-Z EDGE] IN --out OUT; the output follows `--out`.
        let ok =
            script("ok", &format!("echo \"$@\" > '{}'; while [ \"$1\" != --out ]; do shift; done; cp '{}' \"$2\"", args.display(), stored.display()));
        let fail = script("fail", "echo 'Error: unable to read' >&2; exit 13");

        let d = super::system::decode_with(&ok, b"heif", &crate::DecodeOptions::default()).unwrap();
        assert_eq!(d.format, Format::Heif);
        assert_eq!(d.orientation, 1, "returned upright, like the built-in HEIF path");
        assert!(d.height > d.width, "the portrait is turned upright: {}x{}", d.width, d.height);
        assert!(d.source_height > d.source_width);
        assert_eq!(d.bit_depth, 16, "the system's 16-bit samples are kept");
        assert!(!std::fs::read_to_string(&args).unwrap().contains("-Z"), "a full decode isn't scaled");

        let _ = super::system::decode_with(&ok, b"heif", &crate::DecodeOptions::fit(256, 256)).unwrap();
        assert!(std::fs::read_to_string(&args).unwrap().contains("-Z 256"), "a thumbnail is scaled by the system");

        let why = super::system::decode_with(&fail, b"heif", &crate::DecodeOptions::default()).unwrap_err();
        assert!(why.to_string().contains("unable to read"), "{why}");
        let left: Vec<_> = std::fs::read_dir(std::env::temp_dir())
            .unwrap()
            .flatten()
            .filter(|f| f.file_name().to_string_lossy().starts_with(&format!("lightcraft-heif-{}-", std::process::id())))
            .collect();
        assert!(left.is_empty(), "temporary files left: {left:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
