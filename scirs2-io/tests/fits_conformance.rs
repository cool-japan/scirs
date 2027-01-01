//! FITS reader and writer compared with astropy (see `tests/data/fits/README.md`),
//! and their behaviour for damaged files.

use scirs2_core::ndarray::Array2;
use scirs2_io::formats::astronomical::{
    CardValue, FitsDataType, FitsFile, FitsHeader, FitsNumeric, FitsTableReader, FitsWriter,
    HDUType, HeaderCard, VOTableValue, WCSTransform,
};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const BLOCK: usize = 2880;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/fits")
        .join(name)
}

fn gunzip(name: &str) -> Vec<u8> {
    let compressed = std::fs::read(fixture(name)).expect("fixture");
    oxiarc_deflate::gzip_decompress(&compressed).expect("gzip")
}

fn expected() -> Value {
    serde_json::from_slice(&gunzip("expected.json.gz")).expect("json")
}

fn open(name: &str) -> FitsFile {
    FitsFile::open(fixture(name)).expect("valid FITS file")
}

/// An opened temporary file, which has to outlive the reading of its data
struct TemporaryFits {
    fits: FitsFile,
    _file: tempfile::NamedTempFile,
}

impl std::ops::Deref for TemporaryFits {
    type Target = FitsFile;

    fn deref(&self) -> &FitsFile {
        &self.fits
    }
}

/// Write `content` to a temporary file and open it
fn open_bytes(content: &[u8]) -> scirs2_io::error::Result<TemporaryFits> {
    let file = tempfile::NamedTempFile::new().expect("temporary file");
    std::fs::write(file.path(), content).expect("write");
    FitsFile::open(file.path()).map(|fits| TemporaryFits { fits, _file: file })
}

fn array(value: &Value) -> &Vec<Value> {
    value.as_array().expect("array")
}

fn number(value: &Value) -> f64 {
    match value {
        Value::String(text) => text
            .strip_prefix("f:")
            .and_then(|text| text.parse().ok())
            .expect("float"),
        Value::Null => f64::NAN,
        other => other.as_f64().expect("number"),
    }
}

fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

/// Compare an `[x, y]` image with the `[y][x]` lists of astropy
fn assert_image(image: &Array2<f64>, expected: &Value, name: &str) {
    let rows = array(expected);
    assert_eq!(image.dim(), (array(&rows[0]).len(), rows.len()), "{name}");
    for (y, row) in rows.iter().enumerate() {
        for (x, value) in array(row).iter().enumerate() {
            let (actual, value) = (image[[x, y]], number(value));
            assert!(
                same(actual, value),
                "{name} [{x}, {y}]: {actual} instead of {value}"
            );
        }
    }
}

// --- images -----------------------------------------------------------------

#[test]
fn images_of_every_bitpix_match_astropy() {
    let fits = open("images.fits.gz");
    let expected = expected();
    let images = array(&expected["images"]);
    assert_eq!(fits.hdu_count(), images.len());
    assert!(fits.read_image::<f64>().is_err(), "primary HDU has no data");
    assert_eq!(fits.gethdu(0).expect("HDU").data_size, 0);

    for (index, image) in images.iter().enumerate().skip(1) {
        let actual: Array2<f64> = fits.readhdu_image(index).expect("image");
        assert_image(&actual, image, &format!("HDU {index}"));
        let single: Array2<f32> = fits.readhdu_image(index).expect("image");
        for (single, double) in single.iter().zip(&actual) {
            let tolerance = f64::from(f32::EPSILON) * double.abs();
            assert!(
                (single.is_nan() && double.is_nan())
                    || (f64::from(*single) - double).abs() <= tolerance
            );
        }
    }
}

#[test]
fn integer_images_are_read_exactly() {
    fn check<T: FitsNumeric + Into<i128>>(fits: &FitsFile, expected: &Value, index: usize) {
        let image: Array2<T> = fits.readhdu_image(index).expect("image");
        for ((x, y), value) in image.indexed_iter() {
            let expected: i128 = expected["images"][index][y][x]
                .to_string()
                .parse()
                .expect("integer");
            assert_eq!(value.clone().into(), expected);
        }
    }
    let (fits, expected) = (open("images.fits.gz"), expected());
    check::<u8>(&fits, &expected, 1);
    check::<i16>(&fits, &expected, 2);
    check::<i32>(&fits, &expected, 3);
    check::<i64>(&fits, &expected, 4);
    check::<u16>(&fits, &expected, 5);
    check::<u32>(&fits, &expected, 6);
    check::<i16>(&fits, &expected, 8);

    // Nothing is truncated or wrapped silently.
    assert!(fits.readhdu_image::<u8>(2).is_err());
    assert!(fits.readhdu_image::<i64>(7).is_err());
    assert!(fits.readhdu_image::<i32>(9).is_err(), "NaN and fractions");
    assert!(fits.readhdu_image::<i32>(12).is_err(), "blank pixels");
}

#[test]
fn trailing_axes_of_length_one_are_ignored() {
    let fits = open("images.fits.gz");
    assert_eq!(fits.image_dimensions(11).expect("axes"), [5, 4, 1, 1]);
    let image: Array2<f32> = fits.readhdu_image(11).expect("image");
    assert_eq!(image.dim(), (5, 4));
    assert_eq!(image[[3, 2]], 13.0);
}

#[test]
fn uncompressed_file_with_heap_offset() {
    let fits = open("plain.fits");
    let image: Array2<i16> = fits.read_image().expect("image");
    assert_eq!(
        image,
        Array2::from_shape_fn((4, 3), |(x, y)| (4 * y + x) as i16)
    );

    let hdu = fits.gethdu(1).expect("HDU");
    assert_eq!(hdu.hdu_type, HDUType::BinaryTable);
    assert_eq!(hdu.data_size, 48);
    let reader = FitsTableReader::new(hdu.clone()).expect("table");
    let integers = |values: &[i64]| {
        VOTableValue::Array(values.iter().map(|&v| VOTableValue::Integer(v)).collect())
    };
    assert_eq!(
        reader.read_column("V").expect("column"),
        [integers(&[10, 20]), integers(&[30])]
    );
}

// --- headers ----------------------------------------------------------------

#[test]
fn header_values_match_astropy() {
    let fits = open("headers.fits.gz");
    let header = fits.primaryheader();
    for (keyword, value) in expected()["headers"].as_object().expect("object") {
        match value {
            Value::Bool(b) => assert_eq!(header.get_bool(keyword).expect("bool"), *b),
            Value::String(s) if !s.starts_with("f:") => {
                assert_eq!(&header.get_string(keyword).expect("string"), s)
            }
            other => {
                assert_eq!(header.get_f64(keyword).expect("number"), number(other));
                if other.is_i64() {
                    assert_eq!(header.get_i64(keyword).ok(), other.as_i64(), "{keyword}");
                }
            }
        }
    }
    assert!(header.has_keyword("HIERARCH ESO DET DIT"));
    assert_eq!(
        header.get_card("CPLX").expect("card").value,
        CardValue::Complex(1.5, -2.0)
    );
    assert_eq!(
        header.get_card("UNDEF").expect("card").value,
        CardValue::None
    );
    let comment = |keyword| header.get_card(keyword).and_then(|c| c.comment.clone());
    assert_eq!(comment("SLASH").as_deref(), Some("comment / with slash"));
    assert_eq!(comment("LONGSTR").as_deref(), Some("long"));
    assert_eq!(comment("HISTORY").as_deref(), Some("processed = yes / no"));
}

#[test]
fn headers_that_fill_a_block_exactly() {
    let fits = open("headers.fits.gz");
    let expected = expected();
    assert_eq!(fits.hdu_count(), 3);
    let offsets: Vec<u64> = (0..3)
        .map(|i| fits.gethdu(i).expect("HDU").data_offset)
        .collect();
    assert_eq!(offsets[1] - offsets[0], 2 * BLOCK as u64, "36 cards");
    assert_eq!(offsets[2] - offsets[1], 3 * BLOCK as u64, "37 cards");
    for index in 0..3 {
        let image = fits.readhdu_image(index).expect("image");
        assert_image(&image, &expected["header_images"][index], "headers");
    }
}

// --- tables -----------------------------------------------------------------

fn assert_cell(actual: &VOTableValue, expected: &Value, name: &str) {
    match (actual, expected) {
        (VOTableValue::Array(actual), Value::Array(expected)) => {
            assert_eq!(actual.len(), expected.len(), "{name}");
            for (actual, expected) in actual.iter().zip(expected) {
                assert_cell(actual, expected, name);
            }
        }
        (VOTableValue::Null, Value::Null) => {}
        (VOTableValue::Boolean(a), Value::Bool(b)) => assert_eq!(a, b, "{name}"),
        (VOTableValue::String(a), Value::String(b)) => assert_eq!(a, b, "{name}"),
        (VOTableValue::Integer(a), Value::Number(b)) => {
            assert_eq!(a.to_string(), b.to_string(), "{name}")
        }
        (
            VOTableValue::Float(a) | VOTableValue::Double(a),
            b @ (Value::String(_) | Value::Null),
        ) => {
            assert!(same(*a, number(b)), "{name}: {a} instead of {b}")
        }
        _ => panic!("{name}: {actual:?} instead of {expected}"),
    }
}

#[test]
fn table_columns_match_astropy() {
    let fits = open("tables.fits.gz");
    let expected = expected();
    for (index, hdu_type) in [(1, HDUType::BinaryTable), (2, HDUType::AsciiTable)] {
        let hdu = fits.gethdu(index).expect("HDU");
        assert_eq!(hdu.hdu_type, hdu_type);
        let reader = FitsTableReader::new(hdu.clone()).expect("table");
        assert_eq!(reader.get_row_count().expect("rows"), 3);
        let names = reader.get_columnnames().expect("names");
        let columns = expected["tables"][index - 1].as_object().expect("object");
        assert_eq!(
            names.iter().filter(|n| *n != "NOTHING").count(),
            columns.len()
        );
        for (name, cells) in columns {
            assert!(names.contains(name));
            let actual = reader.read_column(name).expect("column");
            assert_eq!(actual.len(), 3, "{name}");
            for (actual, expected) in actual.iter().zip(array(cells)) {
                assert_cell(actual, expected, name);
            }
        }
        assert!(reader.read_column("MISSING").is_err());
    }
}

#[test]
fn column_names_ignore_case_and_empty_columns_are_empty() {
    let fits = open("tables.fits.gz");
    let reader = FitsTableReader::new(fits.gethdu(1).expect("HDU").clone()).expect("table");
    assert_eq!(
        reader.read_column("float").expect("column").len(),
        reader.read_column("FLOAT").expect("column").len()
    );
    assert_eq!(
        reader.read_column("NOTHING").expect("column"),
        vec![VOTableValue::Array(Vec::new()); 3]
    );
    assert!(FitsTableReader::new(fits.gethdu(0).expect("HDU").clone()).is_err());
}

/// Assemble an HDU from cards and data
fn hdu(cards: &[String], data: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for card in cards.iter().map(String::as_str).chain(["END"]) {
        bytes.extend(format!("{card:<80}").bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(BLOCK), b' ');
    bytes.extend(data);
    bytes.resize(bytes.len().next_multiple_of(BLOCK), 0);
    bytes
}

fn cards(list: &[(&str, &str)]) -> Vec<String> {
    list.iter()
        .map(|(keyword, value)| format!("{keyword:<8}= {value:>20}"))
        .collect()
}

fn empty_primary() -> Vec<u8> {
    hdu(
        &cards(&[("SIMPLE", "T"), ("BITPIX", "8"), ("NAXIS", "0")]),
        &[],
    )
}

#[test]
fn ascii_table_follows_fortran_rules() {
    // Blank numbers are zero, the decimal point and the exponent letter may be
    // implicit, and TNULL is compared as text.
    let rows = [
        " 12 1234  1.5+3ab  ",
        "   -9.9  1.5D-2b   ",
        "NaN  0.1    2E1cd  ",
    ]
    .concat();
    let mut content = empty_primary();
    content.extend(hdu(
        &cards(&[
            ("XTENSION", "'TABLE   '"),
            ("BITPIX", "8"),
            ("NAXIS", "2"),
            ("NAXIS1", "19"),
            ("NAXIS2", "3"),
            ("PCOUNT", "0"),
            ("GCOUNT", "1"),
            ("TFIELDS", "4"),
            ("TBCOL1", "1"),
            ("TFORM1", "'I3'"),
            ("TNULL1", "'NaN'"),
            ("TBCOL2", "4"),
            ("TFORM2", "'F5.2'"),
            ("TBCOL3", "9"),
            ("TFORM3", "'E7.1'"),
            ("TBCOL4", "16"),
            ("TFORM4", "'A4'"),
        ]),
        rows.as_bytes(),
    ));
    let fits = open_bytes(&content).expect("valid file");
    let reader = FitsTableReader::new(fits.gethdu(1).expect("HDU").clone()).expect("table");
    assert_eq!(
        reader.get_columnnames().expect("names"),
        ["col1", "col2", "col3", "col4"]
    );
    use VOTableValue::*;
    let text = |s: &str| String(s.to_string());
    assert_eq!(
        reader.read_column("col1").expect("column"),
        [Integer(12), Integer(0), Null]
    );
    assert_eq!(
        reader.read_column("col2").expect("column"),
        [Double(12.34), Double(-9.9), Double(0.1)]
    );
    assert_eq!(
        reader.read_column("col3").expect("column"),
        [Float(1500.0), Float(0.015), Float(2.0)]
    );
    assert_eq!(
        reader.read_column("col4").expect("column"),
        [text("ab"), text("b"), text("cd")]
    );
}

#[test]
fn random_groups_are_skipped() {
    // 2 groups of 1 parameter and 3 values: 2 * (1 + 3) * 2 bytes
    let mut content = hdu(
        &cards(&[
            ("SIMPLE", "T"),
            ("BITPIX", "16"),
            ("NAXIS", "2"),
            ("NAXIS1", "0"),
            ("NAXIS2", "3"),
            ("GROUPS", "T"),
            ("PCOUNT", "1"),
            ("GCOUNT", "2"),
        ]),
        &[1; 16],
    );
    content.extend(hdu(
        &cards(&[
            ("XTENSION", "'IMAGE   '"),
            ("BITPIX", "8"),
            ("NAXIS", "2"),
            ("NAXIS1", "1"),
            ("NAXIS2", "1"),
            ("PCOUNT", "3"),
            ("GCOUNT", "1"),
        ]),
        &[42, 1, 2, 3],
    ));
    let fits = open_bytes(&content).expect("valid file");
    assert_eq!(fits.gethdu(0).expect("HDU").data_size, 16);
    assert!(fits.read_image::<f32>().is_err());
    assert_eq!(fits.readhdu_image::<u8>(1).expect("image")[[0, 0]], 42);
}

// --- tile compression -------------------------------------------------------

#[test]
fn compressed_images_match_astropy() {
    let fits = open("compressed.fits.gz");
    let expected = expected();
    let images = expected["compressed"].as_object().expect("object");
    assert_eq!(fits.hdu_count(), images.len() + 1);
    for index in 1..fits.hdu_count() {
        let header = &fits.gethdu(index).expect("HDU").header;
        let name = header.get_string("EXTNAME").expect("name");
        let image = fits
            .readhdu_image(index)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_image(&image, &images[&name], &name);
        assert_eq!(
            fits.image_dimensions(index).expect("axes"),
            [image.dim().0, image.dim().1]
        );
    }
}

#[test]
fn dithering_of_a_tile_longer_than_the_random_table() {
    let fits = open("large_tile.fits.gz");
    let image: Array2<f32> = fits.readhdu_image(1).expect("image");
    assert_eq!(image.dim(), (130, 100));
    for (i, value) in array(&expected()["large_tile"]).iter().enumerate() {
        let pixel = image[[i * 61 % 130, i * 61 / 130]];
        assert_eq!(f64::from(pixel), number(value), "sample {i}");
    }
}

#[test]
fn unsupported_compression_is_an_error() {
    let fits = open("unsupported.fits.gz");
    for (index, name) in [(1, "PLIO_1"), (2, "HCOMPRESS_1")] {
        let error = fits.readhdu_image::<f32>(index).expect_err("unsupported");
        assert!(error.to_string().contains(name), "{error}");
    }
}

// --- world coordinates ------------------------------------------------------

#[test]
fn world_coordinates_match_astropy() {
    let fits = open("wcs.fits.gz");
    let expected = expected();
    let pixels = array(&expected["wcs"]["pixels"]);
    let worlds = expected["wcs"]["world"].as_object().expect("object");
    assert_eq!(fits.hdu_count(), worlds.len() + 1);
    for index in 1..fits.hdu_count() {
        let header = &fits.gethdu(index).expect("HDU").header;
        let name = header.get_string("EXTNAME").expect("name").to_lowercase();
        let wcs = WCSTransform::from_fitsheader(header).unwrap_or_else(|e| panic!("{name}: {e}"));
        for (pixel, world) in pixels.iter().zip(array(&worlds[&name])) {
            let (px, py) = (number(&pixel[0]), number(&pixel[1]));
            let (w1, w2) = (number(&world[0]), number(&world[1]));
            let (a1, a2) = wcs.pixel_to_world(px, py);
            // Every longitude is right at a pole.
            let at_pole = w2.abs() == 90.0;
            assert!(
                (at_pole || (a1 - w1).abs() < 1e-9) && (a2 - w2).abs() < 1e-9,
                "{name} ({px}, {py}): ({a1}, {a2}) instead of ({w1}, {w2})"
            );
            let (bx, by) = wcs.world_to_pixel(w1, w2);
            assert!(
                (bx - px).abs() < 1e-7 && (by - py).abs() < 1e-7,
                "{name}: ({bx}, {by}) instead of ({px}, {py})"
            );
        }
    }
}

fn wcs_header(values: &[(&str, CardValue)]) -> FitsHeader {
    let mut header = FitsHeader::new();
    for (keyword, value) in values {
        header.add_card(HeaderCard {
            keyword: keyword.to_string(),
            value: value.clone(),
            comment: None,
        });
    }
    header
}

#[test]
fn unsupported_world_coordinates_are_errors() {
    let text = |s: &str| CardValue::String(s.to_string());
    let tan = [("CTYPE1", text("RA---TAN")), ("CTYPE2", text("DEC--TAN"))];
    assert!(WCSTransform::from_fitsheader(&wcs_header(&tan)).is_ok());
    for (ctype1, ctype2) in [
        ("RA---SIN", "DEC--SIN"),
        ("RA---TAN-SIP", "DEC--TAN-SIP"),
        ("RA---TPV", "DEC--TPV"),
        ("RA---TAN", "DEC--SIN"),
        ("RA---TAN", "GLAT-TAN"),
        ("RA---TAN", ""),
        ("RA---TAN", "RA---TAN"),
        ("WAVE-LOG", "DEC"),
    ] {
        let header = wcs_header(&[("CTYPE1", text(ctype1)), ("CTYPE2", text(ctype2))]);
        assert!(
            WCSTransform::from_fitsheader(&header).is_err(),
            "{ctype1} {ctype2}"
        );
    }
    let one = CardValue::Float(1.0);
    for (keyword, value) in [
        ("PV2_1", one.clone()),
        ("A_ORDER", CardValue::Integer(2)),
        ("CD1_1", one.clone()),
        ("PC1_3", one.clone()),
        ("CDELT1", CardValue::Float(0.0)),
        ("CRVAL2", CardValue::Float(91.0)),
        ("CRVAL1", text("x")),
        ("CUNIT1", text("m")),
    ] {
        let mut values = tan.to_vec();
        values.push((keyword, value));
        assert!(
            WCSTransform::from_fitsheader(&wcs_header(&values)).is_err(),
            "{keyword}"
        );
    }

    let mut wcs = WCSTransform::from_fitsheader(&wcs_header(&tan)).expect("TAN");
    assert!(
        wcs.world_to_pixel(180.0, 0.0).0.is_nan(),
        "behind the plane"
    );
    wcs.ctype1 = "RA---SIN".to_string();
    assert!(wcs.pixel_to_world(1.0, 1.0).0.is_nan());
    assert!(wcs.world_to_pixel(1.0, 1.0).0.is_nan());
}

#[test]
fn rotation_applies_to_linear_axes() {
    // CROTA2 = 90 degrees: x' = -CDELT2 dy, y' = CDELT1 dx
    let float = CardValue::Float;
    let header = wcs_header(&[
        ("CDELT1", float(2.0)),
        ("CDELT2", float(3.0)),
        ("CROTA2", float(90.0)),
    ]);
    let wcs = WCSTransform::from_fitsheader(&header).expect("linear");
    let (x, y) = wcs.pixel_to_world(1.0, 10.0);
    assert!((x + 30.0).abs() < 1e-12 && (y - 2.0).abs() < 1e-12);
}

// --- writer -----------------------------------------------------------------

#[test]
fn written_files_are_read_back_identically() {
    let file = tempfile::NamedTempFile::new().expect("temporary file");
    let floats = Array2::from_shape_fn((7, 3), |(x, y)| (x as f64 - 2.5) * 1.1e-5 + y as f64);
    let integers = Array2::from_shape_fn((2, 5), |(x, y)| i64::MIN + (10 * x + y) as i64);
    let mut header = FitsHeader::new();
    for (keyword, value) in [
        ("BITPIX", CardValue::Integer(8)),
        ("NAXIS1", CardValue::Integer(-1)),
        ("EXPTIME", CardValue::Float(0.1)),
        ("LONGSTR", CardValue::String("it's long ".repeat(20) + "!")),
        ("ESO DET ID", CardValue::String("a/b".to_string())),
    ] {
        header.add_card(HeaderCard {
            keyword: keyword.to_string(),
            value,
            comment: Some("comment".to_string()),
        });
    }

    let mut writer = FitsWriter::create(file.path()).expect("create");
    writer
        .write_image_2d_with_header(&floats, FitsDataType::Float64, &header)
        .expect("write");
    // A failed conversion must not damage the file.
    assert!(writer
        .write_image_2d(&integers, FitsDataType::Int16)
        .is_err());
    writer
        .write_image_2d(&integers, FitsDataType::Int64)
        .expect("write");
    writer.close().expect("close");

    let size = std::fs::metadata(file.path()).expect("metadata").len();
    assert_eq!(size % BLOCK as u64, 0);
    let fits = FitsFile::open(file.path()).expect("open");
    assert_eq!(fits.hdu_count(), 2);
    assert_eq!(fits.image_dimensions(0).expect("axes"), [7, 3]);
    assert_eq!(fits.read_image::<f64>().expect("image"), floats);
    assert_eq!(fits.readhdu_image::<i64>(1).expect("image"), integers);
    assert_eq!(fits.gethdu(1).expect("HDU").hdu_type, HDUType::Image);
    for keyword in ["EXPTIME", "LONGSTR", "ESO DET ID"] {
        let read = fits.primaryheader().get_card(keyword).expect("card");
        assert_eq!(read.value, header.get_card(keyword).expect("card").value);
    }
}

// --- damaged files ----------------------------------------------------------

/// Use everything the module offers on a file. Errors are fine; what counts is
/// that the calls return.
fn exercise(content: &[u8]) {
    let Ok(fits) = open_bytes(content) else {
        return;
    };
    for index in 0..fits.hdu_count() {
        let hdu = fits.gethdu(index).expect("HDU");
        let _ = fits.image_dimensions(index);
        let _ = fits.readhdu_image::<f32>(index);
        let _ = fits.readhdu_image::<i16>(index);
        if let Ok(wcs) = WCSTransform::from_fitsheader(&hdu.header) {
            let (ra, dec) = wcs.pixel_to_world(3.0, 4.0);
            let _ = wcs.world_to_pixel(ra, dec);
        }
        if let Ok(reader) = FitsTableReader::new(hdu.clone()) {
            let _ = reader.get_row_count();
            for name in reader.get_columnnames().unwrap_or_default() {
                let _ = reader.read_column(&name);
            }
        }
    }
}

/// xorshift64*, so that the cases are the same in every run
struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % limit
    }
}

/// Offsets of all header cards with an integer value
fn integer_cards(content: &[u8]) -> Vec<usize> {
    let mut offsets = Vec::new();
    let fits = open_bytes(content).expect("valid file");
    for index in 0..fits.hdu_count() {
        let data = fits.gethdu(index).expect("HDU").data_offset as usize;
        for offset in (0..data).step_by(80).rev() {
            let card = &content[offset..offset + 80];
            let value = String::from_utf8_lossy(&card[10..30]).trim().to_string();
            if card[8..10] == *b"= " && value.parse::<i64>().is_ok() {
                offsets.push(offset);
            }
            if card.starts_with(b"SIMPLE") || card.starts_with(b"XTENSION") {
                break;
            }
        }
    }
    offsets
}

#[test]
fn damaged_files_never_panic_or_hang() {
    const INTEGERS: [i64; 9] = [
        -1,
        0,
        1,
        i32::MAX as i64,
        1 << 32,
        1 << 62,
        i64::MAX,
        i64::MIN,
        1000,
    ];
    let start = Instant::now();
    let mut random = Random(0x5c1e_2f17);
    let mut cases = 0;
    for name in [
        "images.fits.gz",
        "headers.fits.gz",
        "tables.fits.gz",
        "compressed.fits.gz",
        "wcs.fits.gz",
    ] {
        let original = gunzip(name);
        exercise(&original);
        let integers = integer_cards(&original);
        // Files with many HDUs take longer per case.
        let count = if original.len() > 100_000 { 250 } else { 900 };
        for case in 0..count {
            let mut content = original.clone();
            match case % 4 {
                0 | 1 => {
                    for _ in 0..=case % 3 {
                        let offset = integers[random.below(integers.len())];
                        let value = INTEGERS[random.below(INTEGERS.len())];
                        content[offset + 10..offset + 30]
                            .copy_from_slice(format!("{value:>20}").as_bytes());
                    }
                }
                2 => {
                    for _ in 0..=random.below(8) {
                        let offset = random.below(content.len());
                        content[offset] = random.below(256) as u8;
                    }
                }
                _ => content.truncate(random.below(original.len())),
            }
            exercise(&content);
            cases += 1;
        }
    }

    // The same for gzip streams
    let original = std::fs::read(fixture("tables.fits.gz")).expect("fixture");
    for case in 0..400 {
        let mut content = original.clone();
        if case % 2 == 0 {
            let offset = random.below(content.len());
            content[offset] ^= 1 << random.below(8);
        } else {
            content.truncate(random.below(original.len()));
        }
        exercise(&content);
        cases += 1;
    }
    assert!(cases > 2000);
    assert!(start.elapsed() < Duration::from_secs(120));
}

#[test]
fn announced_sizes_must_be_backed_by_the_file() {
    let image = |axes: &[(&str, &str)]| {
        let mut list = vec![("SIMPLE", "T"), ("BITPIX", "8")];
        list.extend(axes);
        hdu(&cards(&list), &[])
    };
    for axes in [
        &[("NAXIS", "2"), ("NAXIS1", "1000000000"), ("NAXIS2", "1")][..],
        &[
            ("NAXIS", "2"),
            ("NAXIS1", "4294967296"),
            ("NAXIS2", "4294967296"),
        ],
        &[("NAXIS", "2"), ("NAXIS1", "-1"), ("NAXIS2", "1")],
        &[("NAXIS", "1000")],
        &[("NAXIS", "9223372036854775807")],
        &[("NAXIS", "2"), ("NAXIS1", "1")],
    ] {
        let content = image(axes);
        assert!(open_bytes(&content).is_err(), "{axes:?}");
        let gzipped = oxiarc_deflate::gzip_compress(&content, 6).expect("gzip");
        assert!(open_bytes(&gzipped).is_err(), "{axes:?}");
    }

    // An axis of length 0 makes the others irrelevant.
    let empty = image(&[
        ("NAXIS", "2"),
        ("NAXIS1", "0"),
        ("NAXIS2", "9223372036854775807"),
    ]);
    let fits = open_bytes(&empty).expect("valid file");
    let _ = fits.read_image::<f32>();

    // Rows without bytes
    let mut content = empty_primary();
    content.extend(hdu(
        &cards(&[
            ("XTENSION", "'BINTABLE'"),
            ("BITPIX", "8"),
            ("NAXIS", "2"),
            ("NAXIS1", "0"),
            ("NAXIS2", "1000000000000"),
            ("PCOUNT", "0"),
            ("GCOUNT", "1"),
            ("TFIELDS", "1"),
            ("TFORM1", "'0J'"),
        ]),
        &[],
    ));
    let fits = open_bytes(&content).expect("file");
    let reader = FitsTableReader::new(fits.gethdu(1).expect("HDU").clone()).expect("table");
    assert!(reader.read_column("col1").is_err());
}

#[test]
fn shared_heap_data_cannot_multiply_the_memory() {
    // 20000 descriptors that all refer to the same 100000 bytes would be 2 GB.
    const ROWS: usize = 20_000;
    const HEAP: usize = 100_000;
    let mut data = Vec::new();
    for _ in 0..ROWS {
        data.extend((HEAP as u32).to_be_bytes());
        data.extend(0u32.to_be_bytes());
    }
    data.resize(data.len() + HEAP, 1);
    let mut content = empty_primary();
    content.extend(hdu(
        &cards(&[
            ("XTENSION", "'BINTABLE'"),
            ("BITPIX", "8"),
            ("NAXIS", "2"),
            ("NAXIS1", "8"),
            ("NAXIS2", &ROWS.to_string()),
            ("PCOUNT", &HEAP.to_string()),
            ("GCOUNT", "1"),
            ("TFIELDS", "1"),
            ("TFORM1", "'1PB(100000)'"),
        ]),
        &data,
    ));
    let fits = open_bytes(&content).expect("file");
    let reader = FitsTableReader::new(fits.gethdu(1).expect("HDU").clone()).expect("table");
    assert!(reader.read_column("col1").is_err());
}

#[test]
fn files_that_are_not_fits_are_errors() {
    assert!(open_bytes(b"").is_err());
    assert!(open_bytes(&[0; 10_000]).is_err());
    assert!(open_bytes(&empty_primary()[..1000]).is_err());
    assert!(FitsFile::open("/nonexistent/file.fits").is_err());

    // Anything but an extension behind the last HDU is ignored ...
    let mut content = empty_primary();
    content.extend([0u8; 100]);
    assert_eq!(open_bytes(&content).expect("file").hdu_count(), 1);
    // ... but not an extension that is cut off.
    let mut content = empty_primary();
    content.extend(b"XTENSION= 'IMAGE   '");
    assert!(open_bytes(&content).is_err());
}
