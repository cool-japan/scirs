//! FITS regression tests against real files, with astropy as the reference.
//!
//! Fixtures in `tests/data/fits/`:
//!
//! - `u16_none.fits`, `u16_rice.fits`: from OrbitalCommons/fits-test-cases
//!   `refimage/` (written by the refimage 1.0.0-pre6 crate, MIT OR Apache-2.0).
//!   A 57 x 23 (NAXIS1 x NAXIS2) `uint16` ramp `(i * 977) mod 65536`, stored as
//!   BITPIX 16 with BZERO = 32768; plain and RICE_1 tile-compressed.
//! - `u16_none.fits.gz`: `gzip -9n u16_none.fits`.
//! - `fpack_rice_u16_theap_gap.fits`: from fits-test-cases `tile-compression/`
//!   (Apache-2.0): a 64 x 64 RICE_1 `uint16` image written by fpack (CFITSIO
//!   4.6.4), with 100 bytes inserted before the compressed table's heap
//!   (THEAP = 612).
//! - `tb.fits`: astropy's test file `astropy/io/fits/tests/data/tb.fits`
//!   (BSD-3-Clause), a 2-row binary table with J, A, E (TSCAL/TZERO) and L
//!   columns.
//! - `cfitsio_keys_and_unsigned.fits`: from fits-test-cases `cfitsio-writer/`,
//!   written by cfitsio 4.3.1 (synthetic, no restrictions): CONTINUE long
//!   strings, doubled quotes, and unsigned columns stored with TZERO.
//! - `layout.fits`, `card36.fits`: written by astropy 8.0.1 for these tests.
//!   `layout.fits` is a BINTABLE with a 3000-byte heap followed by an IMAGE
//!   extension; `card36.fits` is a 5 x 3 BITPIX 16 image with BSCALE = 0.5,
//!   BZERO = 100 and exactly 36 header cards before END.
//! - `theap_gap.fits`: written byte by byte for these tests; a one-row BINTABLE
//!   with a `1PJ` column whose heap starts 100 bytes after the table
//!   (THEAP = 108, PCOUNT = 112). astropy reads the cell as `[7, 8, 9]`.
//! - `wcs_*.fits`: from fits-test-cases `wcs/` (Apache-2.0), written by
//!   astropy 8.0.1 with `make_wcs_keyword_fixtures.py` and
//!   `make_wcs_projection_fixtures.py`. `wcs_crota2`, `wcs_pc_cdelt`,
//!   `wcs_tan_sip` (TAN-SIP with AP/BP) and `wcs_sin_freq_cube` (SIN with a
//!   FREQ axis) come with their `.wcs.json` (astropy's `all_pix2world`
//!   points, 1-based pixels). For the `wcs_proj_*` projection fixtures (ARC,
//!   ZEA, STG, CAR, MER, CEA, AIT), points are taken from their `.wcs.json`
//!   in fits-test-cases, which is not copied.
//!
//! Expected values were read with astropy 8.0.1 (`astropy.io.fits`,
//! `astropy.wcs`). Images are compared in this module's `[x, y]` index order,
//! i.e. `image[[x, y]] == astropy_data[y, x]`.

use scirs2_core::ndarray::Array2;
use scirs2_io::formats::astronomical::{
    CardValue, FitsDataType, FitsFile, FitsHeader, FitsTableReader, FitsWriter, HDUType,
    HeaderCard, VOTableValue, WCSTransform,
};
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("fits")
        .join(name)
}

fn open(name: &str) -> FitsFile {
    FitsFile::open(fixture(name)).unwrap_or_else(|e| panic!("open {name}: {e}"))
}

/// The refimage ramp at FITS pixel (x, y), 0-based, as astropy decodes it.
fn ramp(x: usize, y: usize) -> f64 {
    (((y * 57 + x) * 977) % 65536) as f64
}

fn assert_ramp_f64(image: &Array2<f64>) {
    assert_eq!(image.dim(), (57, 23), "shape is (NAXIS1, NAXIS2)");
    for ((x, y), &v) in image.indexed_iter() {
        assert_eq!(v, ramp(x, y), "pixel x={x} y={y}");
    }
}

#[test]
fn u16_bzero_image_reads_physical_values() {
    let fits = open("u16_none.fits");
    assert_ramp_f64(&fits.read_image::<f64>().expect("read f64"));

    let image: Array2<f32> = fits.read_image().expect("read f32");
    assert_eq!(image[[0, 1]], 55689.0, "astropy data[1, 0]");
    assert_eq!(image[[56, 22]], ramp(56, 22) as f32);
}

#[test]
fn image_dimensions_are_naxis_order() {
    let fits = open("u16_none.fits");
    assert_eq!(fits.image_dimensions(0).expect("dims"), vec![57, 23]);
}

#[test]
fn gzip_file_reads() {
    let fits = open("u16_none.fits.gz");
    assert_ramp_f64(&fits.read_image::<f64>().expect("read gz"));
}

#[test]
fn tile_compressed_image_reads() {
    let fits = open("u16_rice.fits");
    assert_eq!(fits.hdu_count(), 2);
    let hdu = fits.gethdu(1).expect("hdu 1");
    assert_eq!(hdu.hdu_type, HDUType::Image);
    // The header of the image, not of the table holding it.
    assert_eq!(hdu.header.get_i64("BITPIX").expect("BITPIX"), 16);
    assert_eq!(hdu.header.get_i64("NAXIS1").expect("NAXIS1"), 57);
    assert_eq!(hdu.header.get_i64("NAXIS2").expect("NAXIS2"), 23);
    assert_eq!(hdu.header.get_f64("BZERO").expect("BZERO"), 32768.0);
    assert!(!hdu.header.has_keyword("ZIMAGE"));
    assert!(!hdu.header.has_keyword("TFORM1"));
    assert_eq!(fits.image_dimensions(1).expect("dims"), vec![57, 23]);
    assert_ramp_f64(&fits.readhdu_image::<f64>(1).expect("read rice"));
}

#[test]
fn tile_compressed_heap_after_a_theap_gap() {
    let fits = open("fpack_rice_u16_theap_gap.fits");
    let image: Array2<f64> = fits.readhdu_image(1).expect("read");
    // astropy: data.sum(), data[5, 17], data[17, 5], data[63, 63]
    assert_eq!(image.sum(), 50532870.0);
    assert_eq!(image[[17, 5]], 1015.0);
    assert_eq!(image[[5, 17]], 1557.0);
    assert_eq!(image[[63, 63]], 1246.0);
    assert_eq!(
        image.slice(scirs2_core::ndarray::s![0..4, 0]).to_vec(),
        vec![999.0, 1029.0, 1007.0, 977.0]
    );
}

#[test]
fn bscale_bzero_and_36_card_header() {
    let fits = open("card36.fits");
    let image: Array2<f64> = fits.read_image().expect("read");
    // astropy: data[y, x] = 0.5 * (3 * (5 * y + x) - 7) + 100
    assert_eq!(image.dim(), (5, 3));
    for ((x, y), &v) in image.indexed_iter() {
        let expected = 0.5 * (3.0 * (5 * y + x) as f64 - 7.0) + 100.0;
        assert_eq!(v, expected, "pixel x={x} y={y}");
    }
}

#[test]
fn quoted_values_keep_slashes_and_quotes() {
    let fits = open("card36.fits");
    assert_eq!(
        fits.primaryheader()
            .get_string("OBSERVER")
            .expect("OBSERVER"),
        "O'Brien / night 2"
    );
    let fits = open("tb.fits");
    assert_eq!(
        fits.primaryheader().get_string("ORIGIN").expect("ORIGIN"),
        "STScI-STSDAS/TABLES"
    );
}

#[test]
fn continue_long_strings_are_joined() {
    let fits = open("cfitsio_keys_and_unsigned.fits");
    let header = fits.primaryheader();
    let alphabet = "abcdefghijklmnopqrstuvwxyz0123456789 ";
    let str200: String = format!("200:{}", alphabet.repeat(6))
        .chars()
        .take(200)
        .collect();
    assert_eq!(header.get_string("STR200").expect("STR200"), str200);
    assert_eq!(
        header.get_string("QUOTES").expect("QUOTES"),
        "it's a value with 'quotes' placed so that one doubled quote falls \
         near the split point of the card's text"
    );
}

#[test]
fn heap_after_a_theap_gap() {
    let fits = open("theap_gap.fits");
    let table = FitsTableReader::new(fits.gethdu(1).expect("hdu 1").clone()).expect("table");
    assert_eq!(
        table.read_column("V").expect("V"),
        vec![VOTableValue::Array(
            [7, 8, 9].into_iter().map(VOTableValue::Integer).collect()
        )]
    );
}

#[test]
fn hierarch_cards_keep_their_values() {
    let fits = open("cfitsio_keys_and_unsigned.fits");
    let header = fits.primaryheader();
    assert_eq!(header.get_i64("STARTTIME").expect("STARTTIME"), 1458492896);
    assert_eq!(header.get_i64("ESO DET NDIT").expect("NDIT"), 42);
    assert_eq!(
        header.get_string("ESO OBS NAME").expect("NAME"),
        "short hierarch string"
    );
    let alphabet = "abcdefghijklmnopqrstuvwxyz0123456789 ";
    let str200: String = format!("200:{}", alphabet.repeat(6))
        .chars()
        .take(200)
        .collect();
    assert_eq!(
        header.get_string("ESO OBS LONGSTR").expect("LONGSTR"),
        str200
    );
    assert!(!header.has_keyword("CONTINUE"));
}

#[test]
fn hdu_after_a_heap_is_found() {
    let fits = open("layout.fits");
    assert_eq!(fits.hdu_count(), 3);
    let table = FitsTableReader::new(fits.gethdu(1).expect("hdu 1").clone()).expect("table");
    assert_eq!(
        table.read_column("SAMPLES").expect("SAMPLES"),
        vec![VOTableValue::Array(
            (0..750).map(VOTableValue::Integer).collect()
        )]
    );
    let hdu = fits.gethdu(2).expect("hdu 2");
    assert_eq!(hdu.hdu_type, HDUType::Image);
    assert_eq!(hdu.header.get_string("EXTNAME").expect("EXTNAME"), "AFTER");
    let image: Array2<f64> = fits.readhdu_image(2).expect("read");
    assert_eq!(image.dim(), (4, 3));
    for ((x, y), &v) in image.indexed_iter() {
        assert_eq!(v, ((4 * y + x) * 7) as f64 - 20.0, "pixel x={x} y={y}");
    }
}

#[test]
fn table_columns_come_from_the_file() {
    let fits = open("tb.fits");
    let reader = FitsTableReader::new(fits.gethdu(1).expect("hdu 1").clone()).expect("table");
    assert_eq!(reader.get_row_count().expect("rows"), 2);
    assert_eq!(
        reader.get_columnnames().expect("names"),
        vec!["c1", "c2", "c3", "c4"]
    );
    assert_eq!(
        reader.read_column("c1").expect("c1"),
        vec![VOTableValue::Integer(1), VOTableValue::Integer(2)]
    );
    assert_eq!(
        reader.read_column("c2").expect("c2"),
        vec![
            VOTableValue::String("abc".into()),
            VOTableValue::String("xy".into())
        ]
    );
    // TSCAL3 = 3, TZERO3 = 0.4 applied to the stored f32, as astropy does.
    assert_eq!(
        reader.read_column("c3").expect("c3"),
        vec![
            VOTableValue::Double(3.7000000715255736),
            VOTableValue::Double(6.699999713897705)
        ]
    );
    assert_eq!(
        reader.read_column("c4").expect("c4"),
        vec![VOTableValue::Boolean(false), VOTableValue::Boolean(true)]
    );
    assert!(reader.read_column("FLUX").is_err());
}

#[test]
fn table_tzero_unsigned_columns() {
    let fits = open("cfitsio_keys_and_unsigned.fits");
    let reader = FitsTableReader::new(fits.gethdu(1).expect("hdu 1").clone()).expect("table");
    let ints = |v: &[i64]| {
        v.iter()
            .map(|&i| VOTableValue::Integer(i))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        reader.read_column("U16").expect("U16"),
        ints(&[0, 1, 32767, 32768, 65535])
    );
    assert_eq!(
        reader.read_column("U32").expect("U32"),
        ints(&[0, 1, 2147483647, 2147483648, 4294967295])
    );
    assert_eq!(
        reader.read_column("I8").expect("I8"),
        ints(&[-128, -1, 0, 1, 127])
    );
    let vec_col = reader.read_column("U16VEC").expect("U16VEC");
    assert_eq!(
        vec_col[2],
        VOTableValue::Array(ints(&[65534, 32767, 4])),
        "row 3"
    );
}

fn header(cards: &[(&str, CardValue)]) -> FitsHeader {
    let mut header = FitsHeader::new();
    for (keyword, value) in cards {
        header.add_card(HeaderCard {
            keyword: keyword.to_string(),
            value: value.clone(),
            comment: None,
        });
    }
    header
}

/// A FITS pixel and its world coordinates, as astropy gives them.
type WcsPoint = ([f64; 2], [f64; 2]);

fn check_wcs(wcs: &WCSTransform, cases: &[WcsPoint]) {
    for (pix, world) in cases {
        let (ra, dec) = wcs.pixel_to_world(pix[0], pix[1]);
        assert!(
            (ra - world[0]).abs() < 1e-9 && (dec - world[1]).abs() < 1e-9,
            "pixel {pix:?}: got ({ra}, {dec}), astropy {world:?}"
        );
        let (px, py) = wcs.world_to_pixel(world[0], world[1]);
        assert!(
            (px - pix[0]).abs() < 1e-8 && (py - pix[1]).abs() < 1e-8,
            "world {world:?}: got ({px}, {py}), astropy {pix:?}"
        );
    }
}

/// HDU 2 of astropy's `test0.fits` (HST WFPC2): RA---TAN with a rotated CD.
#[test]
fn wcs_tan_cd_matrix_hst() {
    use CardValue::{Float, String as S};
    let wcs = WCSTransform::from_fitsheader(&header(&[
        ("CRVAL1", Float(215.584896839)),
        ("CRVAL2", Float(-12.7488294839)),
        ("CRPIX1", Float(212.0)),
        ("CRPIX2", Float(207.25)),
        ("CD1_1", Float(2.19546E-05)),
        ("CD1_2", Float(-5.0801E-05)),
        ("CD2_1", Float(-5.07551E-05)),
        ("CD2_2", Float(-2.19745E-05)),
        ("CTYPE1", S("RA---TAN".into())),
        ("CTYPE2", S("DEC--TAN".into())),
    ]))
    .expect("wcs");
    check_wcs(
        &wcs,
        &[
            ([1.0, 1.0], [215.59088951120967, -12.73358785015611]),
            ([40.0, 40.0], [215.5897361891466, -12.736424327820327]),
            ([20.5, 7.25], [215.5910029357816, -12.734714912576617]),
            ([-300.0, 450.0], [215.56073028248693, -12.728176088159564]),
            ([1500.0, -2000.0], [215.72886315572381, -12.765659858871578]),
        ],
    );
}

/// A wide field (tens of degrees from the reference point) where the
/// gnomonic projection departs strongly from a linear mapping.
#[test]
fn wcs_tan_cd_matrix_wide_field() {
    use CardValue::{Float, String as S};
    let wcs = WCSTransform::from_fitsheader(&header(&[
        ("CTYPE1", S("RA---TAN".into())),
        ("CTYPE2", S("DEC--TAN".into())),
        ("CRVAL1", Float(150.0)),
        ("CRVAL2", Float(60.0)),
        ("CRPIX1", Float(512.5)),
        ("CRPIX2", Float(384.25)),
        ("CD1_1", Float(-0.01)),
        ("CD1_2", Float(0.002)),
        ("CD2_1", Float(0.0015)),
        ("CD2_2", Float(0.01)),
    ]))
    .expect("wcs");
    check_wcs(
        &wcs,
        &[
            ([512.5, 384.25], [150.0, 60.0]),
            ([1.0, 1.0], [157.59058568517975, 55.174051648622275]),
            ([1024.0, 768.0], [140.00165351971228, 64.2534332555543]),
            ([2000.0, -900.0], [125.24978427762557, 46.76486493507083]),
            ([-1500.0, 1600.0], [197.41137729398514, 60.51671435885501]),
        ],
    );
}

/// PCi_j with CDELTi, near the south pole so RA wraps through 0.
#[test]
fn wcs_tan_pc_cdelt() {
    use CardValue::{Float, String as S};
    let wcs = WCSTransform::from_fitsheader(&header(&[
        ("CTYPE1", S("RA---TAN".into())),
        ("CTYPE2", S("DEC--TAN".into())),
        ("CRVAL1", Float(10.0)),
        ("CRVAL2", Float(-75.0)),
        ("CRPIX1", Float(100.0)),
        ("CRPIX2", Float(50.0)),
        ("CDELT1", Float(-0.02)),
        ("CDELT2", Float(0.03)),
        ("PC1_1", Float(0.8)),
        ("PC1_2", Float(-0.6)),
        ("PC2_1", Float(0.6)),
        ("PC2_2", Float(0.8)),
    ]))
    .expect("wcs");
    check_wcs(
        &wcs,
        &[
            ([1.0, 1.0], [14.75570825027522, -77.91498743784457]),
            ([400.0, -300.0], [332.9724477056699, -75.0877327875104]),
            ([-250.0, 700.0], [39.36790347282512, -62.698957608004704]),
        ],
    );
}

fn fixture_wcs(name: &str) -> WCSTransform {
    let fits = open(&format!("{name}.fits"));
    WCSTransform::from_fitsheader(fits.primaryheader())
        .unwrap_or_else(|e| panic!("{name}: wcs: {e}"))
}

/// The keyword fixtures, against every point in their `.wcs.json`: CROTA2,
/// PC x CDELT, TAN-SIP and a SIN cube with a FREQ axis (axis 3 decoupled,
/// so the celestial axes don't depend on it).
#[test]
fn wcs_keyword_fixtures_match_astropy() {
    for name in [
        "wcs_crota2",
        "wcs_pc_cdelt",
        "wcs_tan_sip",
        "wcs_sin_freq_cube",
    ] {
        let wcs = fixture_wcs(name);
        let json = std::fs::read_to_string(fixture(&format!("{name}.wcs.json"))).expect("json");
        let json: serde_json::Value = serde_json::from_str(&json).expect("parse json");
        let xy = |v: &serde_json::Value| [v[0].as_f64().expect("f64"), v[1].as_f64().expect("f64")];
        let cases: Vec<_> = json["wcs"][0]["points"]
            .as_array()
            .expect("points")
            .iter()
            .map(|p| (xy(&p["pixel"]), xy(&p["world"])))
            .collect();
        assert!(!cases.is_empty(), "{name}");
        check_wcs(&wcs, &cases);
    }
}

/// Paper II projections other than TAN and SIN, with oblique aspects and
/// LONPOLE, far from the reference point.
#[test]
fn wcs_projections_match_astropy() {
    let cases: [(&str, &[WcsPoint]); 7] = [
        (
            "wcs_proj_arc_pole",
            &[
                (
                    [-5.935299999999999, -4.1289],
                    [64.93445624714867, 86.82420477861305],
                ),
                ([31.1147, 22.5211], [37.672294078452765, 89.4966444762806]),
                (
                    [68.1647, 49.171099999999996],
                    [256.3541250806054, 87.67298905822413],
                ),
                ([363.6581023773515, -625.0807009010904], [346.13, 47.0]),
                ([-2424.4651592055934, -978.55797269085], [84.13, -71.0]),
            ],
        ),
        (
            "wcs_proj_zea",
            &[
                (
                    [-4.8063, -3.9030999999999993],
                    [304.25277174596073, 40.948019080373534],
                ),
                (
                    [25.743699999999997, 21.4469],
                    [303.6764233034965, 41.20308299203352],
                ),
                (
                    [56.293699999999994, 46.7969],
                    [303.0955895224048, 41.45525169051077],
                ),
                (
                    [2616.4347290227506, 2091.8583033310097],
                    [242.72000000000003, 47.0],
                ),
                ([-248.66489211640533, -7154.712062786979], [340.72, -71.0]),
            ],
        ),
        (
            "wcs_proj_stg_lonpole",
            &[
                (
                    [-5.2578999999999985, -3.4515000000000002],
                    [13.97957721303014, -61.603168591537795],
                ),
                ([27.8921, 19.2985], [12.265957621078813, -61.70019119003028]),
                ([61.0421, 42.0485], [10.54274295388162, -61.77569327156811]),
                ([848.4858900320146, 10247.660184351898], [311.4, 47.0]),
                ([-28.53178329211795, -887.7058043283387], [49.4, -71.0]),
            ],
        ),
        (
            "wcs_proj_car_wide",
            &[
                (
                    [-0.96312857142857, 7.292528571428571],
                    [333.5686958606042, -63.361888582367484],
                ),
                (
                    [39.7083, 7.292528571428571],
                    [98.05682946456227, -75.92765334426362],
                ),
                (
                    [73.60115714285715, 33.94252857142857],
                    [139.81608146654034, 75.54432518756592],
                ),
                ([58.10947778520718, 30.368100774584782], [94.0, 47.0]),
                ([31.80549496978417, 10.363689544243613], [192.0, -71.0]),
            ],
        ),
        (
            "wcs_proj_mer",
            &[
                (
                    [-5.0321, -3.2257000000000002],
                    [205.8134619208675, 23.738470986769173],
                ),
                (
                    [26.8179, 18.224300000000003],
                    [191.88238600816885, 27.427806076375337],
                ),
                ([58.6679, 39.6743], [177.19783964795968, 29.669447089651495]),
                ([115.25698391632392, 152.10659519354692], [131.85, 47.0]),
                ([-245.12141233137208, -445.88247341088754], [229.85, -71.0]),
            ],
        ),
        (
            "wcs_proj_cea_lonpole",
            &[
                (
                    [-6.161099999999999, -3.6773],
                    [26.828821693117032, 48.03976865157161],
                ),
                (
                    [32.18889999999999, 20.372699999999995],
                    [41.49235153906415, 34.19237875710544],
                ),
                ([70.5389, 44.4227], [51.717915804392504, 19.07835102790227]),
                ([-75.90997450437, 11.589036044821857], [339.5, 47.0]),
                ([330.35023411135296, 91.15495711586314], [77.5, -71.0]),
            ],
        ),
        (
            "wcs_proj_ait_wide",
            &[
                (
                    [6.543585714285715, 24.6695],
                    [77.61816018260178, -38.80013622211986],
                ),
                (
                    [45.0793, 7.955214285714287],
                    [246.07141234885637, -37.685732842231616],
                ),
                (
                    [75.90787142857143, 24.6695],
                    [98.04919409624078, -14.715006183486208],
                ),
                (
                    [51.28080031661894, 28.686688263645173],
                    [205.39999999999998, 47.0],
                ),
                ([29.136136103048884, 7.265583286616085], [303.4, -71.0]),
            ],
        ),
    ];
    for (name, points) in cases {
        let wcs = fixture_wcs(name);
        check_wcs(&wcs, points);
    }

    // Outside the projection's domain astropy gives no world coordinates.
    for (name, pixel) in [
        ("wcs_proj_ait_wide", [-8.8707, -4.5805]),
        ("wcs_proj_car_wide", [-7.7417, -4.1289]),
    ] {
        let (a, b) = fixture_wcs(name).pixel_to_world(pixel[0], pixel[1]);
        assert!(a.is_nan() && b.is_nan(), "{name} {pixel:?}: got ({a}, {b})");
    }
}

/// Editing the public fields moves the transformation with them.
#[test]
fn wcs_fields_are_live() {
    let mut wcs = fixture_wcs("wcs_crota2");
    let (ra, dec) = (wcs.crval1 + 1.0, wcs.crval2 - 0.5);
    wcs.crval1 = ra;
    wcs.crval2 = dec;
    let (a, b) = wcs.pixel_to_world(wcs.crpix1, wcs.crpix2);
    assert!(
        (a - ra).abs() < 1e-12 && (b - dec).abs() < 1e-12,
        "({a}, {b})"
    );
    let (x, y) = wcs.world_to_pixel(ra, dec);
    assert!(
        (x - wcs.crpix1).abs() < 1e-9 && (y - wcs.crpix2).abs() < 1e-9,
        "({x}, {y})"
    );
}

#[test]
fn writer_round_trips_non_square_image() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("written.fits");
    // 5 x 3 in this module's [x, y] order: NAXIS1 = 5, NAXIS2 = 3.
    let data = Array2::from_shape_fn((5, 3), |(x, y)| (10 * y + x) as f32 + 0.25);
    let mut writer = FitsWriter::create(&path).expect("create");
    writer
        .write_image_2d(&data, FitsDataType::Float32)
        .expect("write");
    writer.close().expect("close");

    let fits = FitsFile::open(&path).expect("open written");
    assert_eq!(fits.image_dimensions(0).expect("dims"), vec![5, 3]);
    assert_eq!(fits.read_image::<f32>().expect("read"), data);
}
