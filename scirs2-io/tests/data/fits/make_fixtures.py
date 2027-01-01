"""Generate the FITS fixtures of tests/fits_conformance.rs.

Run with:  python -I make_fixtures.py <output directory>

The files are written by astropy, and `expected.json.gz` holds what astropy
reads back from them. Nothing in them comes from a third party.
"""
import gzip
import io
import json
import sys
import warnings
from pathlib import Path

import astropy
import numpy as np
from astropy.io import fits
from astropy.io.fits import Card, Column
from astropy.wcs import WCS

OUT = Path(sys.argv[1])
expected = {"astropy": astropy.__version__}
rng = np.random.default_rng(20261231)
warnings.simplefilter("ignore")


def save(name, hdus, **kwargs):
    buffer = io.BytesIO()
    fits.HDUList(hdus).writeto(buffer, **kwargs)
    return store(name, buffer.getvalue())


def store(name, data):
    if name.endswith(".gz"):
        (OUT / name).write_bytes(gzip.compress(data, 9, mtime=0))
    else:
        (OUT / name).write_bytes(data)
    return data


def plain(value):
    """JSON representation; NaN and masked values become null.

    Floats are strings, since not every JSON parser rounds them correctly.
    """
    if isinstance(value, (np.ndarray, list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (complex, np.complexfloating)):
        return [plain(value.real), plain(value.imag)]
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else f"f:{float(value)!r}"
    if value is np.ma.masked:
        return None
    return str(value)


def add_cards(data, near, *cards):
    """Insert cards before the first END behind `near`, where the block has room.

    astropy rewrites scaling keywords of its own data, so they are added here.
    """
    data = bytearray(data)
    end = data.index(b"END" + b" " * 77, data.index(near))
    new = b"".join(b"%-80s" % card for card in (*cards, b"END"))
    assert (end % 2880) + len(new) <= 2880
    data[end : end + len(new)] = new
    return bytes(data)


# --- images of every BITPIX -------------------------------------------------
def image(data, **header):
    hdu = fits.ImageHDU(data)
    for key, value in header.items():
        hdu.header[key] = value
    return hdu


shape = (4, 5)
images = [fits.PrimaryHDU()]
for dtype in ("u1", "i2", "i4", "i8", "u2", "u4", "u8", "i1"):
    info = np.iinfo(dtype)
    data = rng.integers(info.min, info.max, shape, dtype, endpoint=True)
    data[0, 0], data[0, 1] = info.min, info.max
    images.append(image(data))
for dtype in ("f4", "f8"):
    data = rng.normal(0, 1e3, shape).astype(dtype)
    data[1, 2] = np.nan
    images.append(image(data))
images.append(image(np.arange(20, dtype="f4").reshape(1, 1, 4, 5)))
raw = io.BytesIO()
fits.HDUList(images).writeto(raw)
# BSCALE, BZERO and BLANK are set on the stored integers.
hdus = fits.open(io.BytesIO(raw.getvalue()), do_not_scale_image_data=True)
scaled = image(rng.integers(-300, 300, shape, "i2"))
scaled.data[2, 3] = -999
scaled.header["BLANK"] = -999
buffer = io.BytesIO()
fits.HDUList([*hdus, scaled]).writeto(buffer)
data = add_cards(buffer.getvalue(), b"BLANK   =",
                 b"BSCALE  =               2.5D-1", b"BZERO   =               1.0E+2")
store("images.fits.gz", data)
expected["images"] = [
    None if h.data is None else plain(np.squeeze(h.data)) for h in fits.open(io.BytesIO(data))
]

# --- headers ----------------------------------------------------------------
hdu = fits.PrimaryHDU(np.arange(6, dtype="i2").reshape(2, 3))
h = hdu.header
h["SLASH"] = ("a/b / c", "comment / with slash")
h["QUOTE"] = "it's O''Neill"
h["LEADING"] = "  two blanks"
h["EMPTY"] = ""
h["LONGSTR"] = ("The quick 'brown' fox jumps over the lazy dog. " * 5 + "End", "long")
h["HIERARCH ESO DET DIT"] = (12.5, "integration time")
h["HIERARCH ESO TEL NAME"] = "VLT / UT1"
h["BOOL"] = False
h["BIGINT"] = -(2**62)
h["CPLX"] = 1.5 - 2j
h["UNDEF"] = fits.card.Undefined()
h["HISTORY"] = "processed = yes / no"
h.append(Card.fromstring("DEXP    =            1.2345D-3 / D exponent"), end=True)
h.append(Card.fromstring("FREE    = 42/no blanks"), end=True)
keys = ["SLASH", "QUOTE", "LEADING", "EMPTY", "LONGSTR", "ESO DET DIT", "ESO TEL NAME", "BOOL",
        "BIGINT", "DEXP", "FREE"]
# The header of the extension has 36 cards with END, that of the next one 37.
exact = image(np.arange(4, dtype="u1").reshape(2, 2))
more = image(np.arange(4, 8, dtype="u1").reshape(2, 2))
for hdu_, count in ((exact, 35), (more, 36)):
    while len(hdu_.header) < count:
        hdu_.header[f"KEY{len(hdu_.header)}"] = len(hdu_.header)
data = save("headers.fits.gz", [hdu, exact, more])
f = fits.open(io.BytesIO(data))
assert [len(x.header) for x in f[1:]] == [35, 36]
expected["headers"] = {k: plain(f[0].header[k]) for k in keys}
expected["header_images"] = [plain(x.data) for x in f]

# --- tables -----------------------------------------------------------------
def objects(*arrays):
    result = np.empty(len(arrays), dtype=object)
    result[:] = [np.array(a) for a in arrays]
    return result


columns = [
    Column("FLAG", "L", array=[True, False, True]),
    Column("BITS", "11X", array=rng.integers(0, 2, (3, 11)).astype(bool)),
    Column("BYTE", "B", array=np.array([0, 200, 255], "u1")),
    Column("SHORT", "I", array=np.array([-32768, 5, 32767], "i2"), null=5),
    Column("INT", "J", array=np.array([-(2**31), 7, 2**31 - 1], "i4")),
    Column("LONG", "K", array=np.array([-(2**63), 9, 2**63 - 1], "i8")),
    Column("USHORT", "I", array=np.array([0, 40000, 65535], "u2"), bzero=32768),
    Column("UINT", "J", array=np.array([0, 3000000000, 2**32 - 1], "u4"), bzero=2**31),
    Column("SCALED", "I", array=np.array([6, -32768, 32767], "i2")),
    Column("FLOAT", "E", array=np.array([1.1, np.nan, -3e30], "f4")),
    Column("DOUBLE", "D", array=[1.1, -2.2e-300, 1e300]),
    Column("CPLX", "C", array=np.array([1 + 2j, 3 - 4j, 0.1j], "c8")),
    Column("DCPLX", "2M", array=rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))),
    Column("NAME", "10A", array=["alpha", "  beta", "10 chars!!"]),
    Column("WORDS", "12A", dim="(4,3)", array=[["a", "bcd", "efgh"], ["", "x", "y"], ["1", "2", "3"]]),
    Column("VEC", "3J", array=rng.integers(-99, 99, (3, 3))),
    Column("MATRIX", "4E", dim="(2,2)", array=rng.normal(size=(3, 2, 2)).astype("f4")),
    Column("NOTHING", "0J"),
    Column("VARP", "PI()", array=objects([1, 2, 3], [], [-5])),
    Column("VARQ", "QD()", array=objects([0.5], [1.5, 2.5], [3.5, 4.5, 5.5])),
    Column("VARTEXT", "PA()", array=np.array(["text", "longer_text", "x"], dtype=object)),
]
binary = fits.BinTableHDU.from_columns(columns)
ascii_columns = [
    Column("ID", "I6", array=np.array([1, -22, 333]), ascii=True),
    Column("MAG", "F8.3", array=[1.5, -2.25, 1000.125], ascii=True),
    Column("FLUX", "E15.7", array=np.array([1.5e-20, -2.25, 3e20]), ascii=True),
    Column("POS", "D24.16", array=[np.pi, -np.e, 1e-100], ascii=True),
    Column("LABEL", "A8", array=["one", "two", "three 3"], ascii=True),
]
text = fits.TableHDU.from_columns(ascii_columns)
buffer = io.BytesIO()
fits.HDUList([fits.PrimaryHDU(), binary, text]).writeto(buffer)
number = binary.columns.names.index("SCALED") + 1
data = add_cards(buffer.getvalue(), b"BINTABLE",
                 b"TSCAL%d  =                 0.25" % number, b"TZERO%d  =                 10.0" % number)
store("tables.fits.gz", data)
f = fits.open(io.BytesIO(data), character_as_bytes=False)
expected["tables"] = []
for table in f[1:]:
    values = {}
    for name in table.columns.names:
        if name == "NOTHING":
            continue
        if name == "VARTEXT":
            values[name] = ["".join(v) for v in table.data[name]]
            continue
        values[name] = [plain(np.ravel(v)) if np.ndim(v) else plain(v) for v in table.data[name]]
    expected["tables"].append(values)
expected["tables"][0]["SHORT"][1] = None

# The same heap, moved behind a gap with THEAP
small = fits.BinTableHDU.from_columns(
    [Column("A", "I", array=[1, 2]), Column("V", "PJ()", array=objects([10, 20], [30]))]
)
small_data = bytearray(save("plain.fits", [fits.PrimaryHDU(np.arange(12, dtype="i2").reshape(3, 4)), small]))
start = len(small_data) - 2880
main, heap = small_data[start : start + 20], small_data[start + 20 : start + 32]
small_data[start : start + 48] = main + b"\xff" * 16 + heap
for old, new in ((b"PCOUNT  =                   12", b"PCOUNT  =                   28"),):
    assert small_data.count(old) == 1
    small_data = small_data.replace(old, new)
small_data = add_cards(small_data, b"BINTABLE", b"THEAP   =                   36")
assert [list(v) for v in fits.open(io.BytesIO(small_data))[1].data["V"]] == [[10, 20], [30]]
store("plain.fits", small_data)

# --- tile-compressed images --------------------------------------------------
y, x = np.mgrid[0:17, 0:23]
smooth = 1000 + 50 * np.sin(x / 5) * np.cos(y / 4) + rng.normal(0, 2, x.shape)
real = smooth.astype("f4")
real[3, 4] = np.nan
real[5, 6:12] = 0.0
compressed, names = [fits.PrimaryHDU()], []


def add(name, data, **kwargs):
    compressed.append(fits.CompImageHDU(data, name=name, **kwargs))
    names.append(name.upper())


for algorithm in ("RICE_1", "GZIP_1", "GZIP_2"):
    for dtype in ("u1", "i2", "i4"):
        values = (smooth - 900 if dtype == "u1" else smooth).astype(dtype)
        add(f"{algorithm}-{dtype}", values, compression_type=algorithm, tile_shape=(4, 10))
    for method in (-1, 1, 2):
        add(f"{algorithm}-f4-{method}", real, compression_type=algorithm, tile_shape=(5, 23),
            quantize_level=16, quantize_method=method, dither_seed=1234)
    add(f"{algorithm}-f8", smooth, compression_type=algorithm, quantize_level=-0.01,
        quantize_method=1, dither_seed=9999)
add("RICE-u2", np.array([[0, 65535, 7], [32768, 1, 2]], "u2"), compression_type="RICE_1")
add("RICE-noise", rng.integers(-(2**31), 2**31, (4, 40), "i4"), compression_type="RICE_1")
add("RICE-constant", np.full((4, 70), 7, "i2"), compression_type="RICE_1")
add("GZIP_1-lossless", real, compression_type="GZIP_1", quantize_level=0)
add("GZIP_2-lossless", smooth, compression_type="GZIP_2", quantize_level=0)
add("RICE-constant-f4", np.full((3, 30), 1.1, "f4"), compression_type="RICE_1", quantize_level=4)
data = save("compressed.fits.gz", compressed)
f = fits.open(io.BytesIO(data))
expected["compressed"] = {n: plain(f[i + 1].data) for i, n in enumerate(names)}

# One tile longer than the table of random numbers
large = fits.CompImageHDU((np.arange(13000) % 50 + 0.5 * rng.normal(size=13000)).reshape(100, 130).astype("f4"),
                          compression_type="RICE_1", tile_shape=(100, 130), quantize_level=2,
                          quantize_method=1, dither_seed=77)
data = save("large_tile.fits.gz", [fits.PrimaryHDU(), large])
expected["large_tile"] = plain(fits.open(io.BytesIO(data))[1].data.ravel()[::61])

# Algorithms that are not supported
other = [fits.CompImageHDU(smooth.astype("i2"), compression_type=c, tile_shape=(17, 23))
         for c in ("PLIO_1", "HCOMPRESS_1")]
save("unsupported.fits.gz", [fits.PrimaryHDU(), *other])

# --- world coordinates ------------------------------------------------------
base = dict(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=30.25, CRVAL2=40.5, CRPIX1=10.5,
            CRPIX2=-3.0, CDELT1=-0.1, CDELT2=0.12)
only = {k: v for k, v in base.items() if not k.startswith("CDELT")}
linear = {k: v for k, v in base.items() if not k.startswith("CTYPE")}
swapped = {**base, "CTYPE1": "DEC--TAN", "CTYPE2": "RA---TAN"}
cases = {
    "cdelt": base,
    "crota": {**base, "CROTA2": 33.0},
    "pc": {**base, "PC1_1": 0.9, "PC1_2": -0.2, "PC2_1": 0.3},
    "cd": {**only, "CD1_1": -0.1, "CD1_2": 0.02, "CD2_1": 0.03, "CD2_2": 0.11},
    "cd_partial": {**only, "CD1_2": 0.1, "CD2_1": 0.1},
    "cd_over_cdelt": {**base, "CD1_1": -0.2, "CD2_2": 0.2},
    "swapped": swapped,
    "swapped_crota": {**swapped, "CROTA1": 20.0},
    "north_pole": {**base, "CRVAL2": 90.0},
    "south_pole": {**base, "CRVAL2": -90.0},
    "wrap": {**base, "CRVAL1": 0.1},
    "lonpole": {**base, "LONPOLE": 150.0},
    "swapped_lonpole": {**swapped, "LONPOLE": 150.0},
    "pole_lonpole": {**base, "CRVAL2": 90.0, "LONPOLE": 180.0},
    "pv_lonpole": {**base, "PV1_3": 100.0},
    "galactic": {**base, "CTYPE1": "GLON-TAN", "CTYPE2": "GLAT-TAN"},
    "arcsec": {**base, "CUNIT1": "arcsec", "CUNIT2": "arcsec", "CRVAL1": 3600.0, "CDELT1": -5.0},
    "linear": linear,
    "linear_pc": {**linear, "PC1_2": 0.5},
    "no_projection": {**base, "CTYPE1": "RA", "CTYPE2": "DEC"},
    "defaults": {"CRVAL1": 5.0},
}
pixels = np.array([[1, 1], [10.5, -3], [100, 250.5], [-40, 7]], float)
wcs_hdus = [fits.PrimaryHDU()]
expected["wcs"] = {"pixels": plain(pixels), "world": {}}
for name, cards in cases.items():
    hdu = fits.ImageHDU(np.zeros((1, 1), "u1"), name=name)
    for key, value in cards.items():
        hdu.header[key] = value
    wcs_hdus.append(hdu)
    wcs = WCS(hdu.header)
    world = wcs.wcs_pix2world(pixels, 1)
    if name not in ("pole_lonpole", "north_pole", "south_pole"):
        assert np.allclose(wcs.wcs_world2pix(world, 1), pixels)
    expected["wcs"]["world"][name] = plain(world)
save("wcs.fits.gz", wcs_hdus)

(OUT / "expected.json.gz").write_bytes(
    gzip.compress(json.dumps(expected, separators=(",", ":")).encode(), 9, mtime=0)
)
total = sum(p.stat().st_size for p in OUT.iterdir())
print({p.name: p.stat().st_size for p in OUT.iterdir()}, total)
