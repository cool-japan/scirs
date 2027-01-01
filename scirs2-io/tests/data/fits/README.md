# FITS fixtures

`make_fixtures.py` writes all files in this directory with astropy 8.0.3 and NumPy
2.6.0 from synthetic data. `expected.json.gz` holds the pixels, table cells and world
coordinates that astropy reads back from them (`null` is NaN, a masked or an undefined value; floats are strings that start with `f:`).

    python -I make_fixtures.py .

The tests in `tests/fits_conformance.rs` compare `scirs2_io::formats::astronomical`
with these values.
