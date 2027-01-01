//! World coordinates of FITS images (Greisen & Calabretta 2002, A&A 395, 1061,
//! "paper I"; Calabretta & Greisen 2002, A&A 395, 1077, "paper II")

use super::header::FitsHeader;
use crate::error::{IoError, Result};

/// Coordinate transformation utilities for astronomical data
#[derive(Debug, Clone)]
pub struct GeoTransform {
    /// Reference longitude (degrees)
    pub ref_lon: f64,
    /// Reference latitude (degrees)
    pub ref_lat: f64,
    /// Pixel scale in longitude direction (degrees per pixel)
    pub lon_scale: f64,
    /// Pixel scale in latitude direction (degrees per pixel)
    pub latscale: f64,
}

impl GeoTransform {
    /// Create a new coordinate transformation
    pub fn new(ref_lon: f64, ref_lat: f64, lon_scale: f64, latscale: f64) -> Self {
        Self {
            ref_lon,
            ref_lat,
            lon_scale,
            latscale,
        }
    }

    /// Convert pixel coordinates to celestial coordinates
    pub fn pixel_to_geo(&self, px: f64, py: f64) -> (f64, f64) {
        let lon = self.ref_lon + px * self.lon_scale;
        let lat = self.ref_lat + py * self.latscale;
        (lon, lat)
    }

    /// Convert celestial coordinates to pixel coordinates
    pub fn geo_to_pixel(&self, lon: f64, lat: f64) -> (f64, f64) {
        let px = (lon - self.ref_lon) / self.lon_scale;
        let py = (lat - self.ref_lat) / self.latscale;
        (px, py)
    }

    /// Apply World Coordinate System transformation
    ///
    /// The result places the reference pixel of `wcs` at its reference value and
    /// uses the pixel scales `cdelt1` and `cdelt2`. It takes the same (1-based)
    /// pixel coordinates as `wcs`. A `GeoTransform` can express neither a
    /// rotation nor a projection; use [`WCSTransform::pixel_to_world`] for these.
    pub fn apply_wcs(&self, wcs: &WCSTransform) -> GeoTransform {
        Self {
            ref_lon: wcs.crval1 - wcs.crpix1 * wcs.cdelt1,
            ref_lat: wcs.crval2 - wcs.crpix2 * wcs.cdelt2,
            lon_scale: wcs.cdelt1,
            latscale: wcs.cdelt2,
        }
    }
}

/// World Coordinate System parameters
///
/// Pixel coordinates follow the FITS convention: the centre of the first pixel
/// is (1, 1). World coordinates are in the order of the image axes, i.e. (RA,
/// Dec) unless `CTYPE1` is the latitude.
///
/// Supported are linear axes and the gnomonic projection (`TAN`).
#[derive(Debug, Clone)]
pub struct WCSTransform {
    /// Reference coordinate value at reference pixel (RA)
    pub crval1: f64,
    /// Reference coordinate value at reference pixel (Dec)
    pub crval2: f64,
    /// Reference pixel coordinate
    pub crpix1: f64,
    /// Reference pixel coordinate
    pub crpix2: f64,
    /// Coordinate increment at reference pixel
    pub cdelt1: f64,
    /// Coordinate increment at reference pixel
    pub cdelt2: f64,
    /// Coordinate transformation matrix
    ///
    /// It takes pixel offsets to intermediate world coordinates. If present, it
    /// includes the pixel scales, and `cdelt1` and `cdelt2` are not used.
    pub cd_matrix: Option<[[f64; 2]; 2]>,
    /// Coordinate type (e.g., "RA---TAN", "DEC--TAN"); empty for a linear axis
    pub ctype1: String,
    /// Coordinate type
    pub ctype2: String,
}

/// What a `CTYPE` value says about an axis
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Axis<'a> {
    Linear,
    /// `system` is what precedes `LON`/`LAT`, empty for RA and Dec
    Longitude {
        system: &'a str,
        projection: &'a str,
    },
    Latitude {
        system: &'a str,
        projection: &'a str,
    },
    /// A non-linear axis other than a celestial one
    Other,
}

impl<'a> Axis<'a> {
    fn parse(ctype: &'a str) -> Self {
        let ctype = ctype.trim_end();
        // Only the "4-3" form, with a hyphen as the fifth character, names a
        // non-linear algorithm (paper I, section 2.1.2 and table 1).
        if ctype.as_bytes().get(4) != Some(&b'-') {
            return Axis::Linear;
        }
        let (Some(name), Some(projection)) = (ctype.get(..4), ctype.get(5..)) else {
            return Axis::Other;
        };
        let name = name.trim_end_matches('-');
        let system = |suffix| name.strip_suffix(suffix).filter(|s| !s.is_empty());
        if name == "RA" {
            Axis::Longitude {
                system: "",
                projection,
            }
        } else if name == "DEC" {
            Axis::Latitude {
                system: "",
                projection,
            }
        } else if let Some(system) = system("LON").or_else(|| system("LN")) {
            Axis::Longitude { system, projection }
        } else if let Some(system) = system("LAT").or_else(|| system("LT")) {
            Axis::Latitude { system, projection }
        } else {
            Axis::Other
        }
    }
}

/// How intermediate world coordinates turn into world coordinates
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Projection {
    Linear,
    Tangent { latitude_first: bool },
}

impl Projection {
    fn from_types(ctype1: &str, ctype2: &str) -> Result<Self> {
        let unsupported = || {
            IoError::UnsupportedFormat(format!(
                "World coordinate types '{ctype1}', '{ctype2}': only linear axes and the TAN \
                 projection are supported"
            ))
        };
        let (longitude, latitude, latitude_first) = match (Axis::parse(ctype1), Axis::parse(ctype2))
        {
            (Axis::Linear, Axis::Linear) => return Ok(Projection::Linear),
            (
                Axis::Longitude { system, projection },
                Axis::Latitude {
                    system: system2,
                    projection: projection2,
                },
            ) => ((system, projection), (system2, projection2), false),
            (
                Axis::Latitude { system, projection },
                Axis::Longitude {
                    system: system2,
                    projection: projection2,
                },
            ) => ((system2, projection2), (system, projection), true),
            _ => return Err(unsupported()),
        };
        if longitude == latitude && longitude.1 == "TAN" {
            Ok(Projection::Tangent { latitude_first })
        } else {
            Err(unsupported())
        }
    }
}

type Matrix = [[f64; 2]; 2];

fn apply(matrix: &Matrix, x: f64, y: f64) -> (f64, f64) {
    (
        matrix[0][0] * x + matrix[0][1] * y,
        matrix[1][0] * x + matrix[1][1] * y,
    )
}

fn invert(matrix: &Matrix) -> Option<Matrix> {
    let [[a, b], [c, d]] = *matrix;
    // Dividing by the largest element keeps the determinant of a matrix with
    // tiny pixel scales from underflowing.
    let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    let (a, b, c, d) = (a / scale, b / scale, c / scale, d / scale);
    let determinant = (a * d - b * c) * scale;
    let inverse = [
        [d / determinant, -b / determinant],
        [-c / determinant, a / determinant],
    ];
    inverse
        .iter()
        .flatten()
        .all(|element| element.is_finite())
        .then_some(inverse)
}

/// Rotate intermediate coordinates such that the native longitude of the
/// celestial pole changes by `angle` degrees. For a zenithal projection such as
/// TAN the two are equivalent (paper II, equations 14 and 15).
fn rotate(angle: f64, latitude_first: bool, matrix: &Matrix) -> Matrix {
    // Exact for the multiples of 90 degrees.
    let (sin, cos) = match angle.rem_euclid(360.0) {
        0.0 => (0.0, 1.0),
        90.0 => (1.0, 0.0),
        180.0 => (0.0, -1.0),
        270.0 => (-1.0, 0.0),
        other => other.to_radians().sin_cos(),
    };
    let (lon, lat) = if latitude_first { (1, 0) } else { (0, 1) };
    let mut rotated = *matrix;
    for column in 0..2 {
        rotated[lon][column] = cos * matrix[lon][column] - sin * matrix[lat][column];
        rotated[lat][column] = sin * matrix[lon][column] + cos * matrix[lat][column];
    }
    rotated
}

/// Degrees per unit of a celestial axis
fn degrees_per_unit(header: &FitsHeader, keyword: &str) -> Result<f64> {
    match header.optional_string(keyword)?.as_deref().map(str::trim) {
        None | Some("" | "deg" | "degree" | "degrees") => Ok(1.0),
        Some("arcmin") => Ok(1.0 / 60.0),
        Some("arcsec") => Ok(1.0 / 3600.0),
        Some("mas") => Ok(1.0 / 3_600_000.0),
        Some("rad") => Ok(1f64.to_degrees()),
        Some(unit) => Err(IoError::UnsupportedFormat(format!(
            "Unit {keyword} = '{unit}' of a celestial axis"
        ))),
    }
}

/// Read `<prefix>i_j`. `None` if the header has none of the four elements;
/// otherwise missing elements are taken from `default`.
fn linear_matrix(header: &FitsHeader, prefix: &str, default: Matrix) -> Result<Option<Matrix>> {
    let mut matrix = default;
    let mut found = false;
    for (i, row) in matrix.iter_mut().enumerate() {
        for (j, element) in row.iter_mut().enumerate() {
            if let Some(value) = header.optional_f64(&format!("{prefix}{}_{}", i + 1, j + 1))? {
                *element = value;
                found = true;
            }
        }
        for j in 3..=9 {
            let keyword = format!("{prefix}{}_{j}", i + 1);
            if header.optional_f64(&keyword)?.is_some_and(|v| v != 0.0) {
                return Err(IoError::UnsupportedFormat(format!(
                    "{keyword} couples the image plane to axis {j}"
                )));
            }
        }
    }
    Ok(found.then_some(matrix))
}

/// Native longitude of the celestial pole if the header does not give it
/// (paper II, section 2.2): the native latitude of the reference point of a
/// zenithal projection is 90 degrees.
fn default_lonpole(latitude: f64) -> f64 {
    if latitude >= 90.0 {
        0.0
    } else {
        180.0
    }
}

/// `LONPOLE`, or its synonym `PV1_3` on the longitude axis. Other `PVi_m` do
/// not belong to TAN; some programs use them for distortions, which must not be
/// dropped silently.
fn lonpole(header: &FitsHeader, longitude_axis: usize) -> Result<Option<f64>> {
    for axis in 1..=2 {
        for m in 0..=39 {
            let keyword = format!("PV{axis}_{m}");
            let is_pole = axis == longitude_axis && (m == 3 || m == 4);
            if !is_pole && header.optional_f64(&keyword)?.is_some_and(|v| v != 0.0) {
                return Err(IoError::UnsupportedFormat(format!(
                    "Projection parameter {keyword}"
                )));
            }
        }
    }
    match header.optional_f64(&format!("PV{longitude_axis}_3"))? {
        Some(value) => Ok(Some(value)),
        None => header.optional_f64("LONPOLE"),
    }
}

impl WCSTransform {
    /// Create WCS transform from FITS header
    ///
    /// The linear part may be given as `CDi_j`, as `PCi_j` with `CDELTi`, or as
    /// `CDELTi` with `CROTA2` (`CROTA1` if the first axis is the latitude);
    /// everything but plain `CDELTi` ends up in `cd_matrix`. Axes without
    /// `CTYPE` are linear. `LONPOLE` is taken into account. A projection other
    /// than TAN, distortions, and a singular matrix are errors.
    pub fn from_fitsheader(header: &FitsHeader) -> Result<Self> {
        let number = |keyword: &str, default: f64| -> Result<f64> {
            let value = header.optional_f64(keyword)?.unwrap_or(default);
            if value.is_finite() {
                Ok(value)
            } else {
                Err(IoError::ParseError(format!("{keyword} is out of range")))
            }
        };
        let ctype1 = header.optional_string("CTYPE1")?.unwrap_or_default();
        let ctype2 = header.optional_string("CTYPE2")?.unwrap_or_default();
        let projection = Projection::from_types(&ctype1, &ctype2)?;
        let latitude_first = projection
            == Projection::Tangent {
                latitude_first: true,
            };

        let mut crval1 = number("CRVAL1", 0.0)?;
        let mut crval2 = number("CRVAL2", 0.0)?;
        let mut cdelt1 = number("CDELT1", 1.0)?;
        let mut cdelt2 = number("CDELT2", 1.0)?;

        let cd = linear_matrix(header, "CD", [[0.0; 2]; 2])?;
        let pc = linear_matrix(header, "PC", [[1.0, 0.0], [0.0, 1.0]])?;
        let rotation = number(if latitude_first { "CROTA1" } else { "CROTA2" }, 0.0)?;
        let mut matrix = match (cd, pc) {
            (Some(_), Some(_)) => {
                return Err(IoError::ParseError(
                    "The header has both CDi_j and PCi_j".to_string(),
                ))
            }
            (Some(cd), None) => {
                // CDELT is obsolete next to CD. The fields get the pixel scales,
                // with the sign of the usual orientation.
                let determinant = cd[0][0] * cd[1][1] - cd[0][1] * cd[1][0];
                cdelt1 = cd[0][0].hypot(cd[1][0]).copysign(determinant);
                cdelt2 = cd[0][1].hypot(cd[1][1]);
                Some(cd)
            }
            (None, Some(pc)) => Some([
                [cdelt1 * pc[0][0], cdelt1 * pc[0][1]],
                [cdelt2 * pc[1][0], cdelt2 * pc[1][1]],
            ]),
            (None, None) if rotation != 0.0 => {
                // Paper II, equation 189: CROTA is applied after the scaling.
                Some(if latitude_first {
                    let (sin, cos) = rotation.to_radians().sin_cos();
                    [[cdelt1 * cos, cdelt2 * sin], [-cdelt1 * sin, cdelt2 * cos]]
                } else {
                    let (sin, cos) = rotation.to_radians().sin_cos();
                    [[cdelt1 * cos, -cdelt2 * sin], [cdelt1 * sin, cdelt2 * cos]]
                })
            }
            (None, None) => None,
        };

        if let Projection::Tangent { .. } = projection {
            if [
                "A_ORDER", "B_ORDER", "CPDIS1", "CPDIS2", "D2IMDIS1", "D2IMDIS2",
            ]
            .iter()
            .any(|keyword| header.has_keyword(keyword))
            {
                return Err(IoError::UnsupportedFormat(
                    "FITS image distortions".to_string(),
                ));
            }

            let unit1 = degrees_per_unit(header, "CUNIT1")?;
            let unit2 = degrees_per_unit(header, "CUNIT2")?;
            crval1 *= unit1;
            crval2 *= unit2;
            cdelt1 *= unit1;
            cdelt2 *= unit2;
            if let Some(matrix) = &mut matrix {
                matrix[0] = matrix[0].map(|element| element * unit1);
                matrix[1] = matrix[1].map(|element| element * unit2);
            }

            let latitude = if latitude_first { crval1 } else { crval2 };
            if latitude.abs() > 90.0 {
                return Err(IoError::ParseError(format!(
                    "Reference latitude {latitude} is outside of -90..=90 degrees"
                )));
            }
            let default_pole = default_lonpole(latitude);
            let pole = lonpole(header, if latitude_first { 2 } else { 1 })?.unwrap_or(default_pole);
            if pole != default_pole {
                let current = matrix.unwrap_or([[cdelt1, 0.0], [0.0, cdelt2]]);
                matrix = Some(rotate(default_pole - pole, latitude_first, &current));
            }
        }

        let transform = Self {
            crval1,
            crval2,
            crpix1: number("CRPIX1", 0.0)?,
            crpix2: number("CRPIX2", 0.0)?,
            cdelt1,
            cdelt2,
            cd_matrix: matrix,
            ctype1,
            ctype2,
        };
        if invert(&transform.matrix()).is_none() {
            return Err(IoError::ParseError(
                "The linear transformation of the world coordinates is singular".to_string(),
            ));
        }
        Ok(transform)
    }

    fn matrix(&self) -> Matrix {
        self.cd_matrix
            .unwrap_or([[self.cdelt1, 0.0], [0.0, self.cdelt2]])
    }

    /// Convert pixel coordinates to world coordinates
    ///
    /// For celestial axes the longitude is within `0..360` degrees. The result
    /// is NaN if `ctype1` and `ctype2` name an unsupported projection.
    pub fn pixel_to_world(&self, px: f64, py: f64) -> (f64, f64) {
        let (x, y) = apply(&self.matrix(), px - self.crpix1, py - self.crpix2);
        match Projection::from_types(&self.ctype1, &self.ctype2) {
            Ok(Projection::Linear) => (self.crval1 + x, self.crval2 + y),
            Ok(Projection::Tangent {
                latitude_first: false,
            }) => tangent_to_sky(x, y, self.crval1, self.crval2),
            Ok(Projection::Tangent {
                latitude_first: true,
            }) => {
                let (lon, lat) = tangent_to_sky(y, x, self.crval2, self.crval1);
                (lat, lon)
            }
            Err(_) => (f64::NAN, f64::NAN),
        }
    }

    /// Convert world coordinates to pixel coordinates
    ///
    /// The result is NaN for a position that the projection cannot show, i.e.
    /// one that is 90 degrees or more from the reference position, for an
    /// unsupported projection, and for a singular transformation matrix.
    pub fn world_to_pixel(&self, ra: f64, dec: f64) -> (f64, f64) {
        let intermediate = match Projection::from_types(&self.ctype1, &self.ctype2) {
            Ok(Projection::Linear) => Some((ra - self.crval1, dec - self.crval2)),
            Ok(Projection::Tangent {
                latitude_first: false,
            }) => sky_to_tangent(ra, dec, self.crval1, self.crval2),
            Ok(Projection::Tangent {
                latitude_first: true,
            }) => sky_to_tangent(dec, ra, self.crval2, self.crval1).map(|(x, y)| (y, x)),
            Err(_) => None,
        };
        match intermediate.zip(invert(&self.matrix())) {
            Some(((x, y), inverse)) => {
                let (dx, dy) = apply(&inverse, x, y);
                (self.crpix1 + dx, self.crpix2 + dy)
            }
            None => (f64::NAN, f64::NAN),
        }
    }
}

/// With the default `LONPOLE` x points east and y points north, except for a
/// reference position at the north pole, where the plane is turned by 180 degrees.
fn plane_orientation(lat0: f64) -> f64 {
    if default_lonpole(lat0) == 0.0 {
        -1.0
    } else {
        1.0
    }
}

/// Gnomonic projection, from the tangent plane to the sphere. All arguments and
/// results are in degrees.
///
/// This combines equations 2, 14, 15 and 55 of paper II: the plane touches the
/// unit sphere at (lon0, lat0), so a point is the vector `r0 + x east + y north`.
fn tangent_to_sky(x: f64, y: f64, lon0: f64, lat0: f64) -> (f64, f64) {
    let orientation = plane_orientation(lat0);
    let (x, y) = (
        (x * orientation).to_radians(),
        (y * orientation).to_radians(),
    );
    let (sin0, cos0) = lat0.to_radians().sin_cos();
    let radial = cos0 - y * sin0;
    let lon = lon0 + x.atan2(radial).to_degrees();
    let lat = (sin0 + y * cos0).atan2(x.hypot(radial)).to_degrees();
    let lon = lon.rem_euclid(360.0);
    // `rem_euclid` rounds tiny negative numbers to 360.
    (if lon >= 360.0 { 0.0 } else { lon }, lat)
}

/// Inverse of [`tangent_to_sky`]; `None` for positions that are not in front of
/// the tangent plane.
fn sky_to_tangent(lon: f64, lat: f64, lon0: f64, lat0: f64) -> Option<(f64, f64)> {
    let orientation = plane_orientation(lat0);
    let (sin0, cos0) = lat0.to_radians().sin_cos();
    let (sin, cos) = lat.to_radians().sin_cos();
    let (sin_lon, cos_lon) = (lon - lon0).to_radians().sin_cos();
    let towards = sin0 * sin + cos0 * cos * cos_lon;
    if lat.abs() > 90.0 || towards <= 1e-15 {
        return None;
    }
    let x = cos * sin_lon / towards;
    let y = (cos0 * sin - sin0 * cos * cos_lon) / towards;
    Some((x.to_degrees() * orientation, y.to_degrees() * orientation))
}
