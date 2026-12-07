//! Regularized incomplete gamma functions in `f64` — the one kernel behind
//! `scirs2-special`'s `gammainc` family, the Gamma / chi-square distributions
//! of `scirs2-stats`, and every chi-square tail probability in the workspace.
//!
//! SciPy-named entry points:
//!
//! * [`gammainc`] — `P(a, x)`, the regularized lower incomplete gamma function;
//! * [`gammaincc`] — `Q(a, x) = 1 - P(a, x)`, computed directly (never as
//!   `1 - P` where `Q` is the small one);
//! * [`gammaincinv`] / [`gammainccinv`] — their inverses in `x`;
//! * [`chi2_sf`] / [`chi2_cdf`] — the chi-square tails `Q(df/2, x/2)` and
//!   `P(df/2, x/2)`;
//! * [`chi2_isf`] / [`chi2_ppf`] — the chi-square quantiles (critical values).
//!
//! Building blocks (the standardized Gamma(a, 1) variable `z`):
//!
//! * [`ln_gamma_prefix`] — `ln(z^a e^{-z} / Γ(a))`, the common factor of the
//!   density and of both incomplete gamma tails, evaluated without the
//!   catastrophic cancellation of `a ln z - z - lnΓ(a)` for large `a`.
//! * [`regularized_gamma`] — the pair `(P(a, z), Q(a, z))`, each computed
//!   directly where it is the smaller of the two (series for `P`, continued
//!   fraction for `Q`), so the upper tail keeps full relative accuracy instead
//!   of being formed as `1 - P`.
//! * [`standard_density`] — the Gamma(a, 1) density.
//! * [`standard_quantile`] — the inverse of either tail: a safeguarded Newton
//!   iteration on the logarithm of the tail probability, stepping
//!   multiplicatively in `z`, inside a bracket with bisection fallback and a
//!   relative stopping rule.
//!
//! Two regimes get dedicated formulas:
//!
//! * small shapes (`a < 0.25`, `z < a + 1`): `Q` is summed directly from
//!   `Q = -expm1(a ln z - lnΓ(1 + a)) - z^a / Γ(a) * sum_{n>=1} (-z)^n /
//!   (n! (a + n))` (DLMF 8.7.3; SciPy's `igamc_series`) instead of `1 - P`,
//!   which keeps only `eps / Q` relative accuracy when `Q ~ a`;
//! * large shapes (`a >= 100`, `|z - a| <= 0.4 a`): Temme's uniform
//!   asymptotic expansion (DLMF 8.12.3–8.12.10, as in SciPy's `igam` and
//!   Boost's `igamma_temme_large`) with 25 x 25 coefficients, so the cost is
//!   bounded for every shape instead of growing like `sqrt(a)`.
//!
//! The exponent `a (ln(1 + t) - t)`, `t = (z - a) / a`, shared by the
//! density prefix and the Temme expansion is carried in double-double — its
//! three leading terms exactly, and away from the mode after a power of two
//! has been split off `z` — so tails such as `1e-100` at shape `1e15`, or
//! `1e-286` half a shape away from the mode, keep full relative accuracy.
//! Every iterative loop reports non-convergence as NaN (never a partial
//! sum). Shapes up to the largest double keep the right limits; a shape
//! that is not finite and positive gives NaN.
//!
//! Accuracy against mpmath, on the reference tables
//! (`scirs2-stats/tests/data/gamma_reference.json`,
//! `scirs2-special/tests/data/gammainc_reference.json`) and on 8,000 random
//! arguments with shapes from 1e-300 to 1e15 and both tails down to the
//! underflow threshold: `P` and `Q` within 2e-14 relative (worst found:
//! 1.8e-14 next to the small-shape switch at `a = 0.25`, 1.0e-14 in tails
//! below 1e-100). The inverses reproduce their probability to a few ulps and
//! are within 2e-14 in `x` except where the quantile itself is
//! ill-conditioned (shapes below about 0.02 with `x` below 1e-100: up to
//! 3e-13 at a condition number of 600).

use super::erf::{mills_ratio, norm_isf, norm_ppf};

/// `Γ(a)` (`libm::tgamma`, < 1 ulp).
#[inline]
fn gamma(a: f64) -> f64 {
    libm::tgamma(a)
}

/// `ln Γ(a)` for `a > 0` (`libm::lgamma`, < 1 ulp).
#[inline]
fn ln_gamma(a: f64) -> f64 {
    libm::lgamma(a)
}

/// Error-free sum: `a + b = s + e` exactly.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Error-free product: `a * b = p + e` exactly (FMA).
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, libm::fma(a, b, -p))
}

/// `ln 2 = LN_2_HI + LN_2_LO`; the high part has 21 trailing zero bits, so
/// its product with an integer below 2^21 is exact (fdlibm's split).
const LN_2_HI: f64 = 6.931_471_803_691_238_164_90e-01;
const LN_2_LO: f64 = 1.908_214_929_270_587_700_02e-10;

/// `ln(sqrt(2π))`.
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;

/// Shape above which the Stirling-series path of [`ln_gamma_prefix`] is used.
const STIRLING_SHAPE_MIN: f64 = 10.0;

/// Stirling-formula error term `lnΓ(a) - [(a - 1/2) ln a - a + ln sqrt(2π)]`
/// for `a >= 10`, from its asymptotic series (truncation error below 1e-17 at
/// `a = 10`).
fn stirling_error(a: f64) -> f64 {
    // Coefficients B_{2k} / (2k (2k - 1)) for k = 1..8.
    const COEFFS: [f64; 8] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360_360.0,
        1.0 / 156.0,
        -3617.0 / 122_400.0,
    ];
    let inv = 1.0 / a;
    let inv2 = inv * inv;
    let mut sum = 0.0;
    for coeff in COEFFS.iter().rev() {
        sum = sum * inv2 + coeff;
    }
    sum * inv
}

/// `1 / sqrt(2π)`.
const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Euler–Mascheroni constant.
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// Shapes below this use the direct small-shape upper tail when `z < a + 1`.
const SMALL_SHAPE_MAX: f64 = 0.25;

/// Shape from which Temme's expansion is used near the mode.
const TEMME_SHAPE_MIN: f64 = 100.0;

/// Temme's expansion is used for `|z - a| <= TEMME_SIGMA_MAX * a`.
const TEMME_SIGMA_MAX: f64 = 0.4;

/// Below this log-prefix the smaller tail underflows (the series sum and
/// the continued fraction are both bounded far from the mode), so it is 0.
const LN_PREFIX_UNDERFLOW: f64 = -800.0;

/// Hard cap on series / continued-fraction terms; reaching it yields NaN.
const MAX_TERMS: usize = 1_000_000;

/// Taylor coefficients `(-1)^k ζ(k) / k`, `k = 2..40`, of `lnΓ(1 + a) + γ a`
/// (computed with mpmath at 50 digits).
const LGAM1P_COEFFS: [f64; 39] = [
    0.8224670334241132,
    -0.40068563438653143,
    0.27058080842778454,
    -0.20738555102867398,
    0.1695571769974082,
    -0.1440498967688461,
    0.12550966952474304,
    -0.11133426586956469,
    0.1000994575127818,
    -0.09095401714582904,
    0.083353840546109,
    -0.0769325164113522,
    0.07143294629536133,
    -0.06666870588242046,
    0.06250095514121304,
    -0.058823978658684585,
    0.055555767627403614,
    -0.05263167937961666,
    0.05000004769810169,
    -0.047619070330142226,
    0.04545455629320467,
    -0.04347826605304026,
    0.04166666915034121,
    -0.04000000119214014,
    0.03846153903467518,
    -0.037037037312989324,
    0.035714285847333355,
    -0.034482758684919304,
    0.03333333336437758,
    -0.03225806453115042,
    0.03125000000727597,
    -0.030303030306558044,
    0.029411764707594344,
    -0.02857142857226011,
    0.027777777778181998,
    -0.027027027027223673,
    0.02631578947377995,
    -0.025641025641072283,
    0.025000000000022737,
];
/// Coefficients `d[k][n]` of Temme's `C_k(η) = sum_n d[k][n] η^n`
/// (DLMF 8.12.8–8.12.10: `C_0 = 1/μ - 1/η`,
/// `C_k = (1/η) C_{k-1}' + (-1)^k g_k / μ` with `η^2 / 2 = μ - ln(1 + μ)` and
/// `g_k` the coefficients of `Γ*`), derived in
/// exact rational arithmetic (Python `fractions`) and rounded once; they
/// agree with SciPy's `igam.h` table.
const TEMME_D: [[f64; 25]; 25] = [
    [
        -0.3333333333333333,
        0.08333333333333333,
        -0.014814814814814815,
        0.0011574074074074073,
        0.0003527336860670194,
        -0.0001787551440329218,
        3.919263178522438e-05,
        -2.185448510679992e-06,
        -1.85406221071516e-06,
        8.296711340953087e-07,
        -1.7665952736826078e-07,
        6.707853543401498e-09,
        1.0261809784240309e-08,
        -4.382036018453353e-09,
        9.14769958223679e-10,
        -2.5514193994946248e-11,
        -5.830772132550426e-11,
        2.4361948020667415e-11,
        -5.0276692801141755e-12,
        1.1004392031956135e-13,
        3.371763262400985e-13,
        -1.392388722418162e-13,
        2.8534893807047445e-14,
        -5.139111834242572e-16,
        -1.9752288294349442e-15,
    ],
    [
        -0.001851851851851852,
        -0.003472222222222222,
        0.0026455026455026454,
        -0.0009902263374485596,
        0.00020576131687242798,
        -4.018775720164609e-07,
        -1.8098550334489977e-05,
        7.64916091608111e-06,
        -1.6120900894563446e-06,
        4.647127802807434e-09,
        1.378633446915721e-07,
        -5.752545603517705e-08,
        1.1951628599778148e-08,
        -1.7543241719747647e-11,
        -1.0091543710600413e-09,
        4.162792991842583e-10,
        -8.56390702649298e-11,
        6.067215101604758e-14,
        7.1624989648114856e-12,
        -2.933186643771437e-12,
        5.996696365683689e-13,
        -2.1671786527323313e-16,
        -4.978339972369262e-14,
        2.0291628823713425e-14,
        -4.13125571381061e-15,
    ],
    [
        0.004133597883597883,
        -0.0026813271604938273,
        0.0007716049382716049,
        2.0093878600823047e-06,
        -0.0001073665322636516,
        5.2923448829120125e-05,
        -1.2760635188618728e-05,
        3.423578734096138e-08,
        1.3721957309062934e-06,
        -6.298992138380055e-07,
        1.4280614206064242e-07,
        -2.0477098421990866e-10,
        -1.409252991086752e-08,
        6.228974084922022e-09,
        -1.3670488396617114e-09,
        9.428356159014678e-13,
        1.2872252400089318e-10,
        -5.5645956134363323e-11,
        1.197593554636698e-11,
        -4.1689782251838634e-15,
        -1.0940640427884595e-12,
        4.662239946390136e-13,
        -9.905105763906907e-14,
        1.8931876768373515e-17,
        8.859221872591127e-15,
    ],
    [
        0.0006494341563786008,
        0.00022947209362139917,
        -0.0004691894943952557,
        0.00026772063206283885,
        -7.561801671883977e-05,
        -2.396505113867297e-07,
        1.1082654115347302e-05,
        -5.6749528269915965e-06,
        1.4230900732435883e-06,
        -2.7861080291528143e-11,
        -1.6958404091930278e-07,
        8.099464905388083e-08,
        -1.9111168485973655e-08,
        2.3928620439808118e-12,
        2.0620131815488797e-09,
        -9.460496661855133e-10,
        2.1541049775774907e-10,
        -1.388823336813903e-14,
        -2.1894761681963938e-11,
        9.790998951171684e-12,
        -2.178219188018096e-12,
        6.208819573407901e-17,
        2.126978363279737e-13,
        -9.344688791517433e-14,
        2.045367122678285e-14,
    ],
    [
        -0.0008618882909167117,
        0.0007840392217200666,
        -0.0002990724803031902,
        -1.4638452578843418e-06,
        6.641498215465122e-05,
        -3.968365047179435e-05,
        1.1375726970678419e-05,
        2.507497226237533e-10,
        -1.6954149536558305e-06,
        8.907507532205309e-07,
        -2.292934834000805e-07,
        2.956794137544049e-11,
        2.8865829742708783e-08,
        -1.4189739437803219e-08,
        3.4463580499464896e-09,
        -2.3024517174528067e-13,
        -3.9409233028046403e-10,
        1.86023389685045e-10,
        -4.356323005056618e-11,
        1.278600101629623e-15,
        4.67927502665792e-12,
        -2.149246470613483e-12,
        4.908815614809652e-13,
        -6.33859148489156e-18,
        -5.045332069080094e-14,
    ],
    [
        -0.00033679855336635813,
        -6.972813758365857e-05,
        0.0002772753244959392,
        -0.00019932570516188847,
        6.797780477937208e-05,
        1.419062920643967e-07,
        -1.3594048189768693e-05,
        8.018470256334202e-06,
        -2.291481176508095e-06,
        -3.252473551298454e-10,
        3.4652846491085265e-07,
        -1.8447187191171344e-07,
        4.8240967037894184e-08,
        -1.7989466721743514e-14,
        -6.306194500013523e-09,
        3.162417628774568e-09,
        -7.840924253697429e-10,
        5.192679165254041e-15,
        9.358944242306784e-11,
        -4.513426216163278e-11,
        1.0799129993116828e-11,
        -3.661886712685252e-17,
        -1.210902069055155e-12,
        5.680743584990564e-13,
        -1.3249659916340829e-13,
    ],
    [
        0.0005313079364639922,
        -0.0005921664373536939,
        0.0002708782096718045,
        7.902353232660328e-07,
        -8.153969367561969e-05,
        5.61168275310625e-05,
        -1.8329116582843375e-05,
        -3.0796134506033047e-09,
        3.465155368803609e-06,
        -2.0291327396058603e-06,
        5.788792863149004e-07,
        2.338630673826657e-13,
        -8.828600746330484e-08,
        4.7435958880408125e-08,
        -1.2545415020710383e-08,
        8.649648858010293e-14,
        1.6846058979264062e-09,
        -8.575492823577594e-10,
        2.1598224929232125e-10,
        -7.613230520476153e-16,
        -2.6639822008536144e-11,
        1.3065700536611057e-11,
        -3.1799163902367977e-12,
        4.710976121367431e-18,
        3.6902800842763465e-13,
    ],
    [
        0.00034436760689237765,
        5.171790908260592e-05,
        -0.00033493161081142234,
        0.0002812695154763237,
        -0.00010976582244684731,
        -1.2741009095484485e-07,
        2.7744451511563645e-05,
        -1.8263488805711332e-05,
        5.7876949497350525e-06,
        4.93875893393627e-10,
        -1.0595367014026043e-06,
        6.166714376110408e-07,
        -1.7562973359060463e-07,
        -1.297447328701544e-12,
        2.695423606288966e-08,
        -1.4578352908731272e-08,
        3.887645959386175e-09,
        -3.881002251019412e-17,
        -5.327994173877286e-10,
        2.7437977643314844e-10,
        -6.995796092070568e-11,
        2.589986387486848e-17,
        8.856689099669639e-12,
        -4.403168815871311e-12,
        1.0865561947091654e-12,
    ],
    [
        -0.0006526239185953094,
        0.0008394987206720873,
        -0.000438297098541721,
        -6.969091458420552e-07,
        0.00016644846642067547,
        -0.00012783517679769218,
        4.629953263691304e-05,
        4.557909867922708e-09,
        -1.0595271125805195e-05,
        6.783342904865167e-06,
        -2.1075476666258803e-06,
        -1.7213731432817144e-11,
        3.773587741611098e-07,
        -2.1867506700122867e-07,
        6.220228804018927e-08,
        6.597703826733e-16,
        -9.590386497425686e-09,
        5.213214492280807e-09,
        -1.3991589583935709e-09,
        5.382058999060575e-16,
        1.9484714275467745e-10,
        -1.0127287556389682e-10,
        2.6077347197254926e-11,
        -5.090418699993299e-18,
        -3.3721464474854593e-12,
    ],
    [
        -0.0005967612901927463,
        -7.204895416020011e-05,
        0.0006782308837667328,
        -0.0006401475260262758,
        0.00027750107634328704,
        1.819700838046515e-07,
        -8.479507117068503e-05,
        6.105192082501531e-05,
        -2.1073920183404862e-05,
        -8.858589014125599e-10,
        4.5284535953805374e-06,
        -2.8427815022504407e-06,
        8.708234177864641e-07,
        3.6886101871706966e-12,
        -1.534469519070206e-07,
        8.862466778790695e-08,
        -2.5184812301826817e-08,
        -1.0225912098215092e-14,
        3.896947075815478e-09,
        -2.1267304792235634e-09,
        5.737013552805138e-10,
        -1.8877498501697116e-19,
        -8.093153869465787e-11,
        4.23827232834492e-11,
        -1.1002224534207725e-11,
    ],
    [
        0.0013324454494800656,
        -0.0019144384985654776,
        0.0011089369134596636,
        9.9324041226423e-07,
        -0.0005087450129309319,
        0.00042735056665392886,
        -0.00016858853767910798,
        -8.1301893922785e-09,
        4.5284402370562144e-05,
        -3.127053674781734e-05,
        1.044986828530338e-05,
        4.8435226265680926e-11,
        -2.148256587345626e-06,
        1.329369701097492e-06,
        -4.029569309210103e-07,
        -1.756787766632329e-13,
        7.014504316366825e-08,
        -4.040787734999483e-08,
        1.1474026743371964e-08,
        3.964274685356394e-18,
        -1.7804938269892715e-09,
        9.748026254873165e-10,
        -2.6405338676507616e-10,
        5.79487516340376e-18,
        3.764774955354384e-11,
    ],
    [
        0.001579727660730835,
        0.00016251626278391583,
        -0.0020633421035543276,
        0.00213896861856891,
        -0.0010108559391263003,
        -3.99127055299192e-07,
        0.0003623502508476469,
        -0.00028143901463712157,
        0.00010449513336495887,
        2.12114184918303e-09,
        -2.5779417251947842e-05,
        1.7281818956040464e-05,
        -5.641377387290428e-06,
        -1.1024320105776174e-11,
        1.1223224418895174e-06,
        -6.869339637952674e-07,
        2.0653236975414888e-07,
        4.6714772409838506e-14,
        -3.5609886164949055e-08,
        2.0470855345905963e-08,
        -5.809173863328336e-09,
        -1.3328212875828647e-16,
        9.035460439133513e-10,
        -4.959878251733084e-10,
        1.3481607129399748e-10,
    ],
    [
        -0.004072512119514016,
        0.00640336283380807,
        -0.004041016108167662,
        -2.1837328028662328e-06,
        0.002174044180125464,
        -0.001970044051841889,
        0.0008359546974796246,
        1.9445447567109655e-08,
        -0.000257793871204217,
        0.00019009987368139304,
        -6.769649993743896e-05,
        -1.4440629666426571e-10,
        1.5712512518742267e-05,
        -1.0304008744776894e-05,
        3.304517767401387e-06,
        7.982976024232571e-13,
        -6.4097794149313e-07,
        3.8894624761300054e-07,
        -1.161834764494887e-07,
        -2.8168086305964423e-15,
        1.9878012911297094e-08,
        -1.1407719956357511e-08,
        3.2355857064185554e-09,
        4.1759462466484876e-20,
        -5.042311271810582e-10,
    ],
    [
        -0.0059475779383993,
        -0.0005401647678926045,
        0.00879104135507679,
        -0.009857631558785612,
        0.005013469503102154,
        1.2807521786221875e-06,
        -0.0020626019342754685,
        0.0017109128573523059,
        -0.000676953127141338,
        -6.901154567656214e-09,
        0.00018855128143995903,
        -0.0001339521566349197,
        4.626318303352804e-05,
        4.003423061332135e-11,
        -1.0255652921494033e-05,
        6.612086372797651e-06,
        -2.0913022027253007e-06,
        -2.095177564960382e-13,
        3.975602904199325e-07,
        -2.395621197881589e-07,
        7.118288338214586e-08,
        8.925574871713252e-16,
        -1.2101547235064677e-08,
        6.935061824833439e-09,
        -1.966146445385609e-09,
    ],
    [
        0.01740202778752271,
        -0.02952788094569912,
        0.020045875571402798,
        7.0289515966903405e-06,
        -0.012375421071343148,
        0.011976293444235255,
        -0.0054156038466518525,
        -6.329089339641862e-08,
        0.0018855118129005065,
        -0.001473473274825001,
        0.0005551581009770838,
        5.240683441255066e-10,
        -0.00014357913535784835,
        9.91812932249433e-05,
        -3.346083474947831e-05,
        -3.5755837291098967e-12,
        7.1560851960630075e-06,
        -4.551680262815553e-06,
        1.4236576649271474e-06,
        1.8803149079275236e-14,
        -2.662340389892921e-07,
        1.5950642189595716e-07,
        -4.718751467384107e-08,
        -6.510781264821694e-17,
        7.979509102674677e-09,
    ],
    [
        0.03024912416090589,
        0.0024817436002649977,
        -0.049939134373457025,
        0.05991564300930787,
        -0.03248320760162339,
        -5.721296865210344e-06,
        0.015085251778569354,
        -0.013261324005088445,
        0.0055515262632426145,
        3.026318225703001e-08,
        -0.0017229548406756724,
        0.0012893570099929638,
        -0.00046845138348319875,
        -1.8302599378930445e-10,
        0.00011449739014822654,
        -7.737856522124447e-05,
        2.5625836246985202e-05,
        1.0766165332658074e-12,
        -5.324680928242262e-06,
        3.3496348630644643e-06,
        -1.038125312868401e-06,
        -5.608908533478749e-15,
        1.9150821930676722e-07,
        -1.1418365800203775e-07,
        3.365442520915233e-08,
    ],
    [
        -0.09905102088015905,
        0.17954011706123485,
        -0.12989606383463778,
        -3.1478872752284355e-05,
        0.09051063527684813,
        -0.0928288244111844,
        0.04441211283987781,
        2.7779236316835886e-07,
        -0.017229543805449696,
        0.014182925050891573,
        -0.005621416163374734,
        -2.3959850918638095e-09,
        0.0016029634366079909,
        -0.0011606784674435774,
        0.00041001337768153875,
        1.8365800753181603e-11,
        -9.58442565636559e-05,
        6.364306233776471e-05,
        -2.0762506244890635e-05,
        -1.1806017999805486e-13,
        4.213180823912094e-06,
        -2.6262241337013133e-06,
        8.077062049488396e-07,
        5.996409690563338e-16,
        -1.47297373744462e-07,
    ],
    [
        -0.19994542198219728,
        -0.015056113040026424,
        0.3647023946934849,
        -0.4643519231173355,
        0.26640934719197895,
        3.403826602714719e-05,
        -0.13784338709329624,
        0.1276467178337056,
        -0.056213828755200985,
        -1.7531508854830108e-07,
        0.019235592956768112,
        -0.015088821281095316,
        0.005740185445135012,
        1.0622382710173866e-09,
        -0.0015335082692563998,
        0.0010819320643228215,
        -0.0003737251019394563,
        -6.617090419433389e-12,
        8.42636173809102e-05,
        -5.5150706827484874e-05,
        1.7769536448337793e-05,
        3.879070571006568e-14,
        -3.5351369749902462e-06,
        2.1865832127706725e-06,
        -6.681284949240542e-07,
    ],
    [
        0.7243860850402943,
        -1.3918010932653375,
        1.0654143352413967,
        0.0001876173868950258,
        -0.827055011761527,
        0.8935243334782841,
        -0.44971003995291337,
        -1.6107401567546651e-06,
        0.1923559016527109,
        -0.1659770216004261,
        0.06888222268181433,
        1.391009172443142e-08,
        -0.021469115615086628,
        0.016228980898865892,
        -0.005979601617258422,
        -1.1287468171928069e-10,
        0.001516745111978496,
        -0.0010478634293554165,
        0.00035539072889105875,
        8.162616536150783e-13,
        -7.777301344470886e-05,
        5.029141389162907e-05,
        -1.6035083877747675e-05,
        -5.0260094840152135e-15,
        3.1369106037108428e-06,
    ],
    [
        1.6668949727276812,
        0.1165462765994632,
        -3.3288393225018904,
        4.469232548286404,
        -2.6977693045875806,
        -0.0002600667859891061,
        1.5389017615694538,
        -1.4937962361134611,
        0.6888196463323315,
        1.3077482004532885e-06,
        -0.2576296332559629,
        0.2109767610212545,
        -0.08371440835921982,
        -7.792042747000674e-09,
        0.024267923064833764,
        -0.017813678334552763,
        0.006397033038886307,
        4.9415957307924725e-11,
        -0.0015554602758916928,
        0.0010561196918773697,
        -0.00035277184484116647,
        -3.0939103274354235e-13,
        7.528585452877513e-05,
        -4.8186515801973e-05,
        1.5227272261135095e-05,
    ],
    [
        -6.618829886137293,
        13.397985455142589,
        -10.789350606845145,
        -0.0014352254537875018,
        9.23336945961898,
        -10.456552819547769,
        5.510552602903347,
        1.2024439690699193e-05,
        -2.5762961164755818,
        2.320744274538718,
        -1.0045728797216278,
        -1.0207833106546672e-07,
        0.33975092171169696,
        -0.26720517450758147,
        0.10235252851556788,
        8.430448585452676e-10,
        -0.02799828495925492,
        0.020066274142830732,
        -0.007055436896237373,
        -6.510036896790042e-12,
        0.0016562887995937561,
        -0.0011082898634291512,
        0.0003654545342639166,
        4.504194082820455e-14,
        -7.634011300557932e-05,
    ],
    [
        -17.112706061976095,
        -1.1208044642899115,
        37.131966511885445,
        -52.29827102534896,
        33.058589696624615,
        0.0024791298976198995,
        -20.610894034115258,
        20.886727751455822,
        -10.045703956517746,
        -1.2238783428880736e-05,
        4.077013427422142,
        -3.473667358470283,
        1.4329352617303721,
        7.135612771732799e-08,
        -0.4479725716041533,
        0.34112666076996123,
        -0.12699786335106672,
        -4.5009172627885263e-10,
        0.033125776059235765,
        -0.023274087133486544,
        0.008039999749288682,
        2.9014850241350154e-12,
        -0.0018321627125162138,
        0.001210814074308124,
        -0.00039487195597625305,
    ],
    [
        73.89033153567425,
        -156.80141270402274,
        132.2177542759164,
        0.013692876877323932,
        -123.66496885920151,
        146.2068939106273,
        -80.36558772486529,
        -0.00011259851130717249,
        40.770132196180214,
        -38.210340013274,
        17.195222942763678,
        9.351478525225111e-07,
        -6.271615990956665,
        5.116899906638013,
        -2.0319658125917894,
        -7.68015576927279e-09,
        0.5962639690008922,
        -0.44220765550893937,
        0.1607999949801386,
        6.105452322399745e-11,
        -0.04030757967497879,
        0.02784872370893079,
        -0.00947692694339809,
        -4.5311013227974904e-13,
        0.002105335093633221,
    ],
    [
        212.1683709838252,
        13.107863022633866,
        -496.9828593287175,
        731.2159526696921,
        -482.13821720890815,
        -0.028817248691623405,
        326.1672030294732,
        -343.89340280087987,
        171.9519387080629,
        0.00014038023228364068,
        -75.25941959194343,
        66.51969983809508,
        -28.44751976721878,
        -8.023117747524886e-07,
        9.540223647451496,
        -7.51753014765263,
        2.894399900499762,
        4.980023807118572e-09,
        -0.8061515942879215,
        0.5848231979048016,
        -0.20849239270188827,
        -3.225438491326595e-11,
        0.05052804225167161,
        -0.03441205280628807,
        0.011560069800937042,
    ],
    [
        -989.5964309832236,
        2192.555536090523,
        -1928.3586782723344,
        -0.1592573812157951,
        1956.9985945919989,
        -2407.2514765082165,
        1375.6149959328543,
        0.0012920686502737788,
        -752.5941716166408,
        731.7166873438302,
        -341.37023489099647,
        -1.0517978697205148e-05,
        133.56313092981054,
        -112.76295215735033,
        46.31039839600551,
        8.49948412810344e-08,
        -14.510728696418298,
        11.111640759871898,
        -4.169847853971864,
        -6.787845238126073e-10,
        1.1116169295323557,
        -0.7914772145428005,
        0.277441675222115,
        5.226168222780974e-12,
        -0.06531439992499116,
    ],
];
/// `lnΓ(1 + a)` for `|a| <= 0.25`, accurate relative to its (O(a)) size.
fn ln_gamma_1p(a: f64) -> f64 {
    let mut sum = 0.0;
    for coeff in LGAM1P_COEFFS.iter().rev() {
        sum = sum * a + coeff;
    }
    a * (sum * a - EULER_GAMMA)
}

/// `a (ln(1 + t) - t)` with `t = (z - a) / a`, as a normalized double-double
/// `(hi, lo)`, for `a / 2 <= z <= 2 a` (`|t| <= 1/2`).
///
/// `d = z - a` is exact there (Sterbenz), and with `s = d^2 / (2a)`
///
/// ```text
/// a (ln(1 + t) - t) = -s + d t^2 / 3 - d t^3 / 4 + s g(t),
/// g(t) = sum_{k>=5} (-1)^(k+1) 2 t^(k-2) / k.
/// ```
///
/// The first three terms are formed in double-double (`t` itself as the
/// double-double quotient `d / a`); only the remainder `s g`, at most a few
/// percent of the total for `|t| <= 1/2`, carries the rounding of a plain
/// double series. Summing the whole series in double precision instead costs
/// several ulps of a term that is a third of the total, which shows as
/// 2e-13 in a tail of 1e-200. When `d^2` overflows (shapes beyond the square
/// root of the double range) everything is formed in plain double
/// precision: any representable `z != a` is then astronomically many
/// standard deviations from the mode.
fn scaled_exponent_dd(a: f64, z: f64) -> (f64, f64) {
    let d = z - a;
    let two_a = 2.0 * a;
    let t = d / a;
    let (h, l) = two_prod(d, d);
    if !(h.is_finite() && two_a.is_finite()) {
        let s = t * (0.5 * d);
        let g = alternating_log_series(t, 3);
        return two_sum(-s, s * g);
    }
    // s = d^2 / (2a)
    let s_hi = h / two_a;
    let s_lo = (libm::fma(-s_hi, two_a, h) + l) / two_a;
    // t = d / a
    let t_lo = libm::fma(-t, a, d) / a;
    // t^2
    let (t2_hi, t2_err) = two_prod(t, t);
    let t2_lo = t2_err + 2.0 * t * t_lo;
    // d t^2, then / 3
    let (dt2_hi, dt2_err) = two_prod(d, t2_hi);
    let dt2_lo = dt2_err + d * t2_lo;
    let third_hi = dt2_hi / 3.0;
    let third_lo = (libm::fma(-3.0, third_hi, dt2_hi) + dt2_lo) / 3.0;
    // d t^3 / 4
    let (dt3_hi, dt3_err) = two_prod(dt2_hi, t);
    let dt3_lo = dt3_err + dt2_lo * t + dt2_hi * t_lo;
    let fourth_hi = 0.25 * dt3_hi;
    let fourth_lo = 0.25 * dt3_lo;
    // remainder
    let tail = s_hi * alternating_log_series(t, 5);

    let (sum1, err1) = two_sum(-s_hi, third_hi);
    let (sum2, err2) = two_sum(sum1, -fourth_hi);
    let (sum3, err3) = two_sum(sum2, tail);
    two_sum(sum3, err1 + err2 + err3 - s_lo + third_lo - fourth_lo)
}

/// `sum_{k >= first} (-1)^(k+1) 2 t^(k-2) / k` for `|t| <= 1/2` and an odd
/// `first`: the tail of `2 (ln(1 + t) - t + t^2 / 2) / t^2 = 2t/3 - t^2/2 +
/// 2t^3/5 - ...` from its term of index `first`.
fn alternating_log_series(t: f64, first: u32) -> f64 {
    let mut sum = 0.0;
    let mut power = t.powi(first as i32 - 2);
    let mut k = f64::from(first);
    let mut sign = 1.0;
    while k < 400.0 {
        let term = sign * 2.0 * power / k;
        sum += term;
        if term.abs() <= f64::EPSILON * 0.125 * sum.abs() {
            break;
        }
        power *= t;
        sign = -sign;
        k += 1.0;
    }
    sum
}

/// `ln(z^a e^{-z} / Γ(a))` for `a > 0`, `z > 0`, as a double-double.
///
/// For `a >= 10` this is
/// `a * [ln(1 + t) - t] + ln(a / 2π) / 2 - stirling_error(a)` with
/// `t = (z - a) / a`, which avoids subtracting the two O(a ln a) quantities
/// `a ln z - z` and `lnΓ(a)`; the first term comes from
/// [`scaled_exponent_dd`], directly for `z / a` within a factor `sqrt 2` of
/// one and after splitting a power of two off `z` otherwise.
fn ln_gamma_prefix_dd(a: f64, z: f64) -> (f64, f64) {
    if a < STIRLING_SHAPE_MIN {
        return (a * z.ln() - z - ln_gamma(a), 0.0);
    }
    let rest = 0.5 * (a.ln() - 2.0 * LN_SQRT_2PI) - stirling_error(a);
    let t = (z - a) / a;
    let ratio = z / a;
    if (std::f64::consts::FRAC_1_SQRT_2..=std::f64::consts::SQRT_2).contains(&ratio) {
        let (e_hi, e_lo) = scaled_exponent_dd(a, z);
        let (hi, err) = two_sum(e_hi, rest);
        return two_sum(hi, err + e_lo);
    }
    // Away from the mode, split off a power of two: with z = 2^j z' and
    // u = (z' - a) / a small,
    //   a ln(z / a) - (z - a) = a j ln 2 + a (ln(1 + u) - u) + (z' - z),
    // where the product, the middle term ([`scaled_exponent_dd`]) and the
    // difference are each carried in double-double. The three are of size
    // a and cancel down to the exponent, so forming a (ln(z / a) - t) in
    // plain double precision would lose a * eps absolutely (7e-13 relative
    // in a tail of 1e-286 at a = 6000).
    let j = ratio.log2().round();
    let reduced = libm::scalbn(z, -(j as i32));
    let reducible = j.abs() < 4096.0 && reduced >= 0.5 * a && reduced <= 2.0 * a;
    if !reducible {
        // Not reachable for finite positive arguments; keep the direct form.
        return (a * ((z / a).ln() - t) + rest, 0.0);
    }
    let (log_hi, log_err) = two_prod(a, j * LN_2_HI);
    let (shift_hi, shift_err) = two_sum(reduced, -z);
    let (e_hi, e_lo) = scaled_exponent_dd(a, reduced);
    let (sum1, err1) = two_sum(log_hi, shift_hi);
    let (sum2, err2) = two_sum(sum1, e_hi);
    let (sum3, err3) = two_sum(sum2, rest);
    let (sum4, err4) = two_sum(sum3, a * j * LN_2_LO);
    let lo = err1 + err2 + err3 + err4 + log_err + shift_err + e_lo;
    // Normalized, so that exp(hi) (1 + lo) is exp(hi + lo) to rounding.
    two_sum(sum4, lo)
}

/// `ln(z^a e^{-z} / Γ(a))` (see [`ln_gamma_prefix_dd`]).
pub fn ln_gamma_prefix(a: f64, z: f64) -> f64 {
    let (hi, lo) = ln_gamma_prefix_dd(a, z);
    hi + lo
}

/// `z^a e^{-z} / Γ(a)` itself (not its log).
///
/// Rebuilding a tiny value from its logarithm costs `|ln value| * eps`
/// relative accuracy (~1.5e-13 at 1e-300), so for small shapes the factors
/// are multiplied directly whenever none of them under- or overflows; the
/// double-double log of [`ln_gamma_prefix_dd`] is the fallback and the
/// large-shape route.
pub fn gamma_prefix(a: f64, z: f64) -> f64 {
    if a < STIRLING_SHAPE_MIN {
        let power = z.powf(a);
        let decay = (-z).exp();
        let gamma_a = gamma(a);
        if power.is_normal() && decay.is_normal() && gamma_a.is_normal() {
            let value = power * decay / gamma_a;
            if value.is_normal() {
                return value;
            }
        }
    }
    let (hi, lo) = ln_gamma_prefix_dd(a, z);
    hi.exp() * (1.0 + lo)
}

/// Iteration cap for the series / continued fraction: both need
/// O(sqrt(a)) terms when `z` is close to `a` (only reachable below
/// [`TEMME_SHAPE_MIN`] there); far from the mode far fewer.
fn max_iterations(a: f64) -> usize {
    let estimate = 200.0 + 60.0 * a.sqrt();
    if estimate >= MAX_TERMS as f64 {
        MAX_TERMS
    } else {
        estimate as usize
    }
}

/// Direct upper tail `Q(a, z)` for small `a` and `z < a + 1`
/// (DLMF 8.7.3, SciPy's `igamc_series`):
/// `Q = -expm1(a ln z - lnΓ(1 + a)) - a z^a / Γ(1 + a) * S`,
/// `S = sum_{n>=1} (-z)^n / (n! (a + n))`. Both terms are O(a), so `Q`
/// keeps its relative accuracy however small `a` is. NaN if `S` does not
/// converge.
fn upper_small_shape(a: f64, z: f64) -> f64 {
    let mut factor = 1.0;
    let mut sum = 0.0;
    let mut converged = false;
    let mut n = 1.0_f64;
    while n < 500.0 {
        factor *= -z / n;
        let term = factor / (a + n);
        sum += term;
        if term.abs() <= f64::EPSILON * 0.25 * sum.abs() {
            converged = true;
            break;
        }
        n += 1.0;
    }
    if !converged {
        return f64::NAN;
    }
    let exponent = a * z.ln() - ln_gamma_1p(a);
    -libm::expm1(exponent) - a * exponent.exp() * sum
}

/// Temme's uniform asymptotic expansion for `a >= TEMME_SHAPE_MIN` and
/// `|z - a| <= TEMME_SIGMA_MAX * a`:
/// `Q = erfc(η sqrt(a/2)) / 2 + e^{-a η^2 / 2} / sqrt(2π a) sum_k C_k(η) a^{-k}`
/// and `P = erfc(-η sqrt(a/2)) / 2 - (same sum term)`, where
/// `η = sign(z - a) sqrt(-2 (ln(1 + t) - t))`. The tail on the side of `η`
/// is computed (the smaller one) and the other is its complement. Writing
/// `erfc(|y| / sqrt 2) / 2 = R(|y|) e^{-y^2/2} / sqrt(2π)` (`y = η sqrt a`,
/// `R` the Mills ratio) puts the whole tail behind the one factor
/// `exp(-a η^2 / 2) = exp(a (ln(1 + t) - t))`, taken from its double-double
/// form.
fn temme(a: f64, z: f64) -> (f64, f64) {
    let (e_hi, e_lo) = scaled_exponent_dd(a, z);
    let exponent = e_hi + e_lo;
    if exponent.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if exponent == f64::NEG_INFINITY {
        // Infinitely many standard deviations from the mode.
        return if z >= a { (1.0, 0.0) } else { (0.0, 1.0) };
    }
    let magnitude = (-2.0 * exponent).max(0.0).sqrt();
    let y = if z >= a { magnitude } else { -magnitude };
    let sqrt_a = a.sqrt();
    let eta = y / sqrt_a;

    let mut sum = 0.0;
    let mut a_power = 1.0;
    let mut previous = f64::INFINITY;
    for row in TEMME_D.iter() {
        let mut ck = 0.0;
        for coeff in row.iter().rev() {
            ck = ck * eta + coeff;
        }
        let term = ck * a_power;
        if term.abs() > previous {
            break;
        }
        sum += term;
        if term.abs() <= f64::EPSILON * 0.25 * sum.abs() {
            break;
        }
        previous = term.abs();
        a_power /= a;
    }
    let correction = sum / sqrt_a;
    let factor = e_hi.exp() * (1.0 + e_lo) * FRAC_1_SQRT_2PI;
    let tail = if y >= 0.0 {
        factor * (mills_ratio(y) + correction)
    } else {
        factor * (mills_ratio(-y) - correction)
    };
    if tail.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let tail = tail.min(1.0);
    if y >= 0.0 {
        (1.0 - tail, tail)
    } else {
        (tail, 1.0 - tail)
    }
}

/// Regularized incomplete gamma functions `(P(a, z), Q(a, z))` for finite
/// `a > 0`.
///
/// Near the mode of a large shape Temme's expansion is used. Otherwise `P`
/// is summed from its power series when `z < a + 1` (with `Q` summed
/// directly for small shapes) and `Q` from its Legendre continued fraction
/// (modified Lentz) otherwise; the remaining value is the complement, which
/// is then the larger of the two and loses nothing. A tail whose log-prefix
/// is below -800 underflows and is returned as exactly 0. Non-finite /
/// boundary arguments follow the limits (`z <= 0` gives `(0, 1)`,
/// `z = inf` gives `(1, 0)`, NaN propagates); a series or fraction that does
/// not converge within its term limit gives `(NaN, NaN)`.
pub fn regularized_gamma(a: f64, z: f64) -> (f64, f64) {
    if z.is_nan() || a.is_nan() || a <= 0.0 || a.is_infinite() {
        return (f64::NAN, f64::NAN);
    }
    if z <= 0.0 {
        return (0.0, 1.0);
    }
    if z.is_infinite() {
        return (1.0, 0.0);
    }
    if a >= TEMME_SHAPE_MIN && (z - a).abs() <= TEMME_SIGMA_MAX * a {
        return temme(a, z);
    }
    let lower_side = z < a + 1.0;
    let ln_prefix = ln_gamma_prefix(a, z);
    if ln_prefix < LN_PREFIX_UNDERFLOW {
        return if lower_side { (0.0, 1.0) } else { (1.0, 0.0) };
    }
    let prefix = gamma_prefix(a, z);
    let limit = max_iterations(a);

    if lower_side {
        // P(a, z) = z^a e^{-z} / Γ(a + 1) * sum_{n >= 0} z^n / ((a+1)...(a+n))
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut denom = a;
        let mut converged = false;
        for _ in 0..limit {
            denom += 1.0;
            term *= z / denom;
            sum += term;
            if term <= sum * f64::EPSILON * 0.5 {
                converged = true;
                break;
            }
        }
        if !converged {
            return (f64::NAN, f64::NAN);
        }
        let p = if prefix.is_normal() {
            (prefix / a * sum).min(1.0)
        } else {
            (ln_prefix - a.ln() + sum.ln()).exp().min(1.0)
        };
        if a < SMALL_SHAPE_MAX {
            return (p, upper_small_shape(a, z));
        }
        return (p, 1.0 - p);
    }

    // Q(a, z) = z^a e^{-z} / Γ(a) * 1 / (z + 1 - a - 1(1 - a) / (z + 3 - a - ...))
    const TINY: f64 = 1e-300;
    let mut b = z + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    let mut i = 1.0;
    let mut converged = false;
    for _ in 0..limit {
        let an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() <= f64::EPSILON * 0.5 {
            converged = true;
            break;
        }
        i += 1.0;
    }
    if !converged {
        return (f64::NAN, f64::NAN);
    }
    let q = if prefix.is_normal() {
        (prefix * h).min(1.0)
    } else {
        (ln_prefix + h.ln()).exp().min(1.0)
    };
    (1.0 - q, q)
}

/// Density of Gamma(a, 1) at `z`; `z = 0` follows the SciPy limit
/// (`inf` for `a < 1`, `1` for `a = 1`, `0` for `a > 1`). NaN for a shape
/// that is not finite and positive.
pub fn standard_density(a: f64, z: f64) -> f64 {
    if z.is_nan() || a.is_nan() || a <= 0.0 || a.is_infinite() {
        return f64::NAN;
    }
    if z < 0.0 || z.is_infinite() {
        return 0.0;
    }
    if z == 0.0 {
        return if a < 1.0 {
            f64::INFINITY
        } else if a == 1.0 {
            1.0
        } else {
            0.0
        };
    }
    // z * density(z) = z^a e^{-z} / Γ(a).
    let prefix = gamma_prefix(a, z);
    if prefix.is_normal() {
        let value = prefix / z;
        if value.is_finite() {
            return value;
        }
    }
    (ln_gamma_prefix(a, z) - z.ln()).exp()
}

/// Starting value for [`standard_quantile`]. `p` and `q` are the lower and
/// upper tail probabilities (`p + q = 1`).
fn initial_quantile(a: f64, p: f64, q: f64) -> f64 {
    // Lower tail: P(a, z) ~ z^a / Γ(a + 1) as z -> 0.
    let small_z = ((p.ln() + ln_gamma(a + 1.0)) / a).exp();
    if p <= 0.5 && small_z < 0.5 * (a + 1.0) {
        return small_z;
    }
    if q < 0.5 {
        // Upper tail: Q(a, z) ~ z^(a-1) e^{-z} / Γ(a) as z -> inf, so
        // z = -ln q - lnΓ(a) + (a - 1) ln z; a few fixed-point passes.
        let ln_q = q.ln();
        let ln_gamma_a = ln_gamma(a);
        let mut z = (-ln_q).max(a + 1.0);
        for _ in 0..4 {
            z = -ln_q - ln_gamma_a + (a - 1.0) * z.ln();
            if z.is_nan() || z <= 0.0 {
                break;
            }
        }
        if z.is_finite() && z > 1.5 * a + 3.0 {
            return z;
        }
    }
    // Central region: Wilson–Hilferty cube-root normal approximation.
    let normal = if p <= q { norm_ppf(p) } else { norm_isf(q) };
    let ninth = 1.0 / (9.0 * a);
    let cube_root = 1.0 - ninth + normal * ninth.sqrt();
    let wilson_hilferty = a * cube_root * cube_root * cube_root;
    if wilson_hilferty.is_finite() && wilson_hilferty > 0.0 {
        wilson_hilferty
    } else if small_z.is_finite() && small_z > 0.0 {
        small_z
    } else {
        a
    }
}

/// `ln(f64::MIN_POSITIVE)` = ln 2^-1022, rounded down.
const LN_MIN_NORMAL: f64 = -708.4;

/// Standardized Gamma(a, 1) quantile.
///
/// `p` and `q` are the lower and upper tail probabilities of the target point
/// (`p + q = 1`, both in `(0, 1)`); the smaller of the two must be the exactly
/// known one — it is the one the iteration matches, so an upper-tail quantile
/// for `q = 1e-12` is solved from `q` itself and not from the rounded
/// `1 - q`.
///
/// Iteration: with `T(z)` the selected tail (`P` when `p <= q`, else `Q`), the
/// residual `g = ±(ln T(z) - ln target)` is monotone increasing in `u = ln z`
/// and close to linear in both tails, with derivative
/// `|d ln T / d ln z| = (z^a e^{-z} / Γ(a)) / T(z)`. Each Newton step is
/// applied multiplicatively (`z <- z exp(-g / g')`), which keeps full relative
/// precision even at `z ~ 1e-240` (shape 0.05, p = 1e-12). Every evaluation
/// tightens a bracket `[lo, hi]`; a step that would leave it is replaced by a
/// (geometric) bisection. The iteration stops once the relative step or the
/// relative bracket width is a few ulps; if that does not happen within 400
/// steps (or the forward kernel returns NaN) the result is NaN.
/// A lower-tail quantile below the smallest normal double is returned from
/// its leading term `(p Γ(a + 1))^(1/a)` (0 when it underflows).
pub fn standard_quantile(a: f64, p: f64, q: f64) -> f64 {
    if p.is_nan() || q.is_nan() || a.is_nan() || a <= 0.0 || a.is_infinite() {
        return f64::NAN;
    }
    if p <= 0.0 {
        return 0.0;
    }
    if q <= 0.0 {
        return f64::INFINITY;
    }
    let lower = p <= q;
    let target = if lower { p } else { q };
    let ln_target = target.ln();
    // P(a, z) = z^a / Γ(a + 1) · (1 + O(z)) as z -> 0, so a quantile below
    // the smallest normal double is its leading term exactly (the correction
    // is of relative size z < 1e-307): it is returned as a subnormal, or as 0
    // when it underflows, instead of being iterated on a grid too coarse for
    // the relative stopping rule. For a small shape this happens on the
    // upper side as well (P(1e-5, z) = 0.9 at z = e^(-10536)), so ln p is
    // taken from q there.
    let ln_p = if lower { ln_target } else { (-q).ln_1p() };
    let ln_z = (ln_p + ln_gamma(a + 1.0)) / a;
    if ln_z < LN_MIN_NORMAL {
        return ln_z.exp();
    }

    let mut z = initial_quantile(a, p, q);
    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    let tolerance = 4.0 * f64::EPSILON;

    for _ in 0..400 {
        let (lower_tail, upper_tail) = regularized_gamma(a, z);
        let tail = if lower { lower_tail } else { upper_tail };
        if tail.is_nan() {
            // The forward kernel did not converge: no answer, not a guess.
            return f64::NAN;
        }
        // Residual increasing in z; an underflowed tail is treated as an
        // infinitely large residual of the right sign.
        // ln(tail / target) is taken from the ratio (exact to an ulp near 1)
        // rather than as a difference of two logarithms of size ~700, whose
        // ulp (1e-13) would hide the last digits of a tiny tail.
        let residual = if tail > 0.0 {
            let ratio = tail / target;
            let ln_ratio = if ratio > 0.0 && ratio.is_finite() {
                ratio.ln()
            } else {
                tail.ln() - ln_target
            };
            if lower {
                ln_ratio
            } else {
                -ln_ratio
            }
        } else if lower {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        if residual == 0.0 {
            return z;
        }
        if residual < 0.0 {
            lo = z;
        } else {
            hi = z;
        }

        let mut candidate = f64::NAN;
        if residual.is_finite() {
            let slope = (ln_gamma_prefix(a, z) - tail.ln()).exp();
            if slope.is_finite() && slope > 0.0 {
                let step = (residual / slope).clamp(-50.0, 50.0);
                if step.abs() <= tolerance {
                    return z * (-step).exp();
                }
                candidate = z * (-step).exp();
            }
        }
        let inside = candidate > lo && candidate < hi;
        if !inside {
            candidate = if hi.is_infinite() {
                z * 16.0
            } else if lo == 0.0 {
                z / 16.0
            } else if hi > 2.0 * lo {
                (lo * hi).sqrt()
            } else {
                0.5 * (lo + hi)
            };
        }
        if hi.is_finite() && hi - lo <= tolerance * hi {
            return candidate;
        }
        z = candidate;
    }
    f64::NAN
}

/// Regularized lower incomplete gamma function
/// `P(a, x) = γ(a, x) / Γ(a) = (1 / Γ(a)) ∫₀ˣ t^(a-1) e^(-t) dt`.
///
/// Conventions (SciPy's `gammainc`): `a > 0`, `x >= 0`; `P(a, 0) = 0`,
/// `P(a, inf) = 1`; `P(0, x) = 1` for `x > 0`; NaN for `a < 0`, `x < 0`,
/// `P(0, 0)` and NaN arguments.
///
/// ```
/// use scirs2_core::numeric::gammainc::gammainc;
/// // P(1, x) = 1 - e^(-x)
/// assert!((gammainc(1.0, 2.0) - (1.0 - (-2.0f64).exp())).abs() < 1e-15);
/// ```
pub fn gammainc(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a < 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 {
        return if x > 0.0 { 1.0 } else { f64::NAN };
    }
    if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 0.0 };
    }
    regularized_gamma(a, x).0
}

/// Regularized upper incomplete gamma function
/// `Q(a, x) = Γ(a, x) / Γ(a) = 1 - P(a, x)`, with full relative accuracy in
/// the upper tail (`Q(5, 100) = 1.6e-37`, not 0).
///
/// Conventions (SciPy's `gammaincc`): `a > 0`, `x >= 0`; `Q(a, 0) = 1`,
/// `Q(a, inf) = 0`; `Q(0, x) = 0` for `x > 0`; NaN for `a < 0`, `x < 0`,
/// `Q(0, 0)` and NaN arguments.
///
/// ```
/// use scirs2_core::numeric::gammainc::gammaincc;
/// // Q(1, x) = e^(-x), also where 1 - P would round to 0
/// assert!((gammaincc(1.0, 50.0) / (-50.0f64).exp() - 1.0).abs() < 1e-15);
/// ```
pub fn gammaincc(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a < 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 {
        return if x > 0.0 { 0.0 } else { f64::NAN };
    }
    if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 1.0 };
    }
    regularized_gamma(a, x).1
}

/// Inverse of [`gammainc`] in `x`: the `x >= 0` with `P(a, x) = p`.
///
/// `p = 0` gives 0 and `p = 1` gives `inf`; NaN for `a <= 0`, `p` outside
/// `[0, 1]` and NaN arguments. For `p` close to 1 use [`gammainccinv`] with
/// the upper-tail probability, which `1 - p` cannot represent.
pub fn gammaincinv(a: f64, p: f64) -> f64 {
    if a.is_nan() || p.is_nan() || a <= 0.0 || !(0.0..=1.0).contains(&p) || a.is_infinite() {
        return f64::NAN;
    }
    standard_quantile(a, p, 1.0 - p)
}

/// Inverse of [`gammaincc`] in `x`: the `x >= 0` with `Q(a, x) = q`.
///
/// `q = 1` gives 0 and `q = 0` gives `inf`; NaN for `a <= 0`, `q` outside
/// `[0, 1]` and NaN arguments. `q` is used as it is — the solver never forms
/// `1 - q` for a small `q`.
pub fn gammainccinv(a: f64, q: f64) -> f64 {
    if a.is_nan() || q.is_nan() || a <= 0.0 || !(0.0..=1.0).contains(&q) || a.is_infinite() {
        return f64::NAN;
    }
    standard_quantile(a, 1.0 - q, q)
}

/// Chi-square survival function `P(X > x) = Q(df / 2, x / 2)` for `df > 0`
/// (`x <= 0` gives 1; NaN for `df <= 0` and NaN arguments).
///
/// ```
/// use scirs2_core::numeric::gammainc::chi2_sf;
/// // mpmath: gammainc(20, 150, inf, regularized=True) = 1.4955969722726266e-41
/// assert!((chi2_sf(300.0, 40.0) / 1.4955969722726266e-41 - 1.0).abs() < 1e-12);
/// ```
pub fn chi2_sf(x: f64, df: f64) -> f64 {
    if x.is_nan() || df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    gammaincc(0.5 * df, 0.5 * x)
}

/// Chi-square distribution function `P(X <= x) = P(df / 2, x / 2)` for
/// `df > 0` (`x <= 0` gives 0; NaN for `df <= 0` and NaN arguments).
pub fn chi2_cdf(x: f64, df: f64) -> f64 {
    if x.is_nan() || df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    gammainc(0.5 * df, 0.5 * x)
}

/// Chi-square quantile: the `x` with `P(X <= x) = p` for `df > 0`
/// (`2 · gammaincinv(df / 2, p)`; NaN for `df <= 0`, `p` outside `[0, 1]`
/// and NaN arguments). For `p` close to 1 use [`chi2_isf`] with the
/// upper-tail probability.
///
/// ```
/// use scirs2_core::numeric::gammainc::chi2_ppf;
/// // mpmath root of P(5, x / 2) = 0.5: 9.34181776559196744...
/// assert!((chi2_ppf(0.5, 10.0) / 9.341817765591967 - 1.0).abs() < 1e-13);
/// ```
pub fn chi2_ppf(p: f64, df: f64) -> f64 {
    if df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    2.0 * gammaincinv(0.5 * df, p)
}

/// Chi-square upper-tail quantile (critical value): the `x` with
/// `P(X > x) = q` for `df > 0` (`2 · gammainccinv(df / 2, q)`; NaN for
/// `df <= 0`, `q` outside `[0, 1]` and NaN arguments). Accurate for `q` down
/// to 1e-300.
///
/// ```
/// use scirs2_core::numeric::gammainc::chi2_isf;
/// // mpmath roots of Q(1/2, x / 2) = 0.05 and Q(2, x / 2) = 1e-30:
/// // 3.84145882069412595... and 146.773663446050442...
/// assert!((chi2_isf(0.05, 1.0) / 3.841458820694126 - 1.0).abs() < 1e-13);
/// assert!((chi2_isf(1e-30, 4.0) / 146.77366344605044 - 1.0).abs() < 1e-13);
/// ```
pub fn chi2_isf(q: f64, df: f64) -> f64 {
    if df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    2.0 * gammainccinv(0.5 * df, q)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Far tails away from the mode, where the exponent of the common factor
    /// is several hundred: found by a random comparison with mpmath, which
    /// reached 7e-13 while that exponent was formed in plain double precision
    /// (now 5e-16 on these rows). References: mpmath `gammainc(a, x, inf, regularized=True)`
    /// / `gammainc(a, 0, x, regularized=True)` at 60 digits, re-checked at 90.
    #[test]
    fn far_tails_away_from_the_mode_keep_full_accuracy() {
        let cases: [(&str, f64, f64, f64); 10] = [
            (
                "Q",
                6340.629255934396,
                9667.67988467936,
                3.9723901400231612e-286,
            ),
            (
                "Q",
                6441.81988372362,
                9768.1799133675,
                1.1938825114227894e-282,
            ),
            (
                "P",
                2033.2826851786638,
                832.1026262071622,
                7.6716497631470732e-270,
            ),
            (
                "Q",
                3739.3678612258454,
                5840.580499684102,
                4.7538110052832256e-191,
            ),
            ("Q", 2023.638, 3102.532, 1.6437153450926707e-95),
            ("Q", 508.9065, 775.7458, 6.4236160500482548e-25),
            ("P", 1000.0, 300.0, 2.4149201482967856e-221),
            ("Q", 40.0, 700.0, 4.6554223982735488e-240),
            ("Q", 150.0, 640.0, 5.0860088815539123e-121),
            ("P", 150.0, 20.0, 5.9341106995488684e-77),
        ];
        let mut worst = 0.0_f64;
        for (which, a, z, want) in cases {
            let (p, q) = regularized_gamma(a, z);
            let got = if which == "P" { p } else { q };
            let err = ((got - want) / want).abs();
            worst = worst.max(err);
            assert!(
                err < 5e-15,
                "{which}({a}, {z}) = {got:e}, want {want:e}, relative error {err:e}"
            );
        }
        println!("[far tails] worst relative error {worst:e}");
    }

    /// Shapes beyond the square root of the double range: the squared
    /// distance from the mode overflows, the tails do not.
    #[test]
    fn huge_shapes_give_the_limiting_tails() {
        assert_eq!(regularized_gamma(1e300, 1.2e300), (1.0, 0.0));
        assert_eq!(regularized_gamma(1e300, 0.8e300), (0.0, 1.0));
        assert_eq!(regularized_gamma(1e200, 1.000_000_000_1e200), (1.0, 0.0));
        assert_eq!(regularized_gamma(1e160, 1.01e160), (1.0, 0.0));
        assert_eq!(regularized_gamma(1e160, 0.99e160), (0.0, 1.0));
        // At the mode both tails are 1/2 up to O(1 / sqrt(a)).
        for a in [1e155, 1e200, 1e300, f64::MAX] {
            let (p, q) = regularized_gamma(a, a);
            assert!(
                (p - 0.5).abs() < 1e-15 && (q - 0.5).abs() < 1e-15,
                "a = {a:e}: ({p}, {q})"
            );
        }
        // A shape that is not finite is not a shape.
        let (p, q) = regularized_gamma(f64::INFINITY, 1.0);
        assert!(p.is_nan() && q.is_nan());
        assert!(standard_density(f64::INFINITY, 1.0).is_nan());
        assert!(standard_density(-0.5, 1.0).is_nan());
        assert!(standard_density(0.0, 1.0).is_nan());
        assert!(standard_quantile(f64::INFINITY, 0.5, 0.5).is_nan());
    }

    #[test]
    fn quantile_below_the_double_range_underflows_to_zero() {
        // (p Γ(a + 1))^(1/a): 0.2^1000 = 1e-699 and (1e-250 Γ(1.5))^2 = 8e-501.
        assert_eq!(gammaincinv(1e-3, 0.2), 0.0);
        assert_eq!(gammaincinv(0.5, 1e-250), 0.0);
        assert_eq!(gammainccinv(1e-3, 0.9), 0.0);
        // The same on the upper side of a small shape: P = 0.9 at e^(-10536).
        assert_eq!(gammainccinv(1e-5, 0.1), 0.0);
        assert_eq!(gammaincinv(1e-5, 0.9), 0.0);
        assert_eq!(standard_quantile(1e-300, 0.9, 0.1), 0.0);
        // ... while a tail small enough for a normal quantile is still solved:
        // Q(1e-300, x) = 1e-301 where E1(x) = 0.1 (Q = a E1(x) to a relative
        // 1e-300): mpmath `findroot(lambda x: e1(x) - 0.1, 1.5)` at 40 digits
        // gives 1.500131657830259437...
        let x = gammainccinv(1e-300, 1e-301);
        assert!((x / 1.500_131_657_830_259_4 - 1.0).abs() < 1e-13);
        // Subnormal result: (1e-160 Γ(1.5))^2 = 7.853981633974483e-321 (mpmath).
        let x = gammaincinv(0.5, 1e-160);
        assert!(x > 0.0 && (x / 7.853_981_633_974_483e-321 - 1.0).abs() < 1e-3);
        // Just above the threshold the iteration takes over and agrees with
        // the leading term: (1e-150 Γ(1.5))^2 = 7.853981633974483e-301.
        let x = gammaincinv(0.5, 1e-150);
        assert!((x / 7.853_981_633_974_483e-301 - 1.0).abs() < 1e-14);
    }

    #[test]
    fn scaled_exponent_matches_direct_form() {
        // a (ln(1 + t) - t) against the plain formula where it is accurate.
        for &(a, z) in &[(10.0, 7.0), (100.0, 140.0), (1000.0, 990.0), (50.0, 26.0)] {
            let t: f64 = (z - a) / a;
            let direct = a * (t.ln_1p() - t);
            let (hi, lo) = scaled_exponent_dd(a, z);
            assert!(
                ((hi + lo - direct) / direct).abs() < 1e-13,
                "a = {a}, z = {z}"
            );
        }
    }

    #[test]
    fn ln_gamma_1p_small_arguments() {
        // mpmath: loggamma(1 + a).
        let cases = [
            (1e-10, -5.772_156_648_192_861_6e-11),
            (0.01, -5.690_307_946_069_646e-3),
            (0.25, -9.827_183_642_181_316e-2),
            (-0.2, 0.152_059_678_399_837_6),
        ];
        for (a, want) in cases {
            let got = ln_gamma_1p(a);
            assert!(
                ((got - want) / want).abs() < 2e-15,
                "a = {a}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn stirling_error_matches_ln_gamma() {
        for &a in &[10.0, 25.5, 100.0, 1000.0] {
            let direct = ln_gamma(a) - ((a - 0.5) * f64::ln(a) - a + LN_SQRT_2PI);
            assert!((stirling_error(a) - direct).abs() < 1e-12, "a = {a}");
        }
    }

    #[test]
    fn exponential_special_case() {
        // Gamma(1, 1): P = 1 - e^{-z}, Q = e^{-z}.
        for &z in &[1e-300, 1e-12, 0.3, 1.0, 5.0, 40.0] {
            let (p, q) = regularized_gamma(1.0, z);
            let want_p = -f64::exp_m1(-z);
            let want_q = f64::exp(-z);
            assert!(((p - want_p) / want_p).abs() < 1e-14, "P at {z}");
            assert!(((q - want_q) / want_q).abs() < 1e-14, "Q at {z}");
        }
    }
}
