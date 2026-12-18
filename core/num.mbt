///|
/// Numeric kernel: ε-equality, Gaussian primitives (G1/G8).
pub const PI = 3.141592653589793

///|
pub const SQRT2PI = 2.5066282746310002

///|
/// ε-equality behind every numeric claim in the suite.
pub fn close(a : Double, b : Double, tol : Double) -> Bool {
  (a - b).abs() <= tol
}

///|
/// Assertion with diagnostics (theorem → numeric evidence, closed loop).
pub fn expect_near(
  a : Double,
  b : Double,
  tol : Double,
  label : String,
) -> Unit {
  guard close(a, b, tol) else {
    abort("\{label}: got \{a}, want \{b} (tol \{tol})")
  }
}

///|
pub fn sq(x : Double) -> Double {
  x * x
}

///|
pub fn sign(x : Double) -> Double {
  if x >= 0.0 {
    1.0
  } else {
    -1.0
  }
}

///|
/// log N(x; mu, sigma).
pub fn normal_logpdf(x : Double, mu : Double, sigma : Double) -> Double {
  -0.5 * sq((x - mu) / sigma) - @math.ln(sigma) - 0.5 * @math.ln(2.0 * PI)
}

///|
pub fn normal_pdf(x : Double, mu : Double, sigma : Double) -> Double {
  @math.exp(normal_logpdf(x, mu, sigma))
}

///|
test "num: eps equality" {
  assert_true(close(0.1 + 0.2, 0.3, 1.0e-12))
  assert_true(close(normal_pdf(0.0, 0.0, 1.0), 0.3989422804014327, 1.0e-12))
}
