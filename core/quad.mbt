/// Deterministic quadrature on uniform grids (G1: integration = expectation).
/// Axiom L3: midpoint rule is exact for affine integrands.

///|
/// Midpoint rule.
pub fn integrate(
  f : (Double) -> Double,
  a : Double,
  b : Double,
  n : Int32,
) -> Double {
  let h = (b - a) / n.to_double()
  let mut s = 0.0
  for i in 0..<n {
    let x = a + (i.to_double() + 0.5) * h
    s = s + f(x)
  }
  s * h
}

///|
/// Z = ∫ exp(log_pt) dx on [a,b] (normaliser of an unnormalised density).
pub fn norm_z(
  log_pt : (Double) -> Double,
  a : Double,
  b : Double,
  n : Int32,
) -> Double {
  guard b > a && n > 0 else { abort("norm_z: require b > a, n > 0") }
  integrate(x => @math.exp(log_pt(x)), a, b, n)
}

///|
/// E_p[f] = ∫ f·p̃ / ∫ p̃ under an unnormalised log-density.
pub fn expect_grid(
  f : (Double) -> Double,
  log_pt : (Double) -> Double,
  a : Double,
  b : Double,
  n : Int32,
) -> Double {
  guard b > a && n > 0 else { abort("expect_grid: require b > a, n > 0") }
  integrate(x => f(x) * @math.exp(log_pt(x)), a, b, n) / norm_z(log_pt, a, b, n)
}

///|
/// Grid nodes (midpoints) of [a,b] with n cells.
pub fn grid_nodes(a : Double, b : Double, n : Int32) -> Array[Double] {
  guard b > a && n > 0 else { abort("grid_nodes: require b > a, n > 0") }
  let h = (b - a) / n.to_double()
  Array::makei(n, i => a + (i.to_double() + 0.5) * h)
}

///|
test "quad: L3 exactness on affine integrands" {
  assert_true(close(integrate(x => 2.0 * x + 1.0, 0.0, 1.0, 4), 2.0, 1.0e-12))
  assert_true(close(integrate(x => x * x, 0.0, 1.0, 1000), 1.0 / 3.0, 1.0e-6))
  assert_true(
    close(
      norm_z(x => -0.5 * x * x - 0.5 * @math.ln(2.0 * PI), -9.0, 9.0, 4000),
      1.0,
      1.0e-9,
    ),
  )
}
