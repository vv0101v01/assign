///|
/// Dual space kernel: linear functionals as Riesz representers (G3).
/// Axiom L4: pairing is linear in the representer and in the argument.
pub(all) struct DualVec {
  rep : Array[Double]
}

///|
/// Riesz map: vector ↔ functional (Euclidean: identity on coordinates).
pub fn DualVec::of(v : Array[Double]) -> DualVec {
  { rep: v, }
}

///|
/// ⟨ℓ, x⟩ = ⟨rep, x⟩.
pub fn DualVec::pair(self : DualVec, x : Array[Double]) -> Double {
  dot(self.rep, x)
}

///|
/// Stein pairing (dual characterisation of the score, G3+G8):
/// E_p[score · v] = -E_p[v']; residual of this identity.
pub fn stein_residual(
  score : (Double) -> Double,
  v : (Double) -> Double,
  dv : (Double) -> Double,
  log_p : (Double) -> Double,
  a : Double,
  b : Double,
  n : Int32,
) -> Double {
  expect_grid(x => score(x) * v(x), log_p, a, b, n) +
  expect_grid(x => dv(x), log_p, a, b, n)
}

///|
test "dual: L4 pairing linearity and Stein identity for N(0,1)" {
  let l = DualVec::of([1.0, 2.0])
  assert_true(close(l.pair([3.0, 4.0]), 11.0, 1.0e-12))
  assert_true(
    close(l.pair(vscale(2.0, [3.0, 4.0])), 2.0 * l.pair([3.0, 4.0]), 1.0e-12),
  )
  // score of N(0,1) is -x; E[(-x)·v] = -E[v'] for v = x^2
  let lp = (x : Double) => normal_logpdf(x, 0.0, 1.0)
  let res = stein_residual(
    (x : Double) => -x,
    (x : Double) => x * x,
    (x : Double) => 2.0 * x,
    lp,
    -9.0,
    9.0,
    4000,
  )
  assert_true(res.abs() < 1.0e-9)
}
