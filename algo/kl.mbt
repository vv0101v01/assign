/// T3 KL Divergence — three specialisations (G1, G3, G4).
/// O: orthogonal series + Parseval identity for the log-ratio.
/// D: Donsker–Varadhan variational formula (supremum over test functions).
/// Q: KL on mixtures is invariant under label swap; fitting is well-defined
///    on the quotient of parameter space by S2.

///|
/// ---- O: kl_orthogonal -------------------------------------------------
pub(all) struct SeriesRes {
  coeffs : Array[Double]
  a0 : Double
  parseval_lhs : Double
  parseval_rhs : Double
}

///|
/// Expand g = log p − log q in the empirical L2(p) orthonormal basis;
/// a0 is the constant coefficient (≈ KL itself) and Parseval reads
/// Σ aᵢ² = E_p[g²].
pub fn kl_orthogonal(
  p : @edsl.Dist,
  q : @edsl.Dist,
  xs : Array[Double],
  deg : Int32,
) -> SeriesRes {
  guard deg > 0 && xs.length() > 1 else {
    abort("kl_orthogonal: require deg > 0 and |xs| > 1")
  }
  let kl = @edsl.KLDiv::between(p, q)
  let coeffs = kl.series_coeffs(xs, deg)
  let mut s2 = 0.0
  let mut eg2 = 0.0
  for i in 0..<coeffs.length() {
    s2 = s2 + coeffs[i] * coeffs[i]
  }
  for i in 0..<xs.length() {
    let g = p.log_pdf_at(xs[i]) - q.log_pdf_at(xs[i])
    eg2 = eg2 + g * g
  }
  eg2 = eg2 / xs.length().to_double()
  { coeffs, a0: coeffs[0], parseval_lhs: s2, parseval_rhs: eg2, }
}

///|
/// ---- D: kl_dual -------------------------------------------------------
pub(all) struct DualRes {
  value : Double
  coeffs : Array[Double]
  tight : Bool
}

///|
/// Donsker–Varadhan: KL(p‖q) = sup_c { E_p[f_c] − log E_q[e^{f_c}] } over
/// quadratic f_c = c₀ + c₁x + c₂x²; the bound is tight at f* = log(p/q) + k.
pub fn kl_dual(
  p : @edsl.Dist,
  q : @edsl.Dist,
  c0 : Double,
  lr : Double,
  steps : Int32,
  a : Double,
  b : Double,
  n : Int32,
) -> DualRes {
  let kl = @edsl.KLDiv::between(p, q)
  let mut c1 = 0.0
  let mut c2 = 0.0
  let mut best = -1.0e300
  for _ in 0..<steps {
    let v = kl.dv_bound([c0, c1, c2], a, b, n)
    if v > best {
      best = v
    }
    // central-difference gradient of the DV bound in (c1, c2)
    let e = 1.0e-4
    let g1 = (
        kl.dv_bound([c0, c1 + e, c2], a, b, n) -
        kl.dv_bound([c0, c1 - e, c2], a, b, n)
      ) /
      (2.0 * e)
    let g2 = (
        kl.dv_bound([c0, c1, c2 + e], a, b, n) -
        kl.dv_bound([c0, c1, c2 - e], a, b, n)
      ) /
      (2.0 * e)
    c1 = c1 + lr * g1
    c2 = c2 + lr * g2
  }
  let value = kl.dv_bound([c0, c1, c2], a, b, n)
  let truth = kl.value_grid(a, b, n)
  { value, coeffs: [c0, c1, c2], tight: value <= truth + 1.0e-6, }
}

///|
/// ---- Q: kl_quotient ---------------------------------------------------
pub(all) struct QuotKL {
  theta : Array[Double]
  min_kl : Double
  invariance_err : Double
}

///|
/// Fit q_θ = ½N(μ1,1) + ½N(μ2,1) to p = ½N(−2,1) + ½N(2,1) by minimising
/// KL(p‖q_θ) over the quotient region μ1 ≤ μ2: the objective is invariant
/// under the swap, so the minimum is a class of parameters.
pub fn kl_quotient(m_grid : Int32) -> QuotKL {
  let p = @edsl.Dist::mixture(
    0.5,
    @edsl.Dist::normal(-2.0, 1.0),
    @edsl.Dist::normal(2.0, 1.0),
  )
  let lo = -4.5
  let hi = 4.5
  let a = -9.0
  let b = 9.0
  let n = 900
  let mut best = [lo, hi]
  let mut best_kl = 1.0e300
  for i in 0..<m_grid {
    for j in i..<m_grid {
      let m1 = lo + (hi - lo) * i.to_double() / (m_grid - 1).to_double()
      let m2 = lo + (hi - lo) * j.to_double() / (m_grid - 1).to_double()
      let q = @edsl.Dist::mixture(
        0.5,
        @edsl.Dist::normal(m1, 1.0),
        @edsl.Dist::normal(m2, 1.0),
      )
      let kl = @edsl.KLDiv::between(p, q).value_grid(a, b, n)
      if kl < best_kl {
        best_kl = kl
        best = [m1, m2]
      }
    }
  }
  // invariance check at the optimum: swapping labels changes nothing
  let q1 = @edsl.Dist::mixture(
    0.5,
    @edsl.Dist::normal(best[0], 1.0),
    @edsl.Dist::normal(best[1], 1.0),
  )
  let q2 = @edsl.Dist::mixture(
    0.5,
    @edsl.Dist::normal(best[1], 1.0),
    @edsl.Dist::normal(best[0], 1.0),
  )
  let k1 = @edsl.KLDiv::between(p, q1).value_grid(a, b, n)
  let k2 = @edsl.KLDiv::between(p, q2).value_grid(a, b, n)
  { theta: best, min_kl: best_kl, invariance_err: (k1 - k2).abs(), }
}

///|
test "T3-O: series estimate matches closed form and satisfies Parseval" {
  let p = @edsl.Dist::normal(0.0, 1.0)
  let q = @edsl.Dist::normal(1.0, 2.0)
  let r = @core.Rng(31.0)
  let xs = p.sample_n(4000, r)
  let res = kl_orthogonal(p, q, xs, 6)
  let want = @edsl.gauss_kl(@edsl.Gauss(0.0, 1.0), @edsl.Gauss(1.0, 4.0))
  @core.expect_near(res.a0, want, 0.02, "a0 ≈ KL")
  @core.expect_near(res.parseval_lhs, res.parseval_rhs, 0.02, "Parseval")
  // p = q ⟹ all coefficients vanish
  let res0 = kl_orthogonal(p, p, xs, 6)
  for i in 0..<res0.coeffs.length() {
    assert_true(res0.coeffs[i].abs() < 1.0e-6)
  }
}

///|
test "T3-D: Donsker–Varadhan bound is tight and never exceeds KL" {
  let p = @edsl.Dist::normal(0.0, 1.0)
  let q = @edsl.Dist::normal(1.0, 2.0)
  let res = kl_dual(p, q, 0.0, 0.4, 300, -12.0, 14.0, 4000)
  let want = @edsl.gauss_kl(@edsl.Gauss(0.0, 1.0), @edsl.Gauss(1.0, 4.0))
  assert_true(res.tight)
  @core.expect_near(res.value, want, 5.0e-3, "DV tight")
}

///|
test "T3-Q: mixture fitting on the label quotient" {
  let res = kl_quotient(15)
  // optimum class = {−2, 2} sorted
  @core.expect_near(res.theta[0], -2.0, 0.4, "mu1 class")
  @core.expect_near(res.theta[1], 2.0, 0.4, "mu2 class")
  assert_true(res.invariance_err < 1.0e-9)
  assert_true(res.min_kl < 0.02)
}

///|
test "P: series KL tracks closed form over a (mu, sigma) grid" {
  for mi in 0..<3 {
    for si in 0..<2 {
      let mu = mi.to_double()
      let sigma = 0.8 + si.to_double() * 0.6
      let p = @edsl.Dist::normal(0.0, 1.0)
      let q = @edsl.Dist::normal(mu, sigma)
      let r = @core.Rng(31.0 + mi.to_double() + 3.0 * si.to_double())
      let xs = p.sample_n(3000, r)
      let res = kl_orthogonal(p, q, xs, 6)
      let want = @edsl.gauss_kl(
        @edsl.Gauss(0.0, 1.0),
        @edsl.Gauss(mu, sigma * sigma),
      )
      assert_true((res.a0 - want).abs() < 0.15)
      assert_true((res.parseval_lhs - res.parseval_rhs).abs() < 0.05)
    }
  }
}
