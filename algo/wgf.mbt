/// T8 Wasserstein Gradient Flow — three specialisations (G7, G3, G4).
/// O: Gaussian-ansatz JKO reproduces the OU flow (JKO theorem: W2-gradient
///    flow of KL = Fokker–Planck).
/// D: Kantorovich dual certificate for W2 between Gaussians (zero gap).
/// Q: entropy flow on the quotient by translations (mean = gauge label).

///|
/// ---- O: wgf_orthogonal -----------------------------------------------
pub(all) struct JkoErr {
  m_err : Double
  v_err : Double
  m_err_half : Double
  v_err_half : Double
}

///|
fn jko_max_err(tau : Double, steps : Int32) -> JkoErr {
  let w = @edsl.Wgf::kl_to_standard(tau)
  let path = w.flow(@edsl.Gauss(1.0, 4.0), steps)
  let mut m_err = 0.0
  let mut v_err = 0.0
  for i in 0..<(steps + 1) {
    let t = i.to_double() * tau
    let em = @math.exp(-t)
    let ev = 1.0 + 3.0 * @math.exp(-2.0 * t)
    m_err = m_err.max((path[i].m - em).abs())
    v_err = v_err.max((path[i].v - ev).abs())
  }
  { m_err, v_err, m_err_half: 0.0, v_err_half: 0.0, }
}

///|
pub fn wgf_orthogonal(tau : Double) -> JkoErr {
  let steps = (1.0 / tau).to_int()
  let a = jko_max_err(tau, steps)
  let b = jko_max_err(tau / 2.0, (2.0 / tau).to_int())
  { m_err: a.m_err, v_err: a.v_err, m_err_half: b.m_err, v_err_half: b.v_err, }
}

///|
/// ---- D: wgf_dual ------------------------------------------------------
pub(all) struct DualW2 {
  dual_value : Double
  closed : Double
  gap : Double
}

///|
/// Kantorovich dual with the Brenier potential φ, ∇φ = optimal map T;
/// the certificate value equals the closed-form W2² (duality gap zero).
pub fn wgf_dual(g1 : @edsl.Gauss, g2 : @edsl.Gauss) -> DualW2 {
  let u1 = g1.std()
  let u2 = g2.std()
  let m1 = g1.m
  let m2 = g2.m
  // φ(x) = (u2/u1)(x−m1)²/2 + m2·x,  T(x) = (u2/u1)(x−m1) + m2
  let phi = (x : Double) => u2 / u1 * @core.sq(x - m1) / 2.0 + m2 * x
  let phi_c = (y : Double) => {
    let xs = m1 + u1 / u2 * (y - m2)
    xs * y - phi(xs)
  }
  let lp1 = (x : Double) => g1.logpdf(x)
  let lp2 = (y : Double) => g2.logpdf(y)
  let e1 = @core.expect_grid(phi, lp1, m1 - 9.0 * u1, m1 + 9.0 * u1, 5000)
  let e2 = @core.expect_grid(phi_c, lp2, m2 - 9.0 * u2, m2 + 9.0 * u2, 5000)
  let closed = @edsl.Wgf::w2_sq(g1, g2)
  { dual_value: e1 + e2, closed, gap: (e1 + e2 - closed).abs(), }
}

///|
/// ---- Q: wgf_quotient --------------------------------------------------
pub(all) struct EntErr {
  v_err : Double
  gauge_err : Double
}

///|
/// Entropy-only W2 gradient flow = heat equation: the mean is conserved
/// (translation quotient label) and v(t) = v₀ + 2t grows linearly.
pub fn wgf_quotient(m0 : Double, v0 : Double, tau : Double) -> EntErr {
  let steps = (1.0 / tau).to_int()
  let w = @edsl.Wgf::entropy_only(tau)
  let path = w.flow(@edsl.Gauss(m0, v0), steps)
  let mut v_err = 0.0
  for i in 0..<(steps + 1) {
    let t = i.to_double() * tau
    v_err = v_err.max((path[i].v - (v0 + 2.0 * t)).abs())
  }
  // gauge invariance: the centred trajectory is independent of the mean label
  let other = w.flow(@edsl.Gauss(-3.0, v0), steps)
  let mut gauge_err = 0.0
  for i in 0..<(steps + 1) {
    gauge_err = gauge_err.max((path[i].v - other[i].v).abs())
    gauge_err = gauge_err.max((path[i].m - m0).abs())
  }
  { v_err, gauge_err, }
}

///|
test "T8-O: JKO recursion reproduces the Fokker–Planck/OU flow" {
  let res = wgf_orthogonal(0.005)
  assert_true(res.m_err < 1.2e-3)
  assert_true(res.v_err < 1.2e-2)
  // first-order convergence in tau
  assert_true(res.m_err_half < res.m_err * 0.75)
  assert_true(res.v_err_half < res.v_err * 0.75)
}

///|
test "T8-D: Kantorovich dual certificate has zero gap" {
  let res = wgf_dual(@edsl.Gauss(0.0, 1.0), @edsl.Gauss(1.0, 4.0))
  @core.expect_near(res.closed, 2.0, 1.0e-12, "closed form")
  assert_true(res.gap < 1.0e-5)
}

///|
test "T8-Q: entropy flow on the translation quotient" {
  let res = wgf_quotient(5.0, 1.5, 0.005)
  assert_true(res.v_err < 1.2e-2)
  assert_true(res.gauge_err < 1.0e-12)
}
