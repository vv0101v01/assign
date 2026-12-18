///|
/// KLDiv eDSL — Kullback–Leibler divergence (T3): closed form, MC, grid,
/// series (orthogonal) and Donsker–Varadhan (dual) estimators.
pub(all) struct KLDiv {
  p : Dist
  q : Dist
}

///|
pub fn KLDiv::between(p : Dist, q : Dist) -> KLDiv {
  { p, q, }
}

///|
pub fn KLDiv::value_mc(self : KLDiv, n : Int32, rng : @core.Rng) -> Double {
  let xs = self.p.sample_n(n, rng)
  let mut s = 0.0
  for i in 0..<n {
    s = s + self.p.log_pdf_at(xs[i]) - self.q.log_pdf_at(xs[i])
  }
  s / n.to_double()
}

///|
pub fn KLDiv::value_grid(
  self : KLDiv,
  a : Double,
  b : Double,
  n : Int32,
) -> Double {
  @core.expect_grid(
    (x : Double) => self.p.log_pdf_at(x) - self.q.log_pdf_at(x),
    (x : Double) => self.p.log_pdf_at(x),
    a,
    b,
    n,
  )
}

///|
/// Donsker–Varadhan dual: KL = sup_f E_p[f] − log E_q[e^f] (G3).
/// f is the quadratic polynomial with coefficients `coeffs` = [c0, c1, c2].
pub fn KLDiv::dv_bound(
  self : KLDiv,
  coeffs : Array[Double],
  a : Double,
  b : Double,
  n : Int32,
) -> Double {
  let f = (x : Double) => coeffs[0] + coeffs[1] * x + coeffs[2] * x * x
  let ep = @core.expect_grid(f, (x : Double) => self.p.log_pdf_at(x), a, b, n)
  let eq = @core.expect_grid(
    (x : Double) => @math.exp(f(x)),
    (x : Double) => self.q.log_pdf_at(x),
    a,
    b,
    n,
  )
  ep - @math.ln(eq)
}

///|
/// Orthogonal series coefficients of g = log p − log q in the empirical L2(q)
/// basis (Parseval: sum a_i^2 = E_q[g^2]); a0 estimates the KL itself.
pub fn KLDiv::series_coeffs(
  self : KLDiv,
  xs : Array[Double],
  deg : Int32,
) -> Array[Double] {
  let g = Array::makei(xs.length(), i => {
    self.p.log_pdf_at(xs[i]) - self.q.log_pdf_at(xs[i])
  })
  let design = @core.mono_design(xs, deg)
  let ortho = @core.gram_schmidt_ip(design, xs.length().to_double(), 1.0e-10)
  @core.project_coeffs(g, ortho, xs.length().to_double())
}

///|
test "kl: closed form vs grid vs DV bound" {
  let p = Dist::normal(0.0, 1.0)
  let q = Dist::normal(1.0, 2.0)
  let kl = KLDiv::between(p, q)
  let want = gauss_kl(Gauss(0.0, 1.0), Gauss(1.0, 4.0))
  assert_true(@core.close(kl.value_grid(-12.0, 14.0, 6000), want, 1.0e-6))
  let r = @core.Rng(3.0)
  assert_true(@core.close(kl.value_mc(20000, r), want, 0.02))
  // DV is a lower bound; at f ≈ log p/q + c it is tight
  let dv = kl.dv_bound([0.0, 0.25, -0.09375], -12.0, 14.0, 6000)
  assert_true(dv <= want + 1.0e-9)
}
