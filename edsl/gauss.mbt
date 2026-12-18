///|
/// Gaussian measure on R — infrastructure for T3/T8/T9.
pub(all) struct Gauss {
  m : Double
  v : Double
}

///|
pub fn Gauss::Gauss(m : Double, v : Double) -> Gauss {
  guard v > 0.0 else { abort("Gauss: variance must be positive") }
  { m, v, }
}

///|
pub fn Gauss::std(self : Gauss) -> Double {
  self.v.sqrt()
}

///|
pub fn Gauss::logpdf(self : Gauss, x : Double) -> Double {
  @core.normal_logpdf(x, self.m, self.v.sqrt())
}

///|
pub fn Gauss::sample(self : Gauss, rng : @core.Rng) -> Double {
  self.m + self.v.sqrt() * rng.next_gaussian()
}

///|
/// KL( N(m1,v1) || N(m2,v2) ) closed form.
pub fn gauss_kl(a : Gauss, b : Gauss) -> Double {
  @math.ln(b.std() / a.std()) + (a.v + @core.sq(a.m - b.m)) / (2.0 * b.v) - 0.5
}

///|
test "gauss: KL closed form sanity" {
  let g = Gauss(0.0, 1.0)
  assert_true(@core.close(gauss_kl(g, g), 0.0, 1.0e-12))
  // KL( N(0,1) || N(1,1) ) = 0.5
  assert_true(@core.close(gauss_kl(g, Gauss(1.0, 1.0)), 0.5, 1.0e-12))
}
