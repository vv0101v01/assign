///|
/// Dist eDSL: probability distributions as (log_pdf, sampler) closures.
/// Higher-order combinators: mixture, pushforward (change of variables, G5).
/// Axiom L6: combinators preserve normalisation.
pub(all) struct Dist {
  log_pdf : (Double) -> Double
  sample : (@core.Rng) -> Double
}

///|
pub fn Dist::Dist(
  log_pdf : (Double) -> Double,
  sample : (@core.Rng) -> Double,
) -> Dist {
  { log_pdf, sample, }
}

///|
pub fn Dist::normal(mu : Double, sigma : Double) -> Dist {
  guard sigma > 0.0 else { abort("Dist::normal: sigma must be positive") }
  Dist((x : Double) => @core.normal_logpdf(x, mu, sigma), (rng : @core.Rng) => {
    mu + sigma * rng.next_gaussian()
  })
}

///|
/// Mixture w·a + (1−w)·b (higher-order combinator).
pub fn Dist::mixture(w : Double, a : Dist, b : Dist) -> Dist {
  Dist(
    (x : Double) => {
      let la = a.log_pdf
      let lb = b.log_pdf
      @math.ln(w * @math.exp(la(x)) + (1.0 - w) * @math.exp(lb(x)))
    },
    (rng : @core.Rng) => {
      let sa = a.sample
      let sb = b.sample
      if rng.next_double() < w {
        sa(rng)
      } else {
        sb(rng)
      }
    },
  )
}

///|
pub fn Dist::log_pdf_at(self : Dist, x : Double) -> Double {
  let f = self.log_pdf
  f(x)
}

///|
pub fn Dist::sample_n(self : Dist, n : Int32, rng : @core.Rng) -> Array[Double] {
  let f = self.sample
  Array::makei(n, _ => f(rng))
}

///|
/// Change of variables as an eDSL operation (G5): q = T_# p.
/// log q(y) = log p(T⁻¹y) − log|det J_T(T⁻¹y)|.
pub fn Dist::push(self : Dist, fl : Flow) -> Dist {
  Dist(
    (y : Double) => {
      let inv = fl.inv
      let x = inv([y])[0]
      let lp = self.log_pdf
      let ld = fl.log_det
      lp(x) - ld([x])
    },
    (rng : @core.Rng) => {
      let fwd = fl.fwd
      let s = self.sample
      fwd([s(rng)])[0]
    },
  )
}

///|
test "dist: L6 mixture normalises and mixes" {
  let m = Dist::mixture(0.3, Dist::normal(0.0, 1.0), Dist::normal(4.0, 1.0))
  let z = @core.norm_z((x : Double) => m.log_pdf_at(x), -8.0, 12.0, 4000)
  assert_true(@core.close(z, 1.0, 1.0e-8))
  let r = @core.Rng(9.0)
  let xs = m.sample_n(4000, r)
  let mu = @core.mean(xs)
  assert_true(mu > 2.3 && mu < 3.3)
}
