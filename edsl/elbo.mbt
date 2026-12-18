///|
/// Elbo eDSL — variational objectives (T2) with operator algebra and
/// common-random-number (CRN) pathwise estimates (variance reduction).
pub(all) struct Elbo {
  obj : Obj
  name : String
}

///|
pub fn Elbo::Elbo(obj : Obj, name : String) -> Elbo {
  { obj, name, }
}

///|
pub impl Add for Elbo with fn add(self, other) -> Elbo {
  Elbo(self.obj + other.obj, "\{self.name}+\{other.name}")
}

///|
pub impl Sub for Elbo with fn sub(self, other) -> Elbo {
  Elbo(self.obj - other.obj, "\{self.name}-\{other.name}")
}

///|
pub fn Elbo::eval(self : Elbo, phi : Array[Double]) -> Double {
  self.obj.eval(phi)
}

///|
pub fn Elbo::argmax(
  self : Elbo,
  phi0 : Array[Double],
  lr : Double,
  steps : Int32,
) -> Array[Double] {
  self.obj.ascent(phi0, lr, steps)
}

///|
/// Gauge-canonicalised ascent (T2-Q): `canon` fixes the representative each step.
pub fn Elbo::argmax_canon(
  self : Elbo,
  phi0 : Array[Double],
  lr : Double,
  steps : Int32,
  canon : (Array[Double]) -> Array[Double],
) -> Array[Double] {
  self.obj.ascent_canon(phi0, lr, steps, canon)
}

///|
/// Gaussian VI for posterior p(z|x) ∝ N(z;0,1)·N(x;z,1), q = N(m, s^2).
/// phi = [m, s]; CRN: the epsilon draws are fixed at construction, so the
/// objective is deterministic and the optimiser sees no MC noise.
pub fn Elbo::vi_gaussian(x_obs : Double, n_mc : Int32, seed : Double) -> Elbo {
  let rng = @core.Rng(seed)
  let eps = rng.next_n(n_mc)
  let f = (phi : Array[Double]) => {
    let m = phi[0]
    let s = phi[1].abs() + 1.0e-6
    let mut acc = 0.0
    for k in 0..<n_mc {
      let z = m + s * eps[k]
      let log_joint = @core.normal_logpdf(z, 0.0, 1.0) +
        @core.normal_logpdf(x_obs, z, 1.0)
      let log_q = @core.normal_logpdf(z, m, s)
      acc = acc + log_joint - log_q
    }
    acc / n_mc.to_double()
  }
  Elbo(Obj(f, "elbo_vi"), "elbo_vi")
}

///|
test "elbo: closed-form posterior is the optimum; operator algebra" {
  // posterior of z given x=1.5 is N(0.75, 0.5)
  let e = Elbo::vi_gaussian(1.5, 64, 42.0)
  let phi_star = [0.75, 0.7071067811865476]
  let log_z = @core.normal_logpdf(1.5, 0.0, 1.4142135623730951)
  assert_true(@core.close(e.eval(phi_star), log_z, 2.0e-3))
  let e2 = e + e
  assert_true(@core.close(e2.eval(phi_star), 2.0 * e.eval(phi_star), 1.0e-12))
  let e3 = e - e
  assert_true(@core.close(e3.eval(phi_star), 0.0, 1.0e-12))
}
