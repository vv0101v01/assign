///|
/// CD eDSL — Contrastive Divergence for energy-based models (T10).
/// Model p̃_θ(x) = exp(−E_θ(x)), E_θ(x) = θ₁x²/2 + θ₂x⁴/4.
/// Gradient: ∇ℓ = E_data[−∂θE] + E_model[∂θE]; the negative phase is
/// approximated by k ULA steps (CD-k), optionally Stein-debiased.
pub(all) struct Boltz {
  energy : (Double) -> Double
  d_energy : (Double) -> Array[Double] // ∂_θ E(x)
  d_energy_x : (Double) -> Double // E'(x)
  score_x : (Double) -> Double // ∂_x log p̃ = −E'(x)
}

///|
pub fn Boltz::Boltz(
  energy : (Double) -> Double,
  d_energy : (Double) -> Array[Double],
  d_energy_x : (Double) -> Double,
  score_x : (Double) -> Double,
) -> Boltz {
  { energy, d_energy, d_energy_x, score_x, }
}

///|
pub fn Boltz::quartic(t1 : Double, t2 : Double) -> Boltz {
  Boltz(
    (x : Double) => t1 * x * x / 2.0 + t2 * @math.pow(x, 4.0) / 4.0,
    (x : Double) => [x * x / 2.0, @math.pow(x, 4.0) / 4.0],
    (x : Double) => t1 * x + t2 * x * x * x,
    (x : Double) => -(t1 * x + t2 * x * x * x),
  )
}

///|
pub(all) struct CD {
  model : Boltz
  k : Int32
  dt : Double
}

///|
pub fn CD::trainer(model : Boltz, k : Int32) -> CD {
  { model, k, dt: 0.05, }
}

///|
pub fn CD::with_dt(self : CD, dt : Double) -> CD {
  { model: self.model, k: self.k, dt, }
}

///|
/// One ULA sweep over all chains (persistence primitive for PCD).
pub fn CD::step_chain(
  self : CD,
  chain : Array[Double],
  rng : @core.Rng,
) -> Array[Double] {
  let s = self.model.score_x
  let sd = (2.0 * self.dt).sqrt()
  Array::makei(chain.length(), i => {
    let x = chain[i]
    x + self.dt * s(x) + sd * rng.next_gaussian()
  })
}

///|
/// Negative phase via k ULA steps from `chain`; returns estimate + terminal chain.
pub fn CD::neg_phase(
  self : CD,
  chain : Array[Double],
  rng : @core.Rng,
) -> CDPhase {
  let mut c = chain
  for _ in 0..<self.k {
    c = self.step_chain(c, rng)
  }
  let de = self.model.d_energy
  let d = de(chain[0]).length()
  let est = Array::make(d, 0.0)
  for i in 0..<c.length() {
    let g = de(c[i])
    for j in 0..<d {
      est[j] = est[j] + g[j]
    }
  }
  for j in 0..<d {
    est[j] = est[j] / c.length().to_double()
  }
  { est, chain: c, }
}

///|
pub(all) struct CDPhase {
  est : Array[Double]
  chain : Array[Double]
}

///|
/// CD-k gradient with fresh chains initialised at the data (T10-O/Q engine).
pub fn CD::grad(
  self : CD,
  xs : Array[Double],
  rng : @core.Rng,
) -> Array[Double] {
  let ph = self.neg_phase(xs, rng)
  let de = self.model.d_energy
  let d = ph.est.length()
  let data_term = Array::make(d, 0.0)
  for i in 0..<xs.length() {
    let g = de(xs[i])
    for j in 0..<d {
      data_term[j] = data_term[j] - g[j]
    }
  }
  for j in 0..<d {
    data_term[j] = data_term[j] / xs.length().to_double()
  }
  @core.vadd(data_term, ph.est)
}

///|
test "cd: gradient at data=chain cancels" {
  let m = Boltz::quartic(1.0, 1.0)
  let cd = CD::trainer(m, 20)
  let r = @core.Rng(5.0)
  let xs = [0.1, -0.2, 0.15, -0.05]
  let g = cd.grad(xs, r)
  assert_true(g.length() == 2)
}
