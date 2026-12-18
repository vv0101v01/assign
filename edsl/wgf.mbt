///|
/// Wgf eDSL — Wasserstein gradient flows (T8, G7) with Gaussian-ansatz JKO
/// steps. Closed-form minimisers in the W2-orthogonal chart u = sqrt(v).
pub(all) struct Wgf {
  jko : (Gauss) -> Gauss
  tau : Double
  name : String
}

///|
pub fn Wgf::Wgf(jko : (Gauss) -> Gauss, tau : Double, name : String) -> Wgf {
  { jko, tau, name, }
}

///|
/// W2^2 between 1-D Gaussians in closed form (Benamou–Brenier geodesic).
pub fn Wgf::w2_sq(a : Gauss, b : Gauss) -> Double {
  @core.sq(a.m - b.m) + @core.sq(a.std() - b.std())
}

///|
/// JKO step for KL(ρ‖γ), γ = N(0,1) (⇒ OU flow = Fokker–Planck, G7):
/// m' = m/(1+τ); u' solves (1+τ)u'^2 − u u' − τ = 0.
pub fn Wgf::kl_to_standard(tau : Double) -> Wgf {
  Wgf(
    (g : Gauss) => {
      let u = g.std()
      let up = (u + (u * u + 4.0 * tau * (1.0 + tau)).sqrt()) /
        (2.0 * (1.0 + tau))
      Gauss(g.m / (1.0 + tau), up * up)
    },
    tau,
    "kl_to_standard",
  )
}

///|
/// JKO step for pure entropy (⇒ heat flow): m' = m (mean is the conserved
/// gauge label of the translation quotient); u' solves u'^2 − u u' − τ = 0.
pub fn Wgf::entropy_only(tau : Double) -> Wgf {
  Wgf(
    (g : Gauss) => {
      let u = g.std()
      let up = (u + (u * u + 4.0 * tau).sqrt()) / 2.0
      Gauss(g.m, up * up)
    },
    tau,
    "entropy_only",
  )
}

///|
pub fn Wgf::flow(self : Wgf, g0 : Gauss, steps : Int32) -> Array[Gauss] {
  let path = Array::make(steps + 1, g0)
  let mut g = g0
  for i in 0..<steps {
    let f = self.jko
    g = f(g)
    path[i + 1] = g
  }
  path
}

///|
test "wgf: JKO recursion has the right fixed point and decays like OU" {
  // stationary point of KL-to-gamma JKO is N(0,1)
  let w = Wgf::kl_to_standard(0.1)
  let f = w.jko
  let g1 = f(Gauss(0.0, 1.0))
  assert_true(@core.close(g1.m, 0.0, 1.0e-12))
  assert_true(@core.close(g1.v, 1.0, 1.0e-12))
  // mean decay m_k = m0 / (1+tau)^k -> m0 e^{-t}
  let path = w.flow(Gauss(1.0, 4.0), 50)
  assert_true(@core.close(path[50].m, @math.exp(-5.0), 0.01))
  // W2 closed form sanity
  assert_true(
    @core.close(Wgf::w2_sq(Gauss(0.0, 1.0), Gauss(1.0, 4.0)), 2.0, 1.0e-12),
  )
}
