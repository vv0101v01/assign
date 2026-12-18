/// T9 Fisher Information Matrix — three specialisations (G8, G2, G4).
/// O: orthogonal diagonalisation + natural gradient (one-step Newton).
/// D: Cramér–Rao duality: Var ≥ I⁻¹, FIM = E[score scoreᵀ] = −E[H].
/// Q: Schur complement = efficient information on the nuisance quotient.

///|
/// ---- O: fim_orthogonal -----------------------------------------------
pub(all) struct NatAccel {
  nat_steps : Int32
  plain_steps : Int32
  l1 : Double
  l2 : Double
}

///|
/// Anisotropic quadratic likelihood (Gaussian (μ, σ) FIM = diag(n/σ², 2n/σ²)):
/// the natural gradient I⁻¹∇ℓ is a Newton step — 1 step for any conditioning —
/// while plain ascent with a fixed stable lr needs Ω(κ) iterations.
pub fn fim_orthogonal(
  x_hat : Array[Double],
  n : Int32,
  sigma : Double,
) -> NatAccel {
  guard n > 0 && sigma > 0.0 && x_hat.length() == 2 else {
    abort("fim_orthogonal: require n > 0, sigma > 0, 2-parameter x_hat")
  }
  let i1 = n.to_double() / (sigma * sigma)
  let i2 = 2.0 * n.to_double() / (sigma * sigma)
  let fim = @edsl.Fisher::of_normal(n, sigma)
  let grad = (th : Array[Double]) => {
    [i1 * (x_hat[0] - th[0]), i2 * (x_hat[1] - th[1])]
  }
  // natural ascent
  let mut th = [1.0, 3.0]
  let mut nat_steps = 0
  while @core.norm(@core.vsub(th, x_hat)) > 1.0e-6 && nat_steps < 100 {
    let ng = fim.natural_grad(grad(th))
    th = @core.vadd(th, ng)
    nat_steps = nat_steps + 1
  }
  // plain ascent with a stable fixed lr (< 2/λmax)
  let mut th2 = [1.0, 3.0]
  let mut plain_steps = 0
  while @core.norm(@core.vsub(th2, x_hat)) > 1.0e-6 && plain_steps < 10000 {
    let g = grad(th2)
    th2 = [th2[0] + 0.07 * g[0], th2[1] + 0.07 * g[1]]
    plain_steps = plain_steps + 1
  }
  let e = fim.eig()
  { nat_steps, plain_steps, l1: e.l1, l2: e.l2, }
}

///|
/// ---- D: fim_dual ------------------------------------------------------
pub(all) struct CrRes {
  var_mean : Double
  cr_bound : Double
  score_cov_err : Double
}

///|
/// Cramér–Rao: for the sufficient statistic x̂ the bound is saturated,
/// Var(x̂) = σ²/n = 1/I(μ); and I = E[score scoreᵀ] (duality, G8).
pub fn fim_dual(
  m_exp : Int32,
  n : Int32,
  mu : Double,
  sigma : Double,
  seed : Double,
) -> CrRes {
  let rng = @core.Rng(seed)
  let means = Array::makei(m_exp, _ => {
    let mut s = 0.0
    for _ in 0..<n {
      s = s + mu + sigma * rng.next_gaussian()
    }
    s / n.to_double()
  })
  let var_mean = @core.variance(means)
  let cr_bound = sigma * sigma / n.to_double()
  // per-observation score covariance vs analytic per-observation FIM
  let s1 = Array::make(m_exp * n, 0.0)
  let s2 = Array::make(m_exp * n, 0.0)
  let mut idx = 0
  for _ in 0..<m_exp {
    // reconstruct one observation stream per experiment (fresh draws)
    for _ in 0..<n {
      let x = mu + sigma * rng.next_gaussian()
      s1[idx] = (x - mu) / (sigma * sigma)
      s2[idx] = -1.0 / sigma + @core.sq(x - mu) / (sigma * sigma * sigma)
      idx = idx + 1
    }
  }
  let c11 = @core.mean(Array::makei(idx, i => s1[i] * s1[i]))
  let c22 = @core.mean(Array::makei(idx, i => s2[i] * s2[i]))
  let c12 = @core.mean(Array::makei(idx, i => s1[i] * s2[i]))
  let want11 = 1.0 / (sigma * sigma)
  let want22 = 2.0 / (sigma * sigma)
  let err1 = (c11 - want11).abs()
  let err2 = (c22 - want22).abs()
  let err3 = c12.abs()
  { var_mean, cr_bound, score_cov_err: err1.max(err2).max(err3), }
}

///|
/// ---- Q: fim_quotient --------------------------------------------------
pub(all) struct EffRes {
  eff : Double
  eff_transformed : Double
  var_ols : Double
  cr_eff : Double
}

///|
/// Balanced design y = θ₁ + θ₂c + ε (c ∈ {0,1}): I = [[100,50],[50,50]].
/// The efficient information for θ₁ after quotienting the nuisance θ₂ is the
/// Schur complement, invariant under reparameterisation of the nuisance.
pub fn fim_quotient(m_exp : Int32, seed : Double) -> EffRes {
  let i_mat = [[100.0, 50.0], [50.0, 50.0]]
  let eff = @core.schur2(i_mat, 0, 1)
  // nuisance gauge: θ₂' = 2θ₂  ⇒  I' = J⁻ᵀ I J⁻¹
  let i2 = [[100.0, 25.0], [25.0, 12.5]]
  let eff2 = @core.schur2(i2, 0, 1)
  // OLS simulation: var(θ̂₁) should saturate 1/I_eff
  let rng = @core.Rng(seed)
  let ests = Array::make(m_exp, 0.0)
  for e in 0..<m_exp {
    // 50 zeros and 50 ones in the design
    let mut sy0 = 0.0
    let mut sy1 = 0.0
    for _ in 0..<50 {
      sy0 = sy0 + 1.0 + rng.next_gaussian()
    }
    for _ in 0..<50 {
      sy1 = sy1 + 3.0 + rng.next_gaussian()
    }
    // XᵀX = [[100,50],[50,50]], Xᵀy = [sy0+sy1, sy1]
    let th = @core.solve2x2(100.0, 50.0, 50.0, 50.0, sy0 + sy1, sy1)
    ests[e] = th[0]
  }
  {
    eff,
    eff_transformed: eff2,
    var_ols: @core.variance(ests),
    cr_eff: 1.0 / eff,
  }
}

///|
test "T9-O: natural gradient converges in one step (orthogonal metric)" {
  let res = fim_orthogonal([0.5, 2.0], 50, 2.0)
  assert_true(res.nat_steps == 1)
  assert_true(res.plain_steps > 40)
  @core.expect_near(res.l1 + res.l2, 37.5, 1.0e-9, "trace I")
  @core.expect_near(res.l1 * res.l2, 312.5, 1.0e-6, "det I")
}

///|
test "T9-D: Cramér–Rao equality and score covariance duality" {
  let res = fim_dual(1200, 50, 1.0, 2.0, 41.0)
  @core.expect_near(res.var_mean, res.cr_bound, 0.015, "Var(x̂) = 1/I")
  assert_true(res.score_cov_err < 0.02)
}

///|
test "T9-Q: efficient information is gauge invariant on the nuisance quotient" {
  let res = fim_quotient(600, 43.0)
  @core.expect_near(res.eff, 50.0, 1.0e-9, "Schur complement")
  @core.expect_near(
    res.eff_transformed,
    50.0,
    1.0e-9,
    "invariant under θ₂ gauge",
  )
  @core.expect_near(
    res.var_ols,
    res.cr_eff,
    0.006,
    "OLS saturates efficient CR",
  )
}

///|
test "P: natural gradient is 1-step for any (n, sigma, x_hat) in the grid" {
  for ni in 0..<3 {
    for si in 0..<3 {
      let n = 20 + ni * 30
      let sigma = 1.0 + si.to_double() * 1.5
      let x_hat = [0.2 * si.to_double(), sigma + 0.5]
      let res = fim_orthogonal(x_hat, n, sigma)
      // Newton universality: ONE step for every (n, sigma, x_hat) …
      assert_true(res.nat_steps == 1)
      // … while no single fixed lr is Newton for all inputs: plain ascent
      // never lands in one step (slow, or divergent up to the 10000 cap)
      assert_true(res.plain_steps > 1)
    }
  }
}
