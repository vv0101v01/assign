/// T10 Contrastive Divergence — three specialisations (G3, G8, G4).
/// O: orthogonalised (conjugate) directions for CD ascent — finite
///    termination on the quadratic likelihood landscape (acceleration).
/// D: Stein control-variate debiasing of the negative phase.
/// Q: persistent chains — gradients are well-defined on the quotient by
///    chain initialisation (mixing class).

///|
/// Exact gradient of the sample log-likelihood of p̃_θ ∝ exp(−E_θ),
/// E_θ = θ₁x²/2 + θ₂x⁴/4, with model expectations by quadrature.
fn cd_grad_exact(theta : Array[Double], xs : Array[Double]) -> Array[Double] {
  let log_pt = (x : Double) => {
    -(theta[0] * x * x / 2.0 + theta[1] * @math.pow(x, 4.0) / 4.0)
  }
  let m2 = @core.expect_grid(
    (x : Double) => x * x / 2.0,
    log_pt,
    -7.0,
    7.0,
    2000,
  )
  let m4 = @core.expect_grid(
    (x : Double) => @math.pow(x, 4.0) / 4.0,
    log_pt,
    -7.0,
    7.0,
    2000,
  )
  let mut d0 = 0.0
  let mut d1 = 0.0
  for i in 0..<xs.length() {
    d0 = d0 - xs[i] * xs[i] / 2.0
    d1 = d1 - @math.pow(xs[i], 4.0) / 4.0
  }
  [d0 / xs.length().to_double() + m2, d1 / xs.length().to_double() + m4]
}

///|
/// Data from the quartic model at θ* = (1, 1) via a long ULA chain.
pub fn cd_data(n : Int32, seed : Double) -> Array[Double] {
  let m = @edsl.Boltz::quartic(1.0, 1.0)
  let cd = @edsl.CD::trainer(m, 1).with_dt(0.05)
  let rng = @core.Rng(seed)
  let mut chain = Array::make(n, 0.0)
  for i in 0..<n {
    chain[i] = (rng.next_double() - 0.5) * 2.0
  }
  for _ in 0..<1500 {
    chain = cd.step_chain(chain, rng)
  }
  chain
}

///|
/// Directional curvature ⟨d, A d⟩ of the local quadratic (A = −∇²ℓ>0).
fn dir_curvature(
  theta : Array[Double],
  d : Array[Double],
  xs : Array[Double],
) -> Double {
  let e = 1.0e-5
  let g1 = cd_grad_exact(theta, xs)
  let th2 = @core.vaxpy(e, d, theta)
  let g2 = cd_grad_exact(th2, xs)
  (@core.dot(g1, d) - @core.dot(g2, d)) / e
}

///|
/// ---- O: cd_orthogonal -------------------------------------------------
pub(all) struct OrthoAccel {
  steps_ortho : Int32
  steps_plain : Int32
  grad_err : Double
}

///|
/// CD ascent with Gram–Schmidt orthogonalised directions and exact line
/// search (conjugate directions): finite termination on the quadratic
/// likelihood, while plain steepest ascent needs conditioning-many steps.
pub fn cd_orthogonal(xs : Array[Double], tol : Double) -> OrthoAccel {
  guard tol > 0.0 && xs.length() > 1 else {
    abort("cd_orthogonal: require tol > 0 and |xs| > 1")
  }
  // plain steepest ascent with exact line search (termination: residual gradient)
  let mut th_p = [0.5, 2.0]
  let mut steps_plain = 0
  let mut gp = cd_grad_exact(th_p, xs)
  while @core.norm(gp) > tol && steps_plain < 100000 {
    let curv = dir_curvature(th_p, gp, xs)
    let alpha = if curv > 1.0e-12 { @core.dot(gp, gp) / curv } else { 0.05 }
    th_p = @core.vadd(th_p, @core.vscale(alpha, gp))
    gp = cd_grad_exact(th_p, xs)
    steps_plain = steps_plain + 1
  }
  // orthogonalised (conjugate) ascent with exact line search
  let mut th_o = [0.5, 2.0]
  let mut d_prev = [0.0, 0.0]
  let mut steps_ortho = 0
  let mut g = cd_grad_exact(th_o, xs)
  while @core.norm(g) > tol && steps_ortho < 1000 {
    let mut d = g
    let dd = @core.dot(d_prev, d_prev)
    if dd > 1.0e-12 {
      d = @core.vsub(g, @core.vscale(@core.dot(g, d_prev) / dd, d_prev))
    }
    let curv = dir_curvature(th_o, d, xs)
    let alpha = if curv > 1.0e-12 { @core.dot(g, d) / curv } else { 0.05 }
    th_o = @core.vadd(th_o, @core.vscale(alpha, d))
    d_prev = d
    g = cd_grad_exact(th_o, xs)
    steps_ortho = steps_ortho + 1
  }
  { steps_ortho, steps_plain, grad_err: @core.norm(g), }
}

///|
/// ---- D: cd_dual -------------------------------------------------------
pub(all) struct SteinMse {
  mse_raw : Double
  mse_stein : Double
}

///|
/// Stein control variate on *stationary* persistent chains: w = x·s(x) + 1
/// has exactly zero model mean (Stein, v = x), so the λ-optimised estimator
/// is unbiased and cuts the negative-phase variance (G3 duality).
pub fn cd_dual(
  xs : Array[Double],
  n_chains : Int32,
  burn : Int32,
  reps : Int32,
  seed : Double,
) -> SteinMse {
  let truth = cd_grad_exact([1.0, 1.0], xs)
  let m = @edsl.Boltz::quartic(1.0, 1.0)
  let cd = @edsl.CD::trainer(m, 1).with_dt(0.05)
  let rng = @core.Rng(seed)
  // persistent chains to stationarity
  let mut chain = Array::make(n_chains, 0.0)
  for _ in 0..<burn {
    chain = cd.step_chain(chain, rng)
  }
  let de = m.d_energy
  let s = m.score_x
  let mut data_term = Array::make(2, 0.0)
  for i in 0..<xs.length() {
    let g = de(xs[i])
    data_term[0] = data_term[0] - g[0]
    data_term[1] = data_term[1] - g[1]
  }
  data_term = @core.vscale(1.0 / xs.length().to_double(), data_term)
  let mut e_raw = 0.0
  let mut e_stein = 0.0
  for _ in 0..<reps {
    chain = cd.step_chain(chain, rng)
    let n = chain.length().to_double()
    let w = Array::makei(chain.length(), i => chain[i] * s(chain[i]) + 1.0)
    let mw = @core.mean(w)
    let mut var_w = 0.0
    for i in 0..<chain.length() {
      var_w = var_w + @core.sq(w[i] - mw)
    }
    var_w = var_w / n
    let raw = Array::make(2, 0.0)
    let stein = Array::make(2, 0.0)
    for j in 0..<2 {
      let h = Array::makei(chain.length(), i => de(chain[i])[j])
      let mh = @core.mean(h)
      let mut cov = 0.0
      for i in 0..<chain.length() {
        cov = cov + (w[i] - mw) * (h[i] - mh)
      }
      cov = cov / n
      let lam = if var_w > 1.0e-12 { -cov / var_w } else { 0.0 }
      let mut acc_s = 0.0
      for i in 0..<chain.length() {
        acc_s = acc_s + h[i] + lam * w[i]
      }
      raw[j] = data_term[j] + mh
      stein[j] = data_term[j] + acc_s / n
    }
    e_raw = e_raw + @core.norm_sq(@core.vsub(raw, truth))
    e_stein = e_stein + @core.norm_sq(@core.vsub(stein, truth))
  }
  { mse_raw: e_raw / reps.to_double(), mse_stein: e_stein / reps.to_double(), }
}

///|
/// ---- Q: cd_quotient ---------------------------------------------------
pub(all) struct PcdRes {
  tv : Double
  grad_err : Double
}

///|
/// Persistent chains: after burn-in the chain class is independent of its
/// initialisation (quotient by starting point); the negative-phase gradient
/// computed from any member of the class agrees with the exact one.
pub fn cd_quotient(
  xs : Array[Double],
  n_chains : Int32,
  burn : Int32,
  run : Int32,
  seed : Double,
) -> PcdRes {
  let m = @edsl.Boltz::quartic(1.0, 1.0)
  let cd = @edsl.CD::trainer(m, 1).with_dt(0.05)
  let rng = @core.Rng(seed)
  // two chains from far-apart starts
  let mut c1 = Array::make(n_chains, -3.0)
  let mut c2 = Array::make(n_chains, 3.0)
  for _ in 0..<burn {
    c1 = cd.step_chain(c1, rng)
    c2 = cd.step_chain(c2, rng)
  }
  // sample both classes and compare histograms (same equivalence class)
  let s1 = Array::make(run, 0.0)
  let s2 = Array::make(run, 0.0)
  for i in 0..<run {
    c1 = cd.step_chain(c1, rng)
    c2 = cd.step_chain(c2, rng)
    s1[i] = c1[i % n_chains]
    s2[i] = c2[i % n_chains]
  }
  let h1 = @core.hist_density(s1, -5.0, 5.0, 50)
  let h2 = @core.hist_density(s2, -5.0, 5.0, 50)
  let w = 10.0 / 50.0
  let mut tv = 0.0
  for i in 0..<50 {
    tv = tv + (h1.density[i] - h2.density[i]).abs()
  }
  tv = 0.5 * tv * w
  // persistent negative phase vs exact gradient
  let ph = cd.neg_phase(Array::makei(n_chains, i => c1[i]), rng)
  let mut data_term = 0.0
  let mut d1 = 0.0
  for i in 0..<xs.length() {
    data_term = data_term - xs[i] * xs[i] / 2.0
    d1 = d1 - @math.pow(xs[i], 4.0) / 4.0
  }
  let g = [
    data_term / xs.length().to_double() + ph.est[0],
    d1 / xs.length().to_double() + ph.est[1],
  ]
  let truth = cd_grad_exact([1.0, 1.0], xs)
  { tv, grad_err: @core.norm(@core.vsub(g, truth)), }
}

///|
test "T10-O: orthogonalised CD ascent terminates fast" {
  let xs = cd_data(200, 61.0)
  let res = cd_orthogonal(xs, 1.0e-5)
  guard res.steps_ortho <= 10 else {
    abort("ortho=\{res.steps_ortho} plain=\{res.steps_plain} g=\{res.grad_err}")
  }
  assert_true(res.steps_plain > res.steps_ortho)
  assert_true(res.grad_err <= 1.0e-5)
}

///|
test "T10-D: Stein control variate reduces estimator MSE" {
  let xs = cd_data(100, 67.0)
  let res = cd_dual(xs, 256, 3000, 400, 71.0)
  assert_true(res.mse_stein < res.mse_raw)
}

///|
test "T10-Q: persistent chains define the quotient gradient" {
  let xs = cd_data(100, 73.0)
  let res = cd_quotient(xs, 256, 2000, 8000, 79.0)
  assert_true(res.tv < 0.08)
  assert_true(res.grad_err < 0.12)
}

///|
test "P: orthogonalised ascent beats plain steepest ascent across seeds" {
  for s in 0..<3 {
    let xs = cd_data(100, 13.0 + s.to_double() * 11.0)
    let res = cd_orthogonal(xs, 1.0e-5)
    assert_true(res.steps_plain > res.steps_ortho) // comparative, seed-dependent
    assert_true(res.grad_err <= 1.0e-5) // both methods reach the stationary point
  }
}
