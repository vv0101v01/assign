/// T5 Score Matching — three specialisations (G2, G3, G8).
/// O: series score matching = orthogonal projection of the true score
///    (exact quadratic minimisation of the Hyvärinen objective).
/// D: Stein matching — dual characterisation via integration by parts.
/// Q: Hyvärinen objective is invariant on log-potentials modulo constants,
///    so unnormalised models can be fit on the quotient.

///|
/// Solve min_θ J(θ) = E_p[½ s_θ² + ∂s_θ] for s_θ(x) = Σ θ_i x^{e_i}:
/// J is quadratic, J(θ) = ½θᵀMθ + cᵀθ with M_ij = E[x^{e_i+e_j}],
/// c_i = E[e_i x^{e_i−1}]; the minimiser is the orthogonal projection of
/// the true score onto span{x^{e_i}} in L²(p).
fn score_fit_quad(
  exps : Array[Int32],
  log_pt : (Double) -> Double,
  a : Double,
  b : Double,
  n : Int32,
) -> Array[Double] {
  let d = exps.length()
  let m = Array::makei(d, i => {
    Array::makei(d, j => {
      @core.expect_grid(
        (x : Double) => @math.pow(x, (exps[i] + exps[j]).to_double()),
        log_pt,
        a,
        b,
        n,
      )
    })
  })
  let c = Array::makei(d, i => {
    let e = exps[i]
    if e == 0 {
      0.0
    } else {
      e.to_double() *
      @core.expect_grid(
        (x : Double) => @math.pow(x, (e - 1).to_double()),
        log_pt,
        a,
        b,
        n,
      )
    }
  })
  @core.solve_dense(m, @core.vscale(-1.0, c))
}

///|
fn poly_eval(theta : Array[Double], exps : Array[Int32], x : Double) -> Double {
  let mut s = 0.0
  for i in 0..<theta.length() {
    s = s + theta[i] * @math.pow(x, exps[i].to_double())
  }
  s
}

///|
/// ---- O: score_orthogonal ---------------------------------------------
pub(all) struct ScoreFit {
  theta : Array[Double]
  j_value : Double
  identity_err : Double
}

///|
pub fn score_orthogonal() -> ScoreFit {
  // target p = N(0,1), basis {1, x, x^2, x^3}
  let log_p = (x : Double) => @core.normal_logpdf(x, 0.0, 1.0)
  let exps = [0, 1, 2, 3]
  let theta = score_fit_quad(exps, log_p, -9.0, 9.0, 3000)
  let s = (x : Double) => poly_eval(theta, exps, x)
  let ds = (x : Double) => {
    let mut v = 0.0
    for i in 1..<exps.length() {
      v = v +
        theta[i] * exps[i].to_double() * @math.pow(x, (exps[i] - 1).to_double())
    }
    v
  }
  let j = @core.expect_grid(
    (x : Double) => 0.5 * s(x) * s(x) + ds(x),
    log_p,
    -9.0,
    9.0,
    3000,
  )
  // Hyvärinen identity: J = ½E[(s − s_p)²] − ½E[s_p²], s_p = −x
  let lhs = j
  let rhs = @core.expect_grid(
      (x : Double) => 0.5 * @core.sq(s(x) + x),
      log_p,
      -9.0,
      9.0,
      3000,
    ) -
    @core.expect_grid((x : Double) => 0.5 * x * x, log_p, -9.0, 9.0, 3000)
  { theta, j_value: j, identity_err: (lhs - rhs).abs(), }
}

///|
/// ---- D: score_dual ----------------------------------------------------
pub(all) struct SteinFit {
  theta : Array[Double]
  residuals : Array[Double]
}

///|
/// Stein matching: s is characterised dually by E_p[s·v] = −E_p[v′] for all
/// test functions v; solving the moment system in tests {1, x, x², x³}
/// recovers the same score (method of moments = dual of Hyvärinen).
pub fn score_dual() -> SteinFit {
  let log_p = (x : Double) => @core.normal_logpdf(x, 0.0, 1.0)
  let exps = [0, 1, 2, 3]
  let d = 4
  // row k: Σ_j θ_j E[x^{j+k}] = −E[v_k′], v_k = x^k
  let m = Array::makei(d, k => {
    Array::makei(d, j => {
      @core.expect_grid(
        (x : Double) => @math.pow(x, (exps[j] + k).to_double()),
        log_p,
        -9.0,
        9.0,
        3000,
      )
    })
  })
  let rhs = Array::makei(d, k => {
    if k == 0 {
      0.0
    } else {
      -k.to_double() *
      @core.expect_grid(
        (x : Double) => @math.pow(x, (k - 1).to_double()),
        log_p,
        -9.0,
        9.0,
        3000,
      )
    }
  })
  let theta = @core.solve_dense(m, rhs)
  // verify the Stein pairing residuals
  let s = (x : Double) => poly_eval(theta, exps, x)
  let res = Array::makei(d, k => {
    let v = (x : Double) => @math.pow(x, k.to_double())
    let dv = (x : Double) => {
      if k == 0 {
        0.0
      } else {
        k.to_double() * @math.pow(x, (k - 1).to_double())
      }
    }
    @core.stein_residual(s, v, dv, log_p, -9.0, 9.0, 3000)
  })
  { theta, residuals: res, }
}

///|
/// ---- Q: score_quotient ------------------------------------------------
pub(all) struct QuotScore {
  theta : Array[Double]
  invariance : Array[Double]
}

///|
/// Unnormalised double well log p̃ = z²/2 − z⁴/4 (no Z needed): fit
/// s_θ = θ₁x + θ₂x³ by minimising the Hyvärinen objective, which depends
/// only on the class [log p̃] ∈ C^∞ / constants.
pub fn score_quotient() -> QuotScore {
  let log_pt = (x : Double) => x * x / 2.0 - @math.pow(x, 4.0) / 4.0
  let exps = [1, 3]
  let theta = score_fit_quad(exps, log_pt, -6.0, 6.0, 3000)
  // invariance: J(c·p̃) = J(p̃) for arbitrary positive rescalings
  let s = (x : Double) => poly_eval(theta, exps, x)
  let ds = (x : Double) => theta[0] + 3.0 * theta[1] * x * x
  let j = (shift : Double) => {
    @core.expect_grid(
      (x : Double) => 0.5 * s(x) * s(x) + ds(x),
      (x : Double) => log_pt(x) + shift,
      -6.0,
      6.0,
      3000,
    )
  }
  { theta, invariance: [j(0.0), j(@math.ln(0.01)), j(@math.ln(100.0))], }
}

///|
test "T5-O: orthogonal series recovers the Gaussian score" {
  let fit = score_orthogonal()
  @core.expect_near(fit.theta[0], 0.0, 1.0e-6, "theta0")
  @core.expect_near(fit.theta[1], -1.0, 1.0e-6, "theta1")
  @core.expect_near(fit.theta[2], 0.0, 1.0e-6, "theta2")
  @core.expect_near(fit.theta[3], 0.0, 1.0e-6, "theta3")
  assert_true(fit.identity_err < 1.0e-8)
  @core.expect_near(fit.j_value, -0.5, 1.0e-6, "J* = -1/2")
}

///|
test "T5-D: Stein matching equals orthogonal matching (duality)" {
  let stein = score_dual()
  let ortho = score_orthogonal()
  for i in 0..<4 {
    @core.expect_near(stein.theta[i], ortho.theta[i], 1.0e-5, "dual = primal")
    assert_true(stein.residuals[i].abs() < 1.0e-8)
  }
}

///|
test "T5-Q: objective descends to log-potentials modulo constants" {
  let fit = score_quotient()
  @core.expect_near(fit.theta[0], 1.0, 1.0e-4, "theta1 = 1")
  @core.expect_near(fit.theta[1], -1.0, 1.0e-4, "theta2 = -1")
  @core.expect_near(
    fit.invariance[0],
    fit.invariance[1],
    1.0e-9,
    "J invariant (c=0.01)",
  )
  @core.expect_near(
    fit.invariance[0],
    fit.invariance[2],
    1.0e-9,
    "J invariant (c=100)",
  )
}
