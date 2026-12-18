/// T1 Maximum Likelihood Estimation — three specialisations (G1, G2, G4).
/// O: linear-Gaussian MLE = orthogonal projection (Pythagoras).
/// D: exponential-family MLE ⇔ moment matching (convex duality).
/// Q: mixture MLE on the quotient by label symmetry (S2 gauge).

///|
/// ---- O: mle_orthogonal -----------------------------------------------
pub(all) struct LsqFit {
  beta : Array[Double]
  proj : Array[Double]
  resid : Array[Double]
}

///|
/// Least-squares MLE computed as the orthogonal projection of y onto
/// span{1, x}: y = proj + resid with resid ⊥ model space.
pub fn mle_orthogonal(x : Array[Double], y : Array[Double]) -> LsqFit {
  guard x.length() == y.length() && x.length() >= 2 else {
    abort("mle_orthogonal: need x/y of equal length >= 2")
  }
  let n = x.length()
  let ones = Array::make(n, 1.0)
  let ortho = @core.gram_schmidt_ip([ones, x], 1.0, 1.0e-12)
  let coef = @core.project_coeffs(y, ortho, 1.0)
  let proj = @core.reconstruct(coef, ortho)
  // β̂ in the original design basis (equivalent to the normal equations)
  let sx = @core.dot(ones, x)
  let sxx = @core.dot(x, x)
  let sy = @core.dot(ones, y)
  let sxy = @core.dot(x, y)
  let beta = @core.solve2x2(n.to_double(), sx, sx, sxx, sy, sxy)
  { beta, proj, resid: @core.vsub(y, proj), }
}

///|
/// ---- D: mle_dual ------------------------------------------------------
pub(all) struct DualFit {
  eta : Double
  mu : Double
  emp_moment : Double
  model_moment : Double
}

///|
/// Exponential family p(x|η) ∝ exp(ηx − σ²η²/2): the dual objective
/// g(η) = η·x̄ − A(η) is concave and ∇g = x̄ − ∇A(η); its maximiser
/// certifies MLE by moment matching ∇A(η̂) = x̄ (Fenchel duality).
pub fn mle_dual(
  xs : Array[Double],
  sigma : Double,
  lr : Double,
  steps : Int32,
) -> DualFit {
  let xbar = @core.mean(xs)
  let mut eta = 0.0
  for _ in 0..<steps {
    eta = eta + lr * (xbar - sigma * sigma * eta)
  }
  {
    eta,
    mu: sigma * sigma * eta,
    emp_moment: xbar,
    model_moment: sigma * sigma * eta,
  }
}

///|
/// ---- Q: mle_quotient --------------------------------------------------
pub(all) struct MixtureFit {
  mu : Array[Double]
  loglik : Double
  path_ll : Array[Double]
}

///|
/// MLE for ½N(μ1,σ) + ½N(μ2,σ) on the quotient by label swap:
/// grid search on the sorted region (canonical representatives), then EM
/// with canonicalisation each step; the log-likelihood is monotone on the
/// quotient and well-defined (invariant under swapping labels).
pub fn mle_quotient(
  xs : Array[Double],
  sigma : Double,
  iters : Int32,
) -> MixtureFit {
  let model = @edsl.Model::mixture2(sigma)
  let lo = @core.mean(xs) - 4.0 * sigma - 1.0
  let hi = @core.mean(xs) + 4.0 * sigma + 1.0
  let g = 33
  // grid search on the region mu1 <= mu2
  let mut best = [lo, hi]
  let mut best_ll = -1.0e300
  for i in 0..<g {
    for j in i..<g {
      let m1 = lo + (hi - lo) * i.to_double() / (g - 1).to_double()
      let m2 = lo + (hi - lo) * j.to_double() / (g - 1).to_double()
      let ll = model.value([m1, m2], xs)
      if ll > best_ll {
        best_ll = ll
        best = [m1, m2]
      }
    }
  }
  // EM with quotient canonicalisation
  let mut th = @core.canon_pair2(best)
  let path = Array::make(iters + 1, 0.0)
  path[0] = model.value(th, xs)
  for t in 0..<iters {
    // E step: responsibilities with the known equal sigma
    let mut s1 = 0.0
    let mut s2 = 0.0
    let mut w1 = 0.0
    let mut w2 = 0.0
    for k in 0..<xs.length() {
      let a = @core.normal_logpdf(xs[k], th[0], sigma)
      let b = @core.normal_logpdf(xs[k], th[1], sigma)
      let m = if a > b { a } else { b }
      let r1 = @math.exp(a - m)
      let r2 = @math.exp(b - m)
      let r = r1 / (r1 + r2)
      s1 = s1 + r * xs[k]
      w1 = w1 + r
      s2 = s2 + (1.0 - r) * xs[k]
      w2 = w2 + (1.0 - r)
    }
    th = @core.canon_pair2([s1 / w1, s2 / w2])
    path[t + 1] = model.value(th, xs)
  }
  { mu: th, loglik: path[iters], path_ll: path, }
}

///|
test "T1-O: MLE = orthogonal projection (Pythagoras + normal equations)" {
  let x = [0.0, 1.0, 2.0, 3.0, 4.0]
  let y = [1.0, 3.0, 2.0, 5.0, 4.0]
  let fit = mle_orthogonal(x, y)
  @core.expect_near(fit.beta[0], 1.4, 1.0e-9, "beta0")
  @core.expect_near(fit.beta[1], 0.8, 1.0e-9, "beta1")
  // Pythagoras: |y|^2 = |proj|^2 + |resid|^2
  @core.expect_near(
    @core.norm_sq(y),
    @core.norm_sq(fit.proj) + @core.norm_sq(fit.resid),
    1.0e-9,
    "pythagoras",
  )
  // resid ⊥ model space
  let ones = Array::make(5, 1.0)
  @core.expect_near(@core.dot(fit.resid, ones), 0.0, 1.0e-9, "resid ⊥ 1")
  @core.expect_near(@core.dot(fit.resid, x), 0.0, 1.0e-9, "resid ⊥ x")
  // proj = X beta
  let xb = Array::makei(5, i => fit.beta[0] + fit.beta[1] * x[i])
  @core.expect_near(
    @core.norm(@core.vsub(xb, fit.proj)),
    0.0,
    1.0e-9,
    "proj = Xb",
  )
}

///|
test "T1-D: dual MLE = moment matching certificate" {
  let r = @core.Rng(21.0)
  let xs = Array::makei(200, _ => 1.7 + r.next_gaussian())
  let fit = mle_dual(xs, 1.0, 0.1, 300)
  @core.expect_near(fit.model_moment, fit.emp_moment, 1.0e-6, "moment matching")
  @core.expect_near(fit.mu, @core.mean(xs), 1.0e-6, "dual MLE = xbar")
}

///|
test "T1-Q: mixture MLE is well-defined on the label quotient" {
  let r = @core.Rng(5.0)
  let xs = Array::makei(400, _ => {
    if r.next_double() < 0.5 {
      -2.0 + r.next_gaussian()
    } else {
      2.0 + r.next_gaussian()
    }
  })
  let fit = mle_quotient(xs, 1.0, 60)
  @core.expect_near(fit.mu[0], -2.0, 0.35, "mu1")
  @core.expect_near(fit.mu[1], 2.0, 0.35, "mu2")
  // canonical representative is sorted
  assert_true(fit.mu[0] <= fit.mu[1])
  // EM monotone on the quotient
  for t in 1..<fit.path_ll.length() {
    assert_true(fit.path_ll[t] >= fit.path_ll[t - 1] - 1.0e-9)
  }
  // well-definedness: likelihood of sorted rep equals the swapped one
  let model = @edsl.Model::mixture2(1.0)
  @core.expect_near(
    model.value(fit.mu, xs),
    model.value([fit.mu[1], fit.mu[0]], xs),
    1.0e-12,
    "label invariance",
  )
}

///|
test "P: normal equations hold over a 5x3 dataset grid (shift x scale)" {
  for a in 0..<5 {
    for b in 0..<3 {
      let shift = a.to_double() * 0.7
      let scale = 0.5 + b.to_double() * 1.25
      let x = Array::makei(6, i => i.to_double() * scale)
      let y = Array::makei(6, i => {
        shift + 0.8 * i.to_double() * scale + ((i % 3).to_double() - 1.0) * 0.3
      })
      let fit = mle_orthogonal(x, y)
      let mut s0 = 0.0
      let mut s1 = 0.0
      for i in 0..<6 {
        s0 = s0 + fit.resid[i]
        s1 = s1 + fit.resid[i] * x[i]
      }
      // X^T (y - X beta) = 0 for every dataset in the grid
      assert_true(s0.abs() < 1.0e-8)
      assert_true(s1.abs() < 1.0e-8)
    }
  }
}
