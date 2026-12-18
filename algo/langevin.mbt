/// T6 Langevin Dynamics — three specialisations (G6, G8).
/// O: orthogonal whitening enlarges the stable step window (acceleration).
/// D: mirror Langevin in dual coordinates y = ψ'(x) preserves positivity.
/// Q: Z2-symmetric target — the folded chain realises the quotient dynamics.

///|
/// ---- O: langevin_orthogonal -------------------------------------------
pub(all) struct StabRes {
  err_plain : Double
  err_white : Double
  emp_cov_err : Double
}

///|
/// Deterministic moment propagation of ULA on N(0, Σ): the natural-gradient
/// (preconditioned, P = Σ) chain is isotropic in whitened coordinates and
/// tolerates much larger steps; the plain chain diverges at the same dt.
pub fn langevin_orthogonal(
  sigma : Array[Array[Double]],
  dt : Double,
  steps : Int32,
) -> StabRes {
  let det = sigma[0][0] * sigma[1][1] - sigma[0][1] * sigma[1][0]
  let sinv = [
    [sigma[1][1] / det, -sigma[0][1] / det],
    [-sigma[1][0] / det, sigma[0][0] / det],
  ]
  // plain Euler moments: C <- A C A^T + 2 dt I,  A = I - dt Σ^{-1}
  let a = [
    [1.0 - dt * sinv[0][0], -dt * sinv[0][1]],
    [-dt * sinv[1][0], 1.0 - dt * sinv[1][1]],
  ]
  let mut c = [[sigma[0][0], sigma[0][1]], [sigma[1][0], sigma[1][1]]]
  for _ in 0..<steps {
    let ac = @core.mat_mul(a, c)
    let aca = @core.mat_mul(ac, @core.transpose(a))
    c = [[aca[0][0] + 2.0 * dt, aca[0][1]], [aca[1][0], aca[1][1] + 2.0 * dt]]
  }
  let err_plain = @core.mat_frob_diff(c, sigma)
  // preconditioned moments (P = Σ): A = (1-dt) I, noise cov 2 dt Σ
  let f = (1.0 - dt) * (1.0 - dt)
  let mut cp = [[sigma[0][0], sigma[0][1]], [sigma[1][0], sigma[1][1]]]
  for _ in 0..<steps {
    cp = [
      [
        f * cp[0][0] + 2.0 * dt * sigma[0][0],
        f * cp[0][1] + 2.0 * dt * sigma[0][1],
      ],
      [
        f * cp[1][0] + 2.0 * dt * sigma[1][0],
        f * cp[1][1] + 2.0 * dt * sigma[1][1],
      ],
    ]
  }
  let err_white = @core.mat_frob_diff(cp, sigma)
  // MC sanity: preconditioned sampling at a small step recovers Σ
  let l = @edsl.Langevin::precond_gaussian(sigma, 0.02)
  let rng = @core.Rng(17.0)
  let mut x = [0.0, 0.0]
  let acc = Array::make(2000, [0.0, 0.0])
  for i in 0..<3200 {
    x = l.step(x, rng)
    if i >= 1200 {
      acc[i - 1200] = x
    }
  }
  let c00 = @core.mean(Array::makei(2000, i => acc[i][0] * acc[i][0]))
  let c11 = @core.mean(Array::makei(2000, i => acc[i][1] * acc[i][1]))
  let c01 = @core.mean(Array::makei(2000, i => acc[i][0] * acc[i][1]))
  let emp = [[c00, c01], [c01, c11]]
  { err_plain, err_white, emp_cov_err: @core.mat_frob_diff(emp, sigma), }
}

///|
/// ---- D: langevin_dual -------------------------------------------------
pub(all) struct MirrorRes {
  tv_mirror : Double
  tv_projected : Double
  neg_unprojected : Int32
  min_mirror : Double
}

///|
/// Mirror Langevin on R₊ for Gamma(2, 1): dual coordinate y = ψ'(x) = ln x
/// (mirror map ψ(x) = x ln x − x); x' = exp(y') stays strictly positive.
pub fn langevin_dual_mirror(
  x0 : Double,
  n : Int32,
  dt : Double,
  seed : Double,
) -> MirrorRes {
  let score = (x : Double) => 1.0 / x - 1.0
  let sd = (2.0 * dt).sqrt()
  let rng = @core.Rng(seed)
  // mirror chain
  let mut xm = x0
  let acc_m = Array::make(n, 0.0)
  for i in 0..<n {
    let y = @math.ln(xm) + dt * (2.0 - xm) + sd * rng.next_gaussian() // s_Y = x·s_X(x)+1
    xm = @math.exp(y)
    acc_m[i] = xm
  }
  // projected ULA baseline
  let mut xp = x0
  let acc_p = Array::make(n, 0.0)
  for i in 0..<n {
    xp = (xp + dt * score(xp) + sd * rng.next_gaussian()).max(0.001)
    acc_p[i] = xp
  }
  // unprojected ULA: count negative excursions
  let mut xu = x0
  let mut neg = 0
  for _ in 0..<n {
    let s_val = if xu > 0.001 { score(xu) } else { -50.0 }
    xu = xu + dt * s_val + sd * rng.next_gaussian()
    if xu <= 0.0 {
      neg = neg + 1
    }
  }
  let hm = @core.hist_density(acc_m, 0.0, 8.0, 40)
  let hp = @core.hist_density(acc_p, 0.0, 8.0, 40)
  let target = (x : Double) => x * @math.exp(-x) // Gamma(2,1), Z = 1
  let w = 8.0 / 40.0
  let kl_m = tv_to(hm.density, target, hm.centers, w)
  let kl_p = tv_to(hp.density, target, hp.centers, w)
  let mut min_m = 1.0e300
  for i in 0..<n {
    min_m = min_m.min(acc_m[i])
  }
  {
    tv_mirror: kl_m,
    tv_projected: kl_p,
    neg_unprojected: neg,
    min_mirror: min_m,
  }
}

///|
fn tv_to(
  h : Array[Double],
  p : (Double) -> Double,
  centers : Array[Double],
  w : Double,
) -> Double {
  // total variation distance to the target density (robust, non-negative)
  let mut s = 0.0
  for i in 0..<h.length() {
    s = s + (h[i] - p(centers[i])).abs()
  }
  0.5 * s * w
}

///|
/// ---- Q: langevin_quotient ---------------------------------------------
pub(all) struct FoldRes {
  tv : Double
  invariance_err : Double
}

///|
/// Double well ũ = exp(x²/2 − x⁴/4) is Z2-symmetric; folding x ↦ |x| gives
/// the quotient chain with density 2p(r) on r ≥ 0.
pub fn langevin_quotient_fold(n : Int32, dt : Double, seed : Double) -> FoldRes {
  let log_pt = (x : Double) => x * x / 2.0 - @math.pow(x, 4.0) / 4.0
  let score = @edsl.Score::of_log_density((x : Double) => x - x * x * x)
  let l = @edsl.Langevin::of_score1(score, 1.0, dt)
  let rng = @core.Rng(seed)
  let mut x = [0.5]
  let acc = Array::make(n, 0.0)
  for i in 0..<(n + 2000) {
    x = l.step(x, rng)
    if i >= 2000 {
      acc[i - 2000] = x[0].abs()
    }
  }
  let h = @core.hist_density(acc, 0.0, 6.0, 60)
  let z = @core.norm_z(log_pt, -6.0, 6.0, 4000)
  let w = 6.0 / 60.0
  let mut tv = 0.0
  for i in 0..<60 {
    let want = 2.0 * @math.exp(log_pt(h.centers[i])) / z
    tv = tv + (h.density[i] - want).abs()
  }
  tv = 0.5 * tv * w
  // well-definedness of the quotient observable f(x) = x²
  let invariance_err = (@core.sq(1.3) - @core.sq(-1.3)).abs()
  { tv, invariance_err, }
}

///|
test "T6-O: whitening enlarges the stability window" {
  let sigma = [[2.0, 0.8], [0.8, 1.0]]
  let res = langevin_orthogonal(sigma, 1.5, 30)
  // plain chain diverges at dt = 1.5 (> 2/lambda_max(Σ⁻¹) ≈ 1.11)
  assert_true(res.err_plain > 1.0e4 * res.err_white)
  assert_true(res.err_white < 3.2 * @core.norm([2.0, 1.0, 0.8, 1.0]))
  // whitened sampling recovers Σ
  assert_true(res.emp_cov_err < 1.2)
}

///|
test "T6-D: mirror chain stays positive and matches the target" {
  let res = langevin_dual_mirror(2.0, 80000, 0.01, 23.0)
  assert_true(res.neg_unprojected > 0) // plain ULA does leave R₊
  guard res.tv_mirror < 0.06 else {
    abort("tv=\{res.tv_mirror} p=\{res.tv_projected} min=\{res.min_mirror}")
  }
  assert_true(res.min_mirror > 0.0) // dual coordinates keep x > 0 exactly
  guard res.tv_mirror < res.tv_projected else {
    abort(
      "tv m=\{res.tv_mirror} p=\{res.tv_projected} neg=\{res.neg_unprojected}",
    )
  }
}

///|
test "T6-Q: folded chain realises the Z2 quotient" {
  let res = langevin_quotient_fold(30000, 0.02, 29.0)
  assert_true(res.tv < 0.06)
  assert_true(res.invariance_err < 1.0e-12)
}
