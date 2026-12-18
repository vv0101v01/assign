/// T4 Change of Variables — three specialisations (G5).
/// O: rotation flow — volume-preserving orthogonal Jacobian.
/// D: pushforward/pullback duality ⟨f, T_#μ⟩ = ⟨f∘T, μ⟩.
/// Q: quotient by SO(2) — radial map becomes 1-D change of variables.

///|
/// ---- O: cov_orthogonal ------------------------------------------------
pub(all) struct CovOrtho {
  det_abs : Double
  point_err : Double
  mass_p : Double
  mass_q : Double
  compose_err : Double
}

///|
/// Rotation R_θ preserves volume (|det J| = 1) and commposes as angles add;
/// the pushforward of p(x,y) = exp(−x²/2 − y²/4) is q(Rx) = p(x).
pub fn cov_orthogonal(theta : Double) -> CovOrtho {
  let fl = @edsl.Flow::rotation(theta)
  let log_p = (v : Array[Double]) => -0.5 * v[0] * v[0] - 0.25 * v[1] * v[1]
  let q = fl.push_density(log_p)
  // |det J| = 1: compare the analytic log_det with a numeric Jacobian
  let eps = 1.0e-6
  let x0 = [0.3, -0.7]
  let fwd = fl.fwd
  let j1 = (fwd([x0[0] + eps, x0[1]])[0] - fwd([x0[0] - eps, x0[1]])[0]) /
    (2.0 * eps)
  let j2 = (fwd([x0[0] + eps, x0[1]])[1] - fwd([x0[0] - eps, x0[1]])[1]) /
    (2.0 * eps)
  let j3 = (fwd([x0[0], x0[1] + eps])[0] - fwd([x0[0], x0[1] - eps])[0]) /
    (2.0 * eps)
  let j4 = (fwd([x0[0], x0[1] + eps])[1] - fwd([x0[0], x0[1] - eps])[1]) /
    (2.0 * eps)
  let det_abs = (j1 * j4 - j2 * j3).abs()
  // pointwise CoV: q(Rx) = p(x) (since |det| = 1)
  let y = fwd(x0)
  let point_err = (q(y) - log_p(x0)).abs()
  // masses on a shared grid
  let mass_p = mass2(log_p, -8.0, 8.0, 240)
  let mass_q = mass2(q, -8.0, 8.0, 240)
  // composition law: R_a ∘ R_b = R_{a+b}
  let comp = @edsl.Flow::rotation(theta * 0.7) *
    @edsl.Flow::rotation(theta * 0.3)
  let direct = @edsl.Flow::rotation(theta)
  let v = [1.1, -0.4]
  let g = comp.fwd
  let h = direct.fwd
  let compose_err = @core.norm(@core.vsub(g(v), h(v)))
  { det_abs, point_err, mass_p, mass_q, compose_err, }
}

///|
/// 2-D midpoint quadrature of ∫ exp(log_p).
fn mass2(
  log_p : (Array[Double]) -> Double,
  lo : Double,
  hi : Double,
  n : Int32,
) -> Double {
  let h = (hi - lo) / n.to_double()
  let mut s = 0.0
  for i in 0..<n {
    for j in 0..<n {
      let v = [lo + (i.to_double() + 0.5) * h, lo + (j.to_double() + 0.5) * h]
      s = s + @math.exp(log_p(v))
    }
  }
  s * h * h
}

///|
/// ---- D: cov_dual ------------------------------------------------------
pub(all) struct DualPair {
  via_push : Double
  via_base : Double
  err : Double
}

///|
/// Duality of expectations: E_{T_#μ}[f] = E_μ[f∘T]. The left side integrates
/// against the pushed density (the dual object); the right side against the base.
pub fn cov_dual(theta : Double) -> DualPair {
  let fl = @edsl.Flow::rotation(theta)
  let log_p = (v : Array[Double]) => -0.5 * v[0] * v[0] - 0.25 * v[1] * v[1]
  let q = fl.push_density(log_p)
  let f = (v : Array[Double]) => v[0] * v[0] + v[1] * v[1]
  let fwd = fl.fwd
  let left = expect2(f, q, -8.0, 8.0, 240)
  let right = expect2((v : Array[Double]) => f(fwd(v)), log_p, -8.0, 8.0, 240)
  { via_push: left, via_base: right, err: (left - right).abs(), }
}

///|
fn expect2(
  f : (Array[Double]) -> Double,
  log_p : (Array[Double]) -> Double,
  lo : Double,
  hi : Double,
  n : Int32,
) -> Double {
  let h = (hi - lo) / n.to_double()
  let mut sf = 0.0
  let mut sp = 0.0
  for i in 0..<n {
    for j in 0..<n {
      let v = [lo + (i.to_double() + 0.5) * h, lo + (j.to_double() + 0.5) * h]
      let d = @math.exp(log_p(v))
      sf = sf + f(v) * d
      sp = sp + d
    }
  }
  sf / sp
}

///|
/// ---- Q: cov_quotient --------------------------------------------------
pub(all) struct RadialRes {
  mass_err : Double
  tv : Double
  invariance_err : Double
}

///|
/// Quotient of N(0, I₂) by rotations: the orbit rep r = ‖x‖ carries the
/// Rayleigh density p_R(r) = r·e^{−r²/2}. Scaling x → c·x descends to the
/// quotient as the 1-D change of variables p'_R(r) = p_R(r/c)/c.
pub fn cov_quotient_radial(c : Double, n : Int32, seed : Double) -> RadialRes {
  let p_r = (r : Double) => r * @math.exp(-0.5 * r * r)
  let p_r2 = (r : Double) => p_r(r / c) / c
  // mass of the quotient density after the map
  let mass_err = (@core.integrate(p_r2, 0.0, 8.0, 2000) - 1.0).abs()
  // histogram of ||cX|| vs the quotient CoV formula
  let rng = @core.Rng(seed)
  let xs = Array::makei(n, _ => {
    let a = rng.next_gaussian()
    let b = rng.next_gaussian()
    c * (a * a + b * b).sqrt()
  })
  let h = @core.hist_density(xs, 0.0, 8.0, 60)
  let w = 8.0 / 60.0
  let mut tv = 0.0
  for i in 0..<60 {
    tv = tv + (h.density[i] - p_r2(h.centers[i])).abs()
  }
  tv = 0.5 * tv * w
  // well-definedness: ‖x‖ is invariant under rotations (orbit coordinate)
  let x = [0.9, -0.3]
  let rot = @edsl.Flow::rotation(1.1).fwd
  let invariance_err = ((x[0] * x[0] + x[1] * x[1]).sqrt() -
  ({
    let y = rot(x)
    (y[0] * y[0] + y[1] * y[1]).sqrt()
  })).abs()
  { mass_err, tv, invariance_err, }
}

///|
test "T4-O: rotation is volume preserving and exact" {
  let res = cov_orthogonal(0.9)
  @core.expect_near(res.det_abs, 1.0, 1.0e-8, "|det J| = 1")
  assert_true(res.point_err < 1.0e-12)
  @core.expect_near(res.mass_p, res.mass_q, 1.0e-6, "mass preserved")
  assert_true(res.compose_err < 1.0e-12)
}

///|
test "T4-D: pushforward/pullback duality" {
  let res = cov_dual(0.7)
  @core.expect_near(res.via_push, res.via_base, 1.0e-5, "duality pairing")
}

///|
test "T4-Q: radial quotient change of variables" {
  let res = cov_quotient_radial(1.7, 20000, 13.0)
  assert_true(res.mass_err < 1.0e-3)
  assert_true(res.tv < 0.06)
  assert_true(res.invariance_err < 1.0e-12)
}
