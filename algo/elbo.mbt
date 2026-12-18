/// T2 ELBO — three specialisations (G1, G3, G4).
/// O: variational optimum = orthogonal projection condition on the score residual.
/// D: ELBO dual gap = KL(q ‖ posterior); ascent closes the gap.
/// Q: reparameterisation gauge s ~ −s; the objective descends to the quotient.

///|
/// ---- O: elbo_orthogonal ----------------------------------------------
pub(all) struct ProjCert {
  elbo : Double
  r_const : Double
  r_linear : Double
}

///|
/// For q = N(m, s²) the variational score residual
/// r(z) = ∂z log p(x,z) − ∂z log q(z) must be orthogonal to the tangent
/// span{1, z} of the family at the optimum (M-projection condition).
pub fn elbo_orthogonal(phi : Array[Double], x_obs : Double) -> ProjCert {
  let m = phi[0]
  let s = phi[1].abs() + 1.0e-9
  let log_q = (z : Double) => @core.normal_logpdf(z, m, s)
  let res = (
    z : Double,
    // ∂z log p(x,z) = -z + (x - z);  ∂z log q = -(z - m)/s^2
  ) => x_obs - 2.0 * z + (z - m) / (s * s)
  let r1 = @core.expect_grid(res, log_q, m - 9.0 * s, m + 9.0 * s, 3000)
  let r2 = @core.expect_grid(
    (z : Double) => z * res(z),
    log_q,
    m - 9.0 * s,
    m + 9.0 * s,
    3000,
  )
  let elbo = @core.expect_grid(
    (z : Double) => {
      @core.normal_logpdf(z, 0.0, 1.0) +
      @core.normal_logpdf(x_obs, z, 1.0) -
      log_q(z)
    },
    log_q,
    m - 9.0 * s,
    m + 9.0 * s,
    3000,
  )
  { elbo, r_const: r1, r_linear: r2, }
}

///|
/// Exact (grid) ELBO for the conjugate Gaussian model — used for honest
/// gap/bound certificates without MC noise.
fn elbo_exact(phi : Array[Double], x_obs : Double) -> Double {
  let m = phi[0]
  let s = phi[1].abs() + 1.0e-9
  let log_q = (z : Double) => @core.normal_logpdf(z, m, s)
  @core.expect_grid(
    (z : Double) => {
      @core.normal_logpdf(z, 0.0, 1.0) +
      @core.normal_logpdf(x_obs, z, 1.0) -
      log_q(z)
    },
    log_q,
    m - 10.0 * s,
    m + 10.0 * s,
    4000,
  )
}

///|
/// Deterministic exact-ELBO objective (grid quadrature): finite-difference
/// gradients of this objective are exact — the analytic acceleration that
/// removes CRN argmax bias.
fn elbo_obj(x_obs : Double) -> @edsl.Elbo {
  let f = (phi : Array[Double]) => elbo_exact(phi, x_obs)
  @edsl.Elbo(@edsl.Obj(f, "elbo_exact"), "elbo_exact")
}

///|
/// ---- D: elbo_dual -----------------------------------------------------
pub(all) struct DualTrack {
  phi : Array[Double]
  gap : Double
  bound_ok : Bool
}

///|
/// CRN-ELBO ascent (edsl); the dual gap log Z − ELBO equals KL(q‖posterior)
/// and vanishes exactly when the posterior lies in the family.
pub fn elbo_dual(
  phi0 : Array[Double],
  x_obs : Double,
  lr : Double,
  steps : Int32,
) -> DualTrack {
  let e = elbo_obj(x_obs)
  let phi = e.argmax(phi0, lr, steps)
  let log_z = @core.normal_logpdf(x_obs, 0.0, 1.4142135623730951)
  let v = elbo_exact(phi, x_obs)
  let chk = e.argmax(phi0, lr, steps / 2)
  let bound_ok = v <= log_z + 1.0e-9 && elbo_exact(chk, x_obs) <= log_z + 1.0e-9
  { phi, gap: log_z - v, bound_ok, }
}

///|
/// ---- Q: elbo_quotient -------------------------------------------------
pub(all) struct GaugeFit {
  phi : Array[Double]
  inv_plus : Double
  inv_minus : Double
}

///|
/// q = N(m, s²) with z = m + sε has the gauge s ~ −s: ELBO is invariant,
/// hence well-defined on the quotient; canonical representative s ≥ 0.
pub fn elbo_quotient(
  phi0 : Array[Double],
  x_obs : Double,
  lr : Double,
  steps : Int32,
) -> GaugeFit {
  let e = elbo_obj(x_obs)
  let inv_plus = e.eval(phi0)
  let inv_minus = e.eval([phi0[0], -phi0[1]])
  let canon = (p : Array[Double]) => [p[0], @core.canon_pos(p[1])]
  let phi = e.argmax_canon(phi0, lr, steps, canon)
  { phi, inv_plus, inv_minus, }
}

///|
test "T2-O: residual orthogonality holds only at the posterior" {
  // posterior of z given x = 1.5 is N(0.75, 0.5)
  let good = elbo_orthogonal([0.75, 0.7071067811865476], 1.5)
  @core.expect_near(good.r_const, 0.0, 1.0e-6, "r ⊥ 1")
  @core.expect_near(good.r_linear, 0.0, 1.0e-6, "r ⊥ z")
  let bad = elbo_orthogonal([0.0, 1.0], 1.5)
  assert_true(bad.r_const.abs() > 0.1)
  // ELBO equals log evidence at the exact posterior
  @core.expect_near(
    good.elbo,
    @core.normal_logpdf(1.5, 0.0, 1.4142135623730951),
    1.0e-6,
    "ELBO = log Z",
  )
}

///|
test "T2-D: dual gap closes at the variational optimum" {
  let track = elbo_dual([0.0, 1.0], 1.5, 0.05, 400)
  assert_true(track.bound_ok)
  @core.expect_near(track.phi[0], 0.75, 0.03, "m*")
  @core.expect_near(track.phi[1].abs(), 0.7071067811865476, 0.03, "s*")
  assert_true(track.gap < 2.0e-3)
}

///|
test "T2-Q: gauge invariance and canonical convergence" {
  let fit = elbo_quotient([0.2, -1.2], 1.5, 0.05, 400)
  // ELBO(m, s) = ELBO(m, −s): well-defined on the quotient
  @core.expect_near(fit.inv_plus, fit.inv_minus, 1.0e-12, "gauge invariance")
  // canonical representative has s ≥ 0 and matches the posterior
  assert_true(fit.phi[1] >= 0.0)
  @core.expect_near(fit.phi[0], 0.75, 0.03, "m*")
  @core.expect_near(fit.phi[1], 0.7071067811865476, 0.03, "s*")
}
