/// T7 Fokker–Planck Equation — three specialisations (G6, G7).
/// O: spectral solution in the Hermite eigenbasis (orthogonal expansion).
/// D: weak form / backward duality — observable ODEs match the PDE.
/// Q: FP is linear: dynamics descend to densities modulo scaling.

///|
/// Probabilists' Hermite polynomial He_n.
fn he(n : Int32, x : Double) -> Double {
  let mut a = 1.0
  if n == 0 {
    return a
  }
  let mut b = x
  for k in 1..<n {
    let c = x * b - k.to_double() * a
    a = b
    b = c
  }
  b
}

///|
/// Eigenfunction φ_n = He_n(x)·γ(x)/√(n!) of the OU FP operator (eigenvalue −n).
fn phi(n : Int32, x : Double) -> Double {
  let mut fact = 1.0
  for k in 2..<(n + 1) {
    fact = fact * k.to_double()
  }
  he(n, x) * @core.normal_pdf(x, 0.0, 1.0) / fact.sqrt()
}

///|
/// ---- O: fp_orthogonal -------------------------------------------------
pub(all) struct SpecRes {
  m_err : Double
  v_err : Double
}

///|
/// Solve ∂_tρ = ∂_x(xρ) + ∂_xxρ by ρ(t) = Σ a_n(0)e^{−nt}φ_n (Hermite
/// spectral method); compare moments with the exact OU marginals.
pub fn fp_orthogonal(m0 : Double, v0 : Double, t : Double) -> SpecRes {
  guard t >= 0.0 else { abort("fp_orthogonal: t must be non-negative") }
  let lo = -8.0
  let hi = 8.0
  let n = 1600
  let h = (hi - lo) / n.to_double()
  let modes = 13
  let rho0 = (x : Double) => @core.normal_pdf(x, m0, v0.sqrt())
  // project onto the eigenbasis: a_n = ∫ρ·He_n/√(n!) dx (dual pairing, G3)
  let a = Array::make(modes, 0.0)
  for k in 0..<modes {
    let mut s = 0.0
    let mut fact = 1.0
    for j in 2..<(k + 1) {
      fact = fact * j.to_double()
    }
    for i in 0..<n {
      let x = lo + (i.to_double() + 0.5) * h
      s = s + rho0(x) * he(k, x) / fact.sqrt()
    }
    a[k] = s * h
  }
  // evolve and reconstruct
  let mut m = 0.0
  let mut m2 = 0.0
  let mut mass = 0.0
  for i in 0..<n {
    let x = lo + (i.to_double() + 0.5) * h
    let mut r = 0.0
    for k in 0..<modes {
      r = r + a[k] * @math.exp(-k.to_double() * t) * phi(k, x)
    }
    mass = mass + r
    m = m + x * r
    m2 = m2 + x * x * r
  }
  m = m * h
  m2 = m2 * h
  mass = mass * h
  let mm = m / mass
  let vv = m2 / mass - mm * mm
  let exact_m = m0 * @math.exp(-t)
  let exact_v = 1.0 + (v0 - 1.0) * @math.exp(-2.0 * t)
  { m_err: (mm - exact_m).abs(), v_err: (vv - exact_v).abs(), }
}

///|
/// ---- D: fp_dual -------------------------------------------------------
pub(all) struct DualFP {
  m : Double
  u : Double
  g : Double
  rate_err : Double
}

///|
/// Weak form: d/dt E[f] = E[L f], L = −x∂_x + ∂_xx (OU). Evolving the
/// observables {x, x², e^{−x}} reproduces the PDE moments exactly.
pub fn fp_dual(m0 : Double, v0 : Double, t : Double, dt : Double) -> DualFP {
  let steps = (t / dt).to_int()
  let mut m = m0
  let mut u = v0 + m0 * m0 // E[x²]
  let mut g = @math.exp(-m0 + v0 / 2.0) // E[e^{−x}]
  for _ in 0..<steps {
    let v = u - m * m
    m = m + dt * -m
    u = u + dt * (-2.0 * u + 2.0)
    g = g + dt * ((m - v + 1.0) * g)
  }
  // duality check at t = 0: ġ = E[(x+1)e^{−x}] = (m0 − v0 + 1)·g0
  let log_p = (x : Double) => @core.normal_logpdf(x, m0, v0.sqrt())
  let lhs = @core.expect_grid(
    (x : Double) => (x + 1.0) * @math.exp(-x),
    log_p,
    m0 - 9.0 * v0.sqrt(),
    m0 + 9.0 * v0.sqrt(),
    3000,
  )
  let rhs = (m0 - v0 + 1.0) * @math.exp(-m0 + v0 / 2.0)
  { m, u, g, rate_err: (lhs - rhs).abs(), }
}

///|
/// ---- Q: fp_quotient ---------------------------------------------------
pub(all) struct QuotFP {
  diff : Double
  mass_err : Double
}

///|
/// FP is linear: c·ρ₀ and ρ₀ generate the same class trajectory after
/// canonicalisation to the mass-1 representative (conserved mass, G4+G6).
pub fn fp_quotient(c : Double) -> QuotFP {
  let fp = @edsl.Fp::ou()
  let lo = -8.0
  let hi = 8.0
  let n = 100
  let h = (hi - lo) / n.to_double()
  let rho0 = Array::makei(n, i => {
    @core.normal_pdf(lo + (i.to_double() + 0.5) * h, 0.0, 1.0)
  })
  let mut a = rho0
  let mut b = Array::makei(n, i => c * rho0[i])
  for _ in 0..<200 {
    a = fp.step_grid(a, lo, hi, 0.002)
    b = fp.step_grid(b, lo, hi, 0.002)
  }
  let ca = @edsl.Fp::canon_mass1(a, lo, hi)
  let cb = @edsl.Fp::canon_mass1(b, lo, hi)
  let mut diff = 0.0
  for i in 0..<n {
    diff = diff.max((ca[i] - cb[i]).abs())
  }
  {
    diff,
    mass_err: (@edsl.Fp::mass(a, lo, hi) - @edsl.Fp::mass(rho0, lo, hi)).abs(),
  }
}

///|
test "T7-O: Hermite spectral solution matches OU marginals" {
  let res = fp_orthogonal(1.0, 2.0, 1.0)
  assert_true(res.m_err < 2.0e-3)
  assert_true(res.v_err < 2.0e-3)
  let res2 = fp_orthogonal(-0.5, 0.6, 0.5)
  assert_true(res2.m_err < 2.0e-3)
  assert_true(res2.v_err < 2.0e-3)
}

///|
test "T7-D: observable duality reproduces the PDE" {
  let res = fp_dual(1.0, 2.0, 1.0, 0.0002)
  @core.expect_near(res.m, @math.exp(-1.0), 1.0e-3, "m(t)")
  let v_exact = 1.0 + 1.0 * @math.exp(-2.0)
  @core.expect_near(res.u - res.m * res.m, v_exact, 1.0e-3, "v(t)")
  @core.expect_near(
    res.g,
    @math.exp(-@math.exp(-1.0) + v_exact / 2.0),
    1.0e-3,
    "g(t)",
  )
  assert_true(res.rate_err < 1.0e-8)
}

///|
test "T7-Q: linearity descends to the scaling quotient" {
  let res = fp_quotient(3.7)
  assert_true(res.diff < 1.0e-12)
  assert_true(res.mass_err < 1.0e-12)
}

///|
test "P: spectral moments match OU exactly over a (m0, v0, t) grid" {
  for mi in 0..<3 {
    for vi in 0..<3 {
      for ti in 0..<3 {
        let m0 = -1.0 + mi.to_double()
        let v0 = 0.5 + vi.to_double() * 1.5
        let t = 0.25 + ti.to_double() * 0.75
        let res = fp_orthogonal(m0, v0, t)
        // truncation level of the 12-mode Hermite expansion grows with the
        // spread (worst grid point: v0 = 3.5 gives ~5e-4 / ~3e-3)
        assert_true(res.m_err < 2.0e-3)
        assert_true(res.v_err < 8.0e-3)
      }
    }
  }
}
