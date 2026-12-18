///|
/// Fp eDSL — Fokker–Planck equation (T7, G6) on grids and in weak (dual) form.
pub(all) struct Fp {
  drift : (Double) -> Double
  diff : Double
}

///|
pub fn Fp::Fp(drift : (Double) -> Double, diff : Double) -> Fp {
  { drift, diff, }
}

///|
/// Kolmogorov duality as a constructor: the FP equation of a 1-D Score.
pub fn Fp::of_score1(s : Score, diff : Double) -> Fp {
  Fp((x : Double) => s.at(x), diff)
}

///|
pub fn Fp::ou() -> Fp {
  Fp((x : Double) => -x, 1.0)
}

///|
/// Conservative flux-form step on cell centres (zero-flux boundaries):
/// exactly mass preserving (the conservation law behind T7-Q).
pub fn Fp::step_grid(
  self : Fp,
  rho : Array[Double],
  lo : Double,
  hi : Double,
  dt : Double,
) -> Array[Double] {
  let n = rho.length()
  let h = (hi - lo) / n.to_double()
  let b = self.drift
  let d = self.diff
  // flux at interfaces 0..n (interface j at lo + j*h); reflecting: F_0 = F_n = 0
  let flux = Array::make(n + 1, 0.0)
  for i in 0..<(n - 1) {
    let xr = lo + (i.to_double() + 1.0) * h
    let r_r = rho[i + 1]
    let bl = b(lo + (i.to_double() + 0.5) * h)
    let br = b(xr)
    let b_int = (bl + br) * 0.5
    // central drift flux (2nd order, no numerical diffusion) + central diffusion
    flux[i + 1] = b_int * (rho[i] + r_r) * 0.5 - d * (r_r - rho[i]) / h
  }
  let out = Array::make(n, 0.0)
  for i in 0..<n {
    out[i] = rho[i] - dt * (flux[i + 1] - flux[i]) / h
  }
  out
}

///|
/// Grid mass ∫ρ dx (trapezoid-free midpoint: h·Σρ).
pub fn Fp::mass(rho : Array[Double], lo : Double, hi : Double) -> Double {
  let n = rho.length()
  let h = (hi - lo) / n.to_double()
  let mut s = 0.0
  for i in 0..<n {
    s = s + rho[i]
  }
  s * h
}

///|
/// Canonical representative on the mass-1 class (quotient gauge, T7-Q).
pub fn Fp::canon_mass1(
  rho : Array[Double],
  lo : Double,
  hi : Double,
) -> Array[Double] {
  let m = Fp::mass(rho, lo, hi)
  Array::makei(rho.length(), i => rho[i] / m)
}

///|
test "fp: heat step conserves mass and matches diffusion" {
  let fp = Fp::ou()
  let lo = -8.0
  let hi = 8.0
  let n = 100
  let h = (hi - lo) / n.to_double()
  let rho0 = Array::makei(n, i => {
    @core.normal_pdf(lo + (i.to_double() + 0.5) * h, 0.0, 1.0)
  })
  let m0 = Fp::mass(rho0, lo, hi)
  let mut rho = rho0
  for _ in 0..<500 {
    rho = fp.step_grid(rho, lo, hi, 0.002)
  }
  @core.expect_near(Fp::mass(rho, lo, hi), m0, 1.0e-12, "fp mass conservation")
  // OU started at stationarity keeps variance ~ 1
  let mut m2 = 0.0
  for i in 0..<n {
    let x = lo + (i.to_double() + 0.5) * h
    m2 = m2 + x * x * rho[i]
  }
  @core.expect_near(m2 * h / m0, 1.0, 0.03, "fp stationary variance")
}
