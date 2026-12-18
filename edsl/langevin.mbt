///|
/// Langevin eDSL — overdamped Langevin dynamics (T6, G6): n-D ULA sampler
/// with natural-gradient preconditioning P (drift P·s(x), noise cov 2·D·dt·P).
/// P = I: plain ULA; P = Σ: preconditioned/whitened ULA (stability window
/// grows to dt < 2/D independent of the target conditioning).
pub(all) struct Langevin {
  score : (Array[Double]) -> Array[Double]
  diff : Double // D in dX = P·s(X) dt + sqrt(2 D P) dW
  dt : Double
  precond : Array[Array[Double]] // P (SPD)
}

///|
pub fn Langevin::Langevin(
  score : (Array[Double]) -> Array[Double],
  diff : Double,
  dt : Double,
) -> Langevin {
  { score, diff, dt, precond: [[1.0]], }
}

///|
/// 1-D Langevin from a Score field (embedded in 2-D state space).
pub fn Langevin::of_score1(s : Score, diff : Double, dt : Double) -> Langevin {
  Langevin((x : Array[Double]) => [s.at(x[0])], diff, dt)
}

///|
/// Plain ULA targeting N(0, Sigma) (2x2): score(x) = -Sigma^{-1} x.
pub fn Langevin::gaussian_target(
  sigma : Array[Array[Double]],
  dt : Double,
) -> Langevin {
  Langevin(
    (x : Array[Double]) => {
      let sol = @core.solve2x2(
        sigma[0][0],
        sigma[0][1],
        sigma[1][0],
        sigma[1][1],
        x[0],
        x[1],
      )
      [-sol[0], -sol[1]]
    },
    1.0,
    dt,
  ).with_precond([[1.0, 0.0], [0.0, 1.0]])
}

///|
/// Natural-gradient Langevin for N(0, Sigma): drift P·score = -x with
/// P = Sigma, noise cov 2 dt Sigma — same invariant measure, much larger
/// stable step window (T6-O acceleration).
pub fn Langevin::precond_gaussian(
  sigma : Array[Array[Double]],
  dt : Double,
) -> Langevin {
  Langevin::gaussian_target(sigma, dt).with_precond(sigma)
}

///|
/// Attach a preconditioner P.
pub fn Langevin::with_precond(
  self : Langevin,
  p : Array[Array[Double]],
) -> Langevin {
  { score: self.score, diff: self.diff, dt: self.dt, precond: p, }
}

///|
/// One Euler–Maruyama step: x + dt·P·s(x) + sqrt(2 D dt)·L_P ξ.
pub fn Langevin::step(
  self : Langevin,
  x : Array[Double],
  rng : @core.Rng,
) -> Array[Double] {
  guard self.precond.length() == x.length() else {
    abort("Langevin::step: preconditioner dimension must match state")
  }
  let s = self.score
  let b = @core.mat_vec(self.precond, s(x))
  let sd = (2.0 * self.diff * self.dt).sqrt()
  let d = x.length()
  let noise = if d == 1 {
    [self.precond[0][0].max(0.0).sqrt() * rng.next_gaussian()]
  } else {
    let lmat = @core.sqrt_spd2(self.precond)
    @core.mat_vec(lmat, [rng.next_gaussian(), rng.next_gaussian()])
  }
  Array::makei(d, i => x[i] + self.dt * b[i] + sd * noise[i])
}

///|
test "langevin: stationary N(0,1) moments under ULA" {
  let l = Langevin::of_score1(Score::of_normal(0.0, 1.0), 1.0, 0.05)
  let r = @core.Rng(11.0)
  let mut x = [0.0]
  for _ in 0..<400 {
    x = l.step(x, r)
  }
  let acc = Array::make(4000, 0.0)
  for i in 0..<4000 {
    x = l.step(x, r)
    acc[i] = x[0]
  }
  assert_true(@core.close(@core.mean(acc), 0.0, 0.12))
  assert_true(@core.close(@core.variance(acc), 1.0, 0.2))
}

///|
test "langevin: preconditioned target keeps the same invariant measure" {
  let sigma = [[2.0, 0.8], [0.8, 1.0]]
  let l = Langevin::precond_gaussian(sigma, 0.02)
  let r = @core.Rng(19.0)
  let mut x = [0.0, 0.0]
  let acc = Array::make(2000, [0.0, 0.0])
  for i in 0..<3200 {
    x = l.step(x, r)
    if i >= 1200 {
      acc[i - 1200] = x
    }
  }
  let c00 = @core.mean(Array::makei(2000, i => acc[i][0] * acc[i][0]))
  let c11 = @core.mean(Array::makei(2000, i => acc[i][1] * acc[i][1]))
  let c01 = @core.mean(Array::makei(2000, i => acc[i][0] * acc[i][1]))
  let emp = [[c00, c01], [c01, c11]]
  assert_true(@core.mat_frob_diff(emp, sigma) < 0.8)
}
