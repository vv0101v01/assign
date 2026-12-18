///|
/// Flow eDSL — Change of Variables (T4, G5) as first-class objects.
/// Composition via `*`: log|det J| adds (chain rule) — axiom L7.
pub(all) struct Flow {
  fwd : (Array[Double]) -> Array[Double]
  inv : (Array[Double]) -> Array[Double]
  log_det : (Array[Double]) -> Double // log|det J_fwd| evaluated at the pre-image point
}

///|
pub fn Flow::Flow(
  fwd : (Array[Double]) -> Array[Double],
  inv : (Array[Double]) -> Array[Double],
  log_det : (Array[Double]) -> Double,
) -> Flow {
  { fwd, inv, log_det, }
}

///|
/// Affine 1-D flow embedded in R^n state: x -> a·x + b (a ≠ 0).
pub fn Flow::affine1(a : Double, b : Double) -> Flow {
  guard a.abs() > 0.0 else { abort("Flow::affine1: singular scale") }
  Flow(
    (x : Array[Double]) => Array::makei(x.length(), i => a * x[i] + b),
    (y : Array[Double]) => Array::makei(y.length(), i => (y[i] - b) / a),
    (_ : Array[Double]) => @math.ln(a.abs()),
  )
}

///|
/// 2-D rotation (volume preserving: |det J| = 1, the orthogonal case).
pub fn Flow::rotation(theta : Double) -> Flow {
  let c = @math.cos(theta)
  let s = @math.sin(theta)
  Flow(
    (x : Array[Double]) => [c * x[0] - s * x[1], s * x[0] + c * x[1]],
    (y : Array[Double]) => [c * y[0] + s * y[1], -s * y[0] + c * y[1]],
    (_ : Array[Double]) => 0.0,
  )
}

///|
/// Identity flow.
pub fn Flow::identity() -> Flow {
  Flow((x : Array[Double]) => x, (y : Array[Double]) => y, (_ : Array[Double]) => {
    0.0
  })
}

///|
/// Composition a ∘ b (b first), written `a * b`.
pub impl Mul for Flow with fn mul(self, other) -> Flow {
  Flow(
    (x : Array[Double]) => {
      let fb = other.fwd
      let fa = self.fwd
      fa(fb(x))
    },
    (y : Array[Double]) => {
      let ia = self.inv
      let ib = other.inv
      ib(ia(y))
    },
    (x : Array[Double]) => {
      let lb = other.log_det
      let fb = other.fwd
      let la = self.log_det
      lb(x) + la(fb(x))
    },
  )
}

///|
/// Pushforward of a density through the flow: T_# p (G5).
pub fn Flow::push_density(
  self : Flow,
  log_p : (Array[Double]) -> Double,
) -> (Array[Double]) -> Double {
  (y : Array[Double]) => {
    let inv = self.inv
    let x = inv(y)
    let lp = log_p
    let ld = self.log_det
    lp(x) - ld(x)
  }
}

///|
test "flow: L7 chain rule and rotation invariance" {
  let f = Flow::affine1(2.0, 1.0) * Flow::affine1(3.0, 0.0)
  // x -> 6x + 1: log|det| = ln 6
  assert_true(@core.close((f.log_det)([0.5]), @math.ln(6.0), 1.0e-12))
  assert_true(@core.close((f.fwd)([1.0])[0], 7.0, 1.0e-12))
  assert_true(@core.close((f.inv)((f.fwd)([1.0]))[0], 1.0, 1.0e-12))
  // rotation preserves volume and the standard Gaussian density
  let r = Flow::rotation(0.7)
  assert_true(@core.close((r.log_det)([0.0, 0.0]), 0.0, 1.0e-12))
  let log_std = (x : Array[Double]) => -0.5 * (x[0] * x[0] + x[1] * x[1])
  let q = r.push_density(log_std)
  assert_true(@core.close(q([0.3, -0.2]), log_std([0.3, -0.2]), 1.0e-12))
}
