///|
/// Score eDSL — score fields s = ∇log p̃ with divergence (T5).
/// Additive algebra: score(p·q) = score(p) + score(q) — axiom L10.
pub(all) struct Score {
  field : (Double) -> Double
  div : (Double) -> Double // d field / dx (1-D divergence)
  name : String
}

///|
pub fn Score::Score(
  field : (Double) -> Double,
  div : (Double) -> Double,
  name : String,
) -> Score {
  { field, div, name, }
}

///|
/// Score of an unnormalised log-density given its derivative (no normaliser
/// needed — T5-Q): dlog = d/dx log p̃.
pub fn Score::of_log_density(dlog : (Double) -> Double) -> Score {
  Score(dlog, (_ : Double) => 0.0, "score")
}

///|
/// Score of N(mu, sigma^2): the second argument is the standard deviation.
pub fn Score::of_normal(mu : Double, sigma : Double) -> Score {
  guard sigma > 0.0 else { abort("Score::of_normal: sigma must be positive") }
  Score(
    (x : Double) => -(x - mu) / (sigma * sigma),
    (_ : Double) => -1.0 / (sigma * sigma),
    "score_normal",
  )
}

///|
/// Polynomial score field s(x) = sum_i theta_i x^i (series score matching basis).
pub fn Score::poly(theta : Array[Double]) -> Score {
  let field = (x : Double) => {
    let mut s = 0.0
    for i in 0..<theta.length() {
      s = s + theta[i] * @math.pow(x, i.to_double())
    }
    s
  }
  let div = (x : Double) => {
    let mut s = 0.0
    for i in 1..<theta.length() {
      s = s + theta[i] * i.to_double() * @math.pow(x, (i - 1).to_double())
    }
    s
  }
  Score(field, div, "poly")
}

///|
pub impl Add for Score with fn add(self, other) -> Score {
  Score(
    (x : Double) => {
      let fa = self.field
      let fb = other.field
      fa(x) + fb(x)
    },
    (x : Double) => {
      let da = self.div
      let db = other.div
      da(x) + db(x)
    },
    "\{self.name}+\{other.name}",
  )
}

///|
pub impl Sub for Score with fn sub(self, other) -> Score {
  Score(
    (x : Double) => {
      let fa = self.field
      let fb = other.field
      fa(x) - fb(x)
    },
    (x : Double) => {
      let da = self.div
      let db = other.div
      da(x) - db(x)
    },
    "\{self.name}-\{other.name}",
  )
}

///|
pub fn Score::at(self : Score, x : Double) -> Double {
  let f = self.field
  f(x)
}

///|
pub fn Score::div_at(self : Score, x : Double) -> Double {
  let f = self.div
  f(x)
}

///|
test "score: L10 additivity and true score of N(0,1)" {
  let s = Score::of_normal(0.0, 1.0)
  assert_true(@core.close(s.at(2.0), -2.0, 1.0e-12))
  let prod = s + s
  assert_true(@core.close(prod.at(2.0), -4.0, 1.0e-12))
  // ratio law: score(p/q) = score(p) − score(q)
  let ratio = s - Score::of_normal(1.0, 1.0)
  assert_true(@core.close(ratio.at(2.0), -2.0 - -1.0, 1.0e-12))
  let poly = Score::poly([0.0, -1.0, 0.0])
  assert_true(@core.close(poly.at(1.5), -1.5, 1.0e-12))
  assert_true(@core.close(poly.div_at(1.5), -1.0, 1.0e-12))
}
