///|
/// Model eDSL — Maximum Likelihood Estimation (T1) as composable log-likelihoods.
/// Additive algebra: product of experts (log-likelihoods add).
pub(all) struct Model {
  log_lik : (Array[Double], Array[Double]) -> Double // (theta, data)
  grad : (Array[Double], Array[Double]) -> Array[Double]
  name : String
}

///|
pub fn Model::Model(
  log_lik : (Array[Double], Array[Double]) -> Double,
  grad : (Array[Double], Array[Double]) -> Array[Double],
  name : String,
) -> Model {
  { log_lik, grad, name, }
}

///|
/// Gaussian mean model: theta = [mu], known sigma, data = i.i.d. samples.
pub fn Model::gaussian_mean(sigma : Double) -> Model {
  Model(
    (th : Array[Double], xs : Array[Double]) => {
      let mut s = 0.0
      for i in 0..<xs.length() {
        s = s + @core.normal_logpdf(xs[i], th[0], sigma)
      }
      s
    },
    (th : Array[Double], xs : Array[Double]) => {
      let n = xs.length().to_double()
      let m = @core.mean(xs)
      [n * (m - th[0]) / (sigma * sigma)]
    },
    "gaussian_mean",
  )
}

///|
/// Two-component Gaussian mixture, equal known sigma, weight 1/2.
/// theta = [mu1, mu2] — label-symmetric (S2 gauge, T1-Q).
pub fn Model::mixture2(sigma : Double) -> Model {
  Model(
    (th : Array[Double], xs : Array[Double]) => {
      let mut s = 0.0
      for i in 0..<xs.length() {
        let a = @core.normal_logpdf(xs[i], th[0], sigma)
        let b = @core.normal_logpdf(xs[i], th[1], sigma)
        let m = if a > b { a } else { b }
        s = s + m + @math.ln(0.5 * @math.exp(a - m) + 0.5 * @math.exp(b - m))
      }
      s
    },
    (th : Array[Double], xs : Array[Double]) => {
      // numerical gradient (robust for the mixture likelihood)
      let n = th.length()
      Array::makei(n, j => {
        let e = 1.0e-5
        let tp = Array::makei(n, i => if i == j { th[i] + e } else { th[i] })
        let tm = Array::makei(n, i => if i == j { th[i] - e } else { th[i] })
        let lg = Model::mixture2(sigma).log_lik
        (lg(tp, xs) - lg(tm, xs)) / (2.0 * e)
      })
    },
    "mixture2",
  )
}

///|
/// Product of experts: joint log-likelihood adds (e.g. prior × likelihood).
pub impl Add for Model with fn add(self, other) -> Model {
  Model(
    (th : Array[Double], xs : Array[Double]) => {
      let la = self.log_lik
      let lb = other.log_lik
      la(th, xs) + lb(th, xs)
    },
    (th : Array[Double], xs : Array[Double]) => {
      let ga = self.grad
      let gb = other.grad
      @core.vadd(ga(th, xs), gb(th, xs))
    },
    "\{self.name}*\{other.name}",
  )
}

///|
pub fn Model::value(
  self : Model,
  th : Array[Double],
  xs : Array[Double],
) -> Double {
  let f = self.log_lik
  f(th, xs)
}

///|
pub fn Model::grad_at(
  self : Model,
  th : Array[Double],
  xs : Array[Double],
) -> Array[Double] {
  let g = self.grad
  g(th, xs)
}

///|
test "model: likelihood algebra and mixture symmetry" {
  let m = Model::gaussian_mean(1.0)
  let xs = [1.0, 2.0, 3.0]
  let ll = m.value([2.0], xs)
  let d = m.grad_at([2.0], xs)
  assert_true(@core.close(d[0], 0.0, 1.0e-9)) // mu_hat = mean = 2
  let prod = m + m
  assert_true(@core.close(prod.value([2.0], xs), 2.0 * ll, 1.0e-12))
  // mixture2 loglik is label-symmetric
  let mm = Model::mixture2(1.0)
  let a = mm.value([0.0, 3.0], [0.2, 2.8])
  let b = mm.value([3.0, 0.0], [0.2, 2.8])
  assert_true(@core.close(a, b, 1.0e-12))
}
