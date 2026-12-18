///|
/// Empirical statistics and histogram density estimates (G1).
pub fn mean(xs : Array[Double]) -> Double {
  let mut s = 0.0
  for i in 0..<xs.length() {
    s = s + xs[i]
  }
  s / xs.length().to_double()
}

///|
/// Biased (MLE) variance.
pub fn variance(xs : Array[Double]) -> Double {
  let m = mean(xs)
  let mut s = 0.0
  for i in 0..<xs.length() {
    s = s + sq(xs[i] - m)
  }
  s / xs.length().to_double()
}

///|
pub fn covariance(xs : Array[Double], ys : Array[Double]) -> Double {
  let mx = mean(xs)
  let my = mean(ys)
  let mut s = 0.0
  for i in 0..<xs.length() {
    s = s + (xs[i] - mx) * (ys[i] - my)
  }
  s / xs.length().to_double()
}

///|
pub(all) struct Hist {
  centers : Array[Double]
  density : Array[Double]
}

///|
/// Normalised histogram density at bin centres on [lo,hi].
pub fn hist_density(
  xs : Array[Double],
  lo : Double,
  hi : Double,
  bins : Int32,
) -> Hist {
  guard bins > 0 && hi > lo && xs.length() > 0 else {
    abort("hist_density: require bins > 0, hi > lo, non-empty xs")
  }
  let counts = Array::make(bins, 0)
  let w = (hi - lo) / bins.to_double()
  for i in 0..<xs.length() {
    let k = ((xs[i] - lo) / w).to_int()
    if k >= 0 && k < bins {
      counts[k] = counts[k] + 1
    }
  }
  let scale = 1.0 / (xs.length().to_double() * w)
  {
    centers: grid_nodes(lo, hi, bins),
    density: Array::makei(bins, i => counts[i].to_double() * scale),
  }
}

///|
/// Total variation distance between two histograms on a common grid.
pub fn hist_tv(a : Array[Double], b : Array[Double], w : Double) -> Double {
  let mut s = 0.0
  for i in 0..<a.length() {
    s = s + (a[i] - b[i]).abs()
  }
  0.5 * s * w
}

///|
test "stats: moments and histogram mass" {
  let xs = [1.0, 2.0, 3.0, 4.0]
  assert_true(close(mean(xs), 2.5, 1.0e-12))
  assert_true(close(variance(xs), 1.25, 1.0e-12))
  let r = Rng(1.0)
  let gs = r.next_n(8000)
  let h = hist_density(gs, -5.0, 5.0, 50)
  let mut mass = 0.0
  for i in 0..<50 {
    mass = mass + h.density[i]
  }
  assert_true(close(mass * 0.2, 1.0, 1.0e-3))
}
