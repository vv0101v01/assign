///|
/// Deterministic PRNG: Park–Miller minstd in exact Double arithmetic
/// (16807 * s < 2^46, exact below the 2^53 mantissa — no rounding drift).
/// Axiom L2: same seed ⇒ identical stream.
pub(all) struct Rng {
  mut state : Double
}

///|
pub fn Rng::Rng(seed : Double) -> Rng {
  let s = seed.abs().mod(2147483646.0)
  let s2 = if s < 1.0 { 1.0 } else { s }
  { state: s2, }
}

///|
pub fn Rng::next_double(self : Rng) -> Double {
  let s2 = (16807.0 * self.state).mod(2147483647.0)
  self.state = s2
  s2 / 2147483647.0
}

///|
/// Box–Muller standard normal.
pub fn Rng::next_gaussian(self : Rng) -> Double {
  let u1 = self.next_double()
  let u2 = self.next_double()
  (-2.0 * @math.ln(u1)).sqrt() * @math.cos(2.0 * PI * u2)
}

///|
pub fn Rng::next_n(self : Rng, n : Int32) -> Array[Double] {
  Array::makei(n, _ => self.next_gaussian())
}

///|
test "rng: L2 reproducibility and moments" {
  let a = Rng(12345.0)
  let b = Rng(12345.0)
  let mut same = true
  for _ in 0..<100 {
    if a.next_double() != b.next_double() {
      same = false
    }
  }
  assert_true(same)
  let r = Rng(7.0)
  let xs = r.next_n(20000)
  assert_true(close(mean(xs), 0.0, 0.03))
  assert_true(close(variance(xs), 1.0, 0.05))
}
