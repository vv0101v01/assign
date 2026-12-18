///|
/// Obj eDSL: parametric objectives with operator algebra (+, −, −).
/// Axiom L8: (a+b).eval = a.eval + b.eval (algebra homomorphism).
/// Generic optimisers: momentum-accelerated ascent, quotient-aware ascent.
pub(all) struct Obj {
  f : (Array[Double]) -> Double
  name : String
}

///|
pub fn Obj::Obj(f : (Array[Double]) -> Double, name : String) -> Obj {
  { f, name, }
}

///|
pub impl Add for Obj with fn add(self, other) -> Obj {
  Obj(
    (x : Array[Double]) => {
      let fa = self.f
      let fb = other.f
      fa(x) + fb(x)
    },
    "\{self.name}+\{other.name}",
  )
}

///|
pub impl Sub for Obj with fn sub(self, other) -> Obj {
  Obj(
    (x : Array[Double]) => {
      let fa = self.f
      let fb = other.f
      fa(x) - fb(x)
    },
    "\{self.name}-\{other.name}",
  )
}

///|
pub impl Neg for Obj with fn neg(self) -> Obj {
  Obj(
    (x : Array[Double]) => {
      let f = self.f
      -f(x)
    },
    "-\{self.name}",
  )
}

///|
pub fn Obj::eval(self : Obj, x : Array[Double]) -> Double {
  let f = self.f
  f(x)
}

///|
/// Central-difference gradient.
pub fn Obj::grad(self : Obj, x : Array[Double], eps : Double) -> Array[Double] {
  let f = self.f
  Array::makei(x.length(), i => {
    let n = x.length()
    let xp = Array::makei(n, j => if j == i { x[j] + eps } else { x[j] })
    let xm = Array::makei(n, j => if j == i { x[j] - eps } else { x[j] })
    (f(xp) - f(xm)) / (2.0 * eps)
  })
}

///|
/// Momentum-ascent (β = 0.9): the acceleration primitive used across theorems.
pub fn Obj::ascent(
  self : Obj,
  x0 : Array[Double],
  lr : Double,
  steps : Int32,
) -> Array[Double] {
  self.ascent_canon(x0, lr, steps, (x : Array[Double]) => x)
}

///|
/// Quotient-aware ascent: `canon` maps each step onto the chosen representatives.
pub fn Obj::ascent_canon(
  self : Obj,
  x0 : Array[Double],
  lr : Double,
  steps : Int32,
  canon : (Array[Double]) -> Array[Double],
) -> Array[Double] {
  let mut x = canon(x0)
  let mut vel = Array::make(x0.length(), 0.0)
  for _ in 0..<steps {
    let g = self.grad(x, 1.0e-5)
    vel = @core.vadd(@core.vscale(0.9, vel), g)
    x = canon(@core.vadd(x, @core.vscale(lr, vel)))
  }
  x
}

///|
test "obj: L8 algebra homomorphism and gradient" {
  let a = Obj((x : Array[Double]) => x[0] * x[0], "sq")
  let b = Obj((x : Array[Double]) => 3.0 * x[0], "lin")
  let x = [2.0]
  assert_true(@core.close((a + b).eval(x), a.eval(x) + b.eval(x), 1.0e-12))
  assert_true(@core.close((a - b).eval(x), a.eval(x) - b.eval(x), 1.0e-12))
  assert_true(@core.close((-a).eval(x), -a.eval(x), 1.0e-12))
  // grad of x^2 at 2 = 4
  assert_true(@core.close(a.grad(x, 1.0e-6)[0], 4.0, 1.0e-6))
  // ascent on (-(x-3)^2) reaches 3
  let t = Obj((y : Array[Double]) => -@core.sq(y[0] - 3.0), "hill")
  let got = t.ascent([0.0], 0.1, 200)
  assert_true(@core.close(got[0], 3.0, 1.0e-3))
}
