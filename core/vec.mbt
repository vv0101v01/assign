///|
/// Orthogonal space kernel: inner products, Gram–Schmidt, projections (G2).
/// Axiom L1: gram_schmidt output is orthonormal.
pub fn dot(a : Array[Double], b : Array[Double]) -> Double {
  guard a.length() == b.length() else { abort("dot: dimension mismatch") }
  let mut s = 0.0
  for i in 0..<a.length() {
    s = s + a[i] * b[i]
  }
  s
}

///|
pub fn norm_sq(a : Array[Double]) -> Double {
  dot(a, a)
}

///|
pub fn norm(a : Array[Double]) -> Double {
  norm_sq(a).sqrt()
}

///|
pub fn vadd(a : Array[Double], b : Array[Double]) -> Array[Double] {
  Array::makei(a.length(), i => a[i] + b[i])
}

///|
pub fn vsub(a : Array[Double], b : Array[Double]) -> Array[Double] {
  Array::makei(a.length(), i => a[i] - b[i])
}

///|
pub fn vscale(s : Double, a : Array[Double]) -> Array[Double] {
  Array::makei(a.length(), i => s * a[i])
}

///|
/// s*x + y (single pass, no temporary).
pub fn vaxpy(s : Double, x : Array[Double], y : Array[Double]) -> Array[Double] {
  Array::makei(x.length(), i => s * x[i] + y[i])
}

///|
/// Gram–Schmidt under ⟨u,v⟩ = dot(u,v)/nrm (nrm=1: Euclidean; nrm=n: empirical L2).
pub fn gram_schmidt_ip(
  basis : Array[Array[Double]],
  nrm : Double,
  tol : Double,
) -> Array[Array[Double]] {
  let out : Array[Array[Double]] = []
  for j in 0..<basis.length() {
    let mut v = basis[j]
    for k in 0..<out.length() {
      let c = dot(v, out[k]) / nrm
      v = vaxpy(-c, out[k], v)
    }
    let nv = (dot(v, v) / nrm).sqrt()
    if nv > tol {
      out.push(vscale(1.0 / nv, v))
    }
  }
  out
}

///|
pub fn project_coeffs(
  v : Array[Double],
  ortho : Array[Array[Double]],
  nrm : Double,
) -> Array[Double] {
  Array::makei(ortho.length(), i => dot(v, ortho[i]) / nrm)
}

///|
pub fn reconstruct(
  coeffs : Array[Double],
  ortho : Array[Array[Double]],
) -> Array[Double] {
  let mut out = Array::make(ortho[0].length(), 0.0)
  for i in 0..<ortho.length() {
    out = vaxpy(coeffs[i], ortho[i], out)
  }
  out
}

///|
/// Monomial basis {1, x, x^2, ...} evaluated on sample points (series methods).
pub fn mono_design(xs : Array[Double], deg : Int32) -> Array[Array[Double]] {
  Array::makei(deg + 1, j => {
    Array::makei(xs.length(), i => @math.pow(xs[i], j.to_double()))
  })
}

///|
test "vec: L1 orthonormality and Pythagoras" {
  let b = [
    Array::makei(3, i => (i + 1).to_double()),
    [3.0, 1.0, 2.0],
    [1.0, -1.0, 0.5],
  ]
  let o = gram_schmidt_ip(b, 1.0, 1.0e-12)
  assert_true(o.length() == 3)
  for i in 0..<3 {
    for j in 0..<3 {
      let want = if i == j { 1.0 } else { 0.0 }
      assert_true(close(dot(o[i], o[j]), want, 1.0e-9))
    }
  }
  // Pythagoras: v = proj + resid, proj ⊥ resid
  let v = [1.0, 2.0, 3.0]
  let c = project_coeffs(v, o, 1.0)
  let p = reconstruct(c, o)
  let r = vsub(v, p)
  assert_true(close(norm_sq(v), norm_sq(p) + norm_sq(r), 1.0e-9))
}
