///|
/// Small dense linear algebra: matrices as Array[Array[Double]] (G2).
/// Includes Jacobi eigen-decomposition of symmetric 2x2 (orthogonal diagonalisation).
pub fn mat_vec(m : Array[Array[Double]], v : Array[Double]) -> Array[Double] {
  Array::makei(m.length(), i => dot(m[i], v))
}

///|
pub fn transpose(m : Array[Array[Double]]) -> Array[Array[Double]] {
  Array::makei(m[0].length(), j => Array::makei(m.length(), i => m[i][j]))
}

///|
pub fn mat_mul(
  a : Array[Array[Double]],
  b : Array[Array[Double]],
) -> Array[Array[Double]] {
  let bt = transpose(b)
  Array::makei(a.length(), i => Array::makei(bt.length(), j => dot(a[i], bt[j])))
}

///|
pub fn quad_form(m : Array[Array[Double]], v : Array[Double]) -> Double {
  dot(v, mat_vec(m, v))
}

///|
pub fn mat_frob_diff(
  a : Array[Array[Double]],
  b : Array[Array[Double]],
) -> Double {
  let mut s = 0.0
  for i in 0..<a.length() {
    for j in 0..<a[0].length() {
      s = s + sq(a[i][j] - b[i][j])
    }
  }
  s.sqrt()
}

///|
pub fn eye2() -> Array[Array[Double]] {
  [[1.0, 0.0], [0.0, 1.0]]
}

///|
/// Symmetric 2x2 eigen via one Jacobi rotation: [[a,b],[b,c]] = R^T diag(l1,l2) R.
pub(all) struct Eig2 {
  l1 : Double
  l2 : Double
  c : Double
  s : Double
}

///|
pub fn jacobi_eig2(a : Double, b : Double, c : Double) -> Eig2 {
  let theta = 0.5 * @math.atan2(2.0 * b, a - c)
  let cs = @math.cos(theta)
  let sn = @math.sin(theta)
  let l1 = cs * cs * a + 2.0 * cs * sn * b + sn * sn * c
  let l2 = sn * sn * a - 2.0 * cs * sn * b + cs * cs * c
  { l1, l2, c: cs, s: sn, }
}

///|
/// Solve [[a,b],[c,d]] x = [r1, r2].
pub fn solve2x2(
  a : Double,
  b : Double,
  c : Double,
  d : Double,
  r1 : Double,
  r2 : Double,
) -> Array[Double] {
  let det = a * d - b * c
  guard det.abs() > 1.0e-14 else { abort("solve2x2: singular") }
  [(d * r1 - b * r2) / det, (a * r2 - c * r1) / det]
}

///|
/// Solve A x = b for small dense A (Gaussian elimination, partial pivoting).
pub fn solve_dense(
  a : Array[Array[Double]],
  b : Array[Double],
) -> Array[Double] {
  let n = b.length()
  let m = Array::makei(n, i => {
    Array::makei(n + 1, j => if j < n { a[i][j] } else { b[i] })
  })
  for k in 0..<n {
    // pivot
    let mut p = k
    for i in k..<n {
      if m[i][k].abs() > m[p][k].abs() {
        p = i
      }
    }
    guard m[p][k].abs() > 1.0e-14 else { abort("solve_dense: singular") }
    if p != k {
      let tmp = m[p]
      m[p] = m[k]
      m[k] = tmp
    }
    for i in (k + 1)..<n {
      let f = m[i][k] / m[k][k]
      for j in k..<(n + 1) {
        m[i][j] = m[i][j] - f * m[k][j]
      }
    }
  }
  let x = Array::make(n, 0.0)
  for i in 0..<n {
    let idx = n - 1 - i
    let mut s = m[idx][n]
    for j in (idx + 1)..<n {
      s = s - m[idx][j] * x[j]
    }
    x[idx] = s / m[idx][idx]
  }
  x
}

///|
/// Solve the SPD square root L with L L^T = m (via Jacobi diagonalisation).
pub fn sqrt_spd2(m : Array[Array[Double]]) -> Array[Array[Double]] {
  let e = jacobi_eig2(m[0][0], m[0][1], m[1][1])
  // m = G^T diag(l) G with G = [[c, s], [-s, c]]  ⇒  L = G^T D^{1/2}
  [
    [e.c * e.l1.max(0.0).sqrt(), -e.s * e.l2.max(0.0).sqrt()],
    [e.s * e.l1.max(0.0).sqrt(), e.c * e.l2.max(0.0).sqrt()],
  ]
}

///|
/// Schur complement m_ii - m_ij^2 / m_jj: efficient information after
/// quotienting out one nuisance direction (G4 applied to G8).
pub fn schur2(m : Array[Array[Double]], i : Int32, j : Int32) -> Double {
  m[i][i] - m[i][j] * m[j][i] / m[j][j]
}

///|
test "mat: jacobi eigen reconstructs and stays orthogonal" {
  let e = jacobi_eig2(2.0, 0.8, 1.0)
  // R^T diag R == A
  let a11 = e.c * e.c * e.l1 + e.s * e.s * e.l2
  let a22 = e.s * e.s * e.l1 + e.c * e.c * e.l2
  let a12 = e.c * e.s * (e.l1 - e.l2)
  assert_true(close(a11, 2.0, 1.0e-9))
  assert_true(close(a22, 1.0, 1.0e-9))
  assert_true(close(a12, 0.8, 1.0e-9))
  // orthogonality of R
  assert_true(close(e.c * e.c + e.s * e.s, 1.0, 1.0e-12))
  // eigenvalues sorted-free correctness: trace / det
  assert_true(close(e.l1 + e.l2, 3.0, 1.0e-9))
  assert_true(close(e.l1 * e.l2, 2.0 - 0.64, 1.0e-9))
  assert_true(close(schur2([[100.0, 50.0], [50.0, 50.0]], 0, 1), 50.0, 1.0e-9))
}
