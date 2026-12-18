///|
/// Fisher eDSL — Fisher information as a metric on statistical manifolds (T9, G8).
/// Algebra: information additivity for independent data; Schur complement
/// quotients out nuisance directions; Jacobi eigen diagonalises (orthogonal).
pub(all) struct Fisher {
  mat : Array[Array[Double]]
  at : Array[Double]
}

///|
pub fn Fisher::Fisher(mat : Array[Array[Double]], at : Array[Double]) -> Fisher {
  { mat, at, }
}

///|
/// Analytic FIM of N(mu, sigma^2) at (mu, sigma), n samples.
pub fn Fisher::of_normal(n : Int32, sigma : Double) -> Fisher {
  guard n > 0 && sigma > 0.0 else {
    abort("Fisher::of_normal: require n > 0, sigma > 0")
  }
  let s2 = sigma * sigma
  Fisher([[n.to_double() / s2, 0.0], [0.0, 2.0 * n.to_double() / s2]], [
    0.0, sigma,
  ])
}

///|
/// Information additivity: I(x, y) = I(x) + I(y) for independent data.
pub impl Add for Fisher with fn add(self, other) -> Fisher {
  let d = self.mat.length()
  Fisher(
    Array::makei(d, i => Array::makei(d, j => self.mat[i][j] + other.mat[i][j])),
    self.at,
  )
}

///|
pub fn Fisher::quad(self : Fisher, v : Array[Double]) -> Double {
  @core.quad_form(self.mat, v)
}

///|
/// Natural gradient: I^{-1} g (2-parameter manifolds).
pub fn Fisher::natural_grad(self : Fisher, g : Array[Double]) -> Array[Double] {
  guard g.length() == 2 else {
    abort("natural_grad: expected a 2-element gradient")
  }
  let m = self.mat
  @core.solve2x2(m[0][0], m[0][1], m[1][0], m[1][1], g[0], g[1])
}

///|
/// Orthogonal diagonalisation of the metric (Jacobi).
pub fn Fisher::eig(self : Fisher) -> @core.Eig2 {
  @core.jacobi_eig2(self.mat[0][0], self.mat[0][1], self.mat[1][1])
}

///|
/// Efficient information for parameter i after quotienting nuisance j (G4+G8).
pub fn Fisher::efficient(self : Fisher, i : Int32, j : Int32) -> Double {
  @core.schur2(self.mat, i, j)
}

///|
test "fisher: L9 additivity, natural gradient, Schur" {
  let i1 = Fisher::of_normal(50, 2.0)
  let tot = i1 + i1
  assert_true(@core.close(tot.mat[0][0], i1.mat[0][0] * 2.0, 1.0e-12))
  // natural gradient of quadratic loglik lands on the optimum in one step
  let g = [12.5 * (0.5 - 1.0), 0.0] // grad at mu=1 for mu_hat=0.5
  let ng = i1.natural_grad(g)
  assert_true(@core.close(ng[0], -0.5, 1.0e-12))
  let e = i1.eig()
  assert_true(@core.close(e.l1 + e.l2, 12.5 + 25.0, 1.0e-9))
  assert_true(@core.close(i1.efficient(0, 1), 12.5, 1.0e-12))
}
