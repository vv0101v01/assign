///|
/// statflow demo — one executable run through the JKO pipeline:
/// score models → Fisher metric → natural-gradient descent on KL
/// (= W₂ gradient flow) → Fokker–Planck evolution, all specialising to
/// orthogonal / dual / quotient spaces through the same eDSLs.
fn main {
  // ---- T1: MLE by orthogonal least squares (x = 0..4, y = [1,3,2,5,4])
  let xs = [0.0, 1.0, 2.0, 3.0, 4.0]
  let ys = [1.0, 3.0, 2.0, 5.0, 4.0]
  let fit = @algo.mle_orthogonal(xs, ys)
  println("T1  orthogonal MLE  beta_hat = (\{fit.beta[0]}, \{fit.beta[1]})")

  // ---- T3: KL via Parseval Hermite series
  let r3 = @core.Rng(3.0)
  let a = @algo.kl_orthogonal(
    @edsl.Dist::normal(0.0, 1.0),
    @edsl.Dist::normal(2.0, 1.0),
    @edsl.Dist::normal(0.0, 1.0).sample_n(2000, r3),
    12,
  )
  println(
    "T3  orthogonal KL  a0 = \{a.a0} (≈ KL), parseval lhs/rhs = \{a.parseval_lhs} / \{a.parseval_rhs}",
  )

  // ---- T6: preconditioned vs plain Langevin moments (dt = 0.05, 30 steps)
  let sigma = [[2.0, 0.8], [0.8, 1.0]]
  let stab = @algo.langevin_orthogonal(sigma, 1.5, 30)
  println(
    "T6  Langevin        plain err = \{stab.err_plain}, preconditioned err = \{stab.err_white}",
  )

  // ---- T9: FIM = natural gradient; T10: orthogonalised CD ascent
  let acc = @algo.fim_orthogonal([0.5, 2.0], 50, 2.0)
  println(
    "T9  FIM             natural steps = \{acc.nat_steps}, plain steps = \{acc.plain_steps}",
  )
  let d = @algo.cd_data(100, 1.0)
  let ca = @algo.cd_orthogonal(d, 1.0e-5)
  println(
    "T10 CD ascent       orthogonal steps = \{ca.steps_ortho}, plain steps = \{ca.steps_plain}",
  )

  // ---- JKO core identity: one W2 step on KL = one Fokker–Planck step
  let w = @edsl.Wgf::kl_to_standard(0.1)
  let path = w.flow(@edsl.Gauss(0.0, 2.0), 1)
  let ou = @algo.fp_orthogonal(0.0, 2.0, 0.1)
  println(
    "JKO identity        one JKO step (m=\{path[1].m}, v=\{path[1].v}); FP spectral errors (\{ou.m_err}, \{ou.v_err})",
  )
}
