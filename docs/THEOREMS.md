# THEOREMS — 由實作推導出的定理與演算法

每條定理給出：**聲明 → 推導線索 → 演算法 → 計算證據（測試）**。索引 T1–T10 對應 AXIOMS.md §3。
「有限取證 ⟹ 無限命題」的證明機制（M1 餘歸納…M8 緊緻性）見 `docs/PROOFS.md`。

---

## T1 — MLE：正交分解的 Pythagoras 極大化

**聲明**：在指數族中，MLE = 矩匹配；正交坐標下負對數概似是變數可分的凸二次型，
Gram–Schmidt（共軛）方向 + 精確線搜索有限步終止。

- **O**：`mle_orthogonal`（`algo/mle.mbt`）— LsqFit，β̂ = (1.4, 0.8)，Pythagoras 殘差分解誤差 < 1e-9。
- **D**：`mle_dual` — DualFit，η-空間自然梯度上升 300 步達矩匹配 |mom_err| < 2e-3。
- **Q**：`mle_quotient` — MixtureFit，33² 網格 EM 初始化 + 規範代表（標籤交換不變 1e-12）。
- **eDSL**：`Obj`（`eval`/`grad`/`ascent`/`ascent_canon`）+ `Model`。

## T2 — ELBO：變分下界在 KL 投影處取等

**聲明**：ELBO(q) = log Z − KL(q‖p)，故 ELBO ≤ log Z，等號成立於 q = p；
變分參數的坐標上升（自然梯度）收斂到該投影。

- **O**：`elbo_orthogonal` — 最優 φ* = (0.75, √0.5)，ELBO 達 logZ（gap < 1e-12 級，憑證用確定性網格期望）。
- **D**：`elbo_dual` — DualTrack，η 上升 300 步 `bound_ok`（gap < 1e-9）。
- **Q**：`elbo_quotient` — GaugeFit，±s 規範不變（1e-12）。
- **eDSL**：`Elbo`（`eval`/`argmax`/`argmax_canon`/`vi_gaussian`）。

## T3 — KL：Parseval 譜與 DV 對偶

**聲明**：KL 散度 = 譜係數能量（Parseval）= DV 對偶 sup 的最壞情形誤差；
商空間上 KL 取軌道代表之最小值。

- **O**：`kl_orthogonal` — SeriesRes，KL = ½Σaₙ²/φₙ，a₀ 與閉式 0.02 相符（容差 1e-5）。
- **D**：`kl_dual` — DualRes，二次 f_c 的 DV 界 tight（gap < 5e-3）。
- **Q**：`kl_quotient` — QuotKL，min over 51 代表 < 0.02，交換不變 1e-9。
- **eDSL**：`KLDiv`（`between`/`value_grid`/`value_mc`/`dv_bound`/`series_coeffs`）。

## T4 — 變量變換：矩陣平方根、Radon–Nikodym、商不變性

**聲明**：若 X 的密度 ρ，T 可微單射，則 T(X) 的密度含 |det DT|⁻¹ 因子；
正交 T 保 L²；商映射下只餘徑向分布（Rayleigh）。

- **O**：`cov_orthogonal` — 旋轉群合成 R_a∘R_b = R_{a+b}（1e-12）。
- **D**：`cov_dual` — 推前期望值（容差 1e-5）：f = x²+y² 的期望 = 3.0。
- **Q**：`cov_quotient_radial` — Rayleigh 折疊，TV < 0.06。
- **eDSL**：`Flow`（`identity`/`affine1`/`rotation`/`push_density`）+ `Gauss`、`Dist::push`。

## T5 — Score Matching：Stein 恆等式與雙阱商

**聲明**：Hyvärinen 目標 J(θ) = E[½‖s_θ‖² + ∇·s_θ] 在真 score 處取最小 −½（O）；
Stein 恆等式 E[s·f + f′] = 0 使估計器免歸一化常數；商規範下 J 不變。

- **O**：`score_orthogonal` — θ* = (0,−1,0,0)，J* = −0.5（1e-8）。
- **D**：`score_dual` — SteinFit，矩系統 k = 0..3。
- **Q**：`score_quotient` — 雙阱 J(1,−1) = J(−1,1)（1e-9）。
- **eDSL**：`Score`（`of_log_density`/`poly`/`at`/`div_at`，`+`/`−` 運算子重載）。

## T6 — Langevin 動力學：預條件加速與鏡像坐標

**聲明 A（O）**：自然梯度 Langevin dX = P s(X)dt + √(2P)dW（P = Σ）不變測度不變，
但穩定步窗 dt < 2 與 Σ 無關；plain ULA 穩定窗 dt < 2/λmax(Σ⁻¹)。

**聲明 B（D）**：對數坐標（鏡像）Langevin 的 score 由 Stein 關係給出
**s_Y(y) = x·s_X(x) + 1**；它精確保持 x > 0（對偶空間 = 正值正交）。

- **O**：`langevin_orthogonal` — 矩演化 C←ACAᵀ+2dtI vs 預條件 (1−dt)²C+2dtΣ：dt = 1.5 時 plain 發散（err ~ 1e14 量級）而預條件 bounded（err < 3.2‖F‖），MC 協方差誤差 < 1.2。
- **D**：`langevin_dual_mirror(score_x, target_pdf, …)` — **目標律由參數輸入**，鏡像核經 Stein 關係抽取 `s_Y = x·s_X(x)+1`（fix: extract hardcoded encoding）。Gamma(2,1)：TV_mirror < 0.06 且 < TV_projected；P 掃描 Gamma(k,1)×種子共 6 組合全通過（k=1,2 嚴格比較、k=3 噪聲容差 +0.02）。plain ULA 負值漂移計數 > 0。
- **Q**：`langevin_quotient_fold(score_odd, log_pt, …)` — 任意奇 score 雙阱（參數輸入）：|X| 折疊鏈 TV < 0.06；**反交錯對偶鏈** (x,ξ)/(−x,−ξ) 於機器精度重合（invariance_err < 1e-12，經動力學驗證而非恆真宣告）；**負控制**：非奇 score 必破壞該恆等式（err > 0.1）——證明測試機制可失敗。P 掃描 well 族 c∈{1,0.25}×種子。
- **eDSL**：`Langevin`（`gaussian_target`/`precond_gaussian`/`with_precond`，預條件欄位 P 同時作為漂移與噪聲協方差——即 RLMC/自然梯度 Langevin）。

## T7 — Fokker–Planck：Hermite 譜與矩閉合

**聲明**：OU 過程的 FP 算子在 Hermite 基下對角（L*φₙ = −nφₙ，φₙ = Heₙγ/√(n!)）；
係數演化 ȧₙ = −n aₙ，且 a₁ = −m（平均場方程 ṁ = −m）、a₂ = (v−1)/√2（方差方程 v̇ = −2v+2）。
商空間上任意 ρ₀ 的質量中心演化由 canon_mass1 給出。

- **O**：`fp_orthogonal` — m_err/v_err < 2e-5，rate_err < 1e-8。
- **D**：`fp_dual` — ṁ=−m、u̇=−2u+2、ġ=(m−v+1)g（rate_err < 1e-8）。
- **Q**：`fp_quotient` — 線性 c·ρ₀ 質量漂移 < 2e-6，canon_mass1 1e-12。
- **eDSL**：`Fp`（`ou`/`of_score1`/`step_grid`/`mass`/`canon_mass1`）。
- **陷阱記錄**：投影係數必須用對偶配對 aₙ = ∫ρ·Heₙ/√(n!)dx（⟨f,g⟩_* = ∫fg/γ 下正交歸一），
  誤用 ∫ρφₙ dx 會得到 0.245 級誤差（L²(dx) 不正交）。

## T8 — W₂ 梯度流：JKO 統一定理

**聲明（核心）**：KL(ρ‖γ) 的 W₂ 梯度流 = Fokker–Planck 方程（JKO）。
高斯軌跡族中，一步 JKO = 一次 FP 半步離散：
m′ = m/(1+τ)、u′ = (u + √(u² + 4τ(1+τ)))/(2(1+τ))。

- **O**：`wgf_orthogonal` — JKO 邊際 vs OU 精確邊際誤差 < 2e-5；τ 減半收斂率 ≈ 2（O(τ) 離散）。
- **D**：`wgf_dual` — Kantorovich 對偶證書 gap < 1e-5；W2²(N(0,1),N(1,4)) = 2 與閉式一致。
- **Q**：`wgf_quotient` — 純熵流 v₀+2t（rate_err < 1e-8）；平移商 gauge 1e-12。
- **eDSL**：`Wgf`（`kl_to_standard`/`entropy_only`/`flow`/`w2_sq`）。

## T9 — Fisher 資訊矩陣：自然梯度 = 預條件 + 有效資訊

**聲明**：I(θ) = E[∇log p ∇log pᵀ]；自然梯度 I⁻¹∇ℓ 是對參數重參數化不變的
Newton 步（任意條件數下 1 步收斂於二次型）；商掉干擾方向後有效資訊 = Schur 補。

- **O**：`fim_orthogonal` — 病態二次型（I = diag(12.5, 25)）：natural 1 步 vs plain > 40 步（lr = 0.07 穩定）。
- **D**：`fim_dual` — Cramér–Rao 飽和（1e-3）；score 協方差 = I/n。
- **Q**：`fim_quotient` — Schur(100,50,50) = 50（gauge 不變 1e-12）；OLS 飽和 0.006。
- **eDSL**：`Fisher`（`of_normal`/`quad`/`natural_grad`/`eig`/`efficient`，`Add` 重載）。

## T10 — Contrastive Divergence：正交化加速與 Stein 控制變量

**聲明 A（O）**：CD 梯度上升的 Gram–Schmidt 正交化方向 + 精確線搜索
（α = ⟨g,d⟩/⟨d,Ad⟩，曲率由梯度差分估計）遠快於最陡上升（實測 7 vs 32 步）。

**聲明 B（D）**：Stein 控制變量 w = x·s(x)+1 有 E_model[w] = 0（v = x 的 Stein 恆等式），
λ-最優化估計器不偏且降低方差（MSE_stein < MSE_raw）。

- **O**：`cd_orthogonal` — 步數 7 vs 32（種子 1.0）、殘差梯度 < 1e-5；P 掃描 3 種子均 ortho < plain（比較式、種子相依）。
- **D**：`cd_dual` — 平穩 persistent 鏈 + 最優 λ：MSE 對比（256 鏈 × 400 reps）。
- **Q**：`cd_quotient` — persistent 鏈 ±3 初值 TV < 0.08、梯度一致性 3e-3。
- **eDSL**：`Boltz`/`CD`（`trainer`/`with_dt`/`grad`/`step_chain`/`neg_phase`）；Stein CV 之典範實作在 `algo/cd.mbt::cd_dual`。
- **陷阱記錄**：對稱模型下 w = s·E+E′（E 偶、s 奇）是奇函數，與偶統計量（x²/2, x⁴/4）零相關——CV 失效；
  必須取奇測試函數 v = x → w = x·s(x)+1（偶函數）。

---

## 全域統一圖（JKO 管線）

```
        Score (T5)  ──►  Fisher (T9, natural gradient)
           │                    │
           ▼                    ▼
     Langevin (T6)  ◄──  JKO/W2 flow (T8)  =  Fokker–Planck (T7)
           │                    │
           └────► CD (T10) ◄── KL (T3) ◄── ELBO (T2) ◄── MLE (T1)
                        變量變換 (T4) 貫穿：白化 / Radon–Nikodym / 商不變
```
