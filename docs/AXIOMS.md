# statflow 公理系統（Axiomatic System）

> 方法論閉環：**語法查證 → 全域公理 G → 定理 T → 三重特化算法 A（正交 O／對偶 D／商 Q）→ 數值驗證 V（moon test）→ 一致性回歸**。
> 語法查證基準：moon 0.1.20261207（2026-12），新式 `moon.mod`/`moon.pkg` DSL、`impl Add for T with fn add`、`fn[T] T::method`、`let mut`、`Array::makei`、prelude `assert_eq/abort/inspect`。

---

## 1. 全域公理（Global Axioms）

| # | 公理 | 形式化 | 落點 |
|---|------|--------|------|
| G1 | Kolmogorov 機率公理 | P ≥ 0；可列可加；P(Ω)=1；E 線性 | `core/quad.mbt`, `core/stats.mbt` |
| G2 | 內積空間公理 | ⟨u,v⟩ 對稱、雙線性、正定；Gram–Schmidt 產生正交基；Pythagoras 分解 | `core/vec.mbt` |
| G3 | 對偶公理 | 對偶配對 ⟨ℓ,x⟩ = ⟨rep,x⟩（Riesz）；Fenchel/DV/Kantorovich/Stein 上確界對偶 | `core/dual.mbt` |
| G4 | 商空間公理 | 等價關係 ~；f 下沉至 X/~ ⟺ f = f∘canon；canon∘canon = canon | `core/quotient.mbt` |
| G5 | 變量變換公理 | p_Y(y) = p_X(T⁻¹y)·\|det J_{T⁻¹}(y)\|；log 形式可加 | `edsl/flow.mbt`, `algo/cov.mbt` |
| G6 | Itô 擴散公理 | dX = b dt + √(2D) dW ⟺ ∂_tρ = −∇·(bρ) + D Δρ（Fokker–Planck） | `edsl/fp.mbt`, `edsl/langevin.mbt`, `algo/fp.mbt` |
| G7 | JKO 梯度流公理 | KL/Entropy 的 W₂ 梯度流 = Fokker–Planck；粒子實現 = Langevin | `edsl/wgf.mbt`, `algo/wgf.mbt` |
| G8 | 資訊恆等式公理 | E_p[∇log p] = 0；I(θ) = E[score·scoreᵀ] = −E[∇²log p]；Cramér–Rao | `algo/fim.mbt` |

## 2. 局部公理（Local Axioms，逐模組）

| # | 公理 | 驗證 |
|---|------|------|
| L1 | Gram–Schmidt 輸出兩兩正交且單位長 | `core` 測試 |
| L2 | RNG 同種子 ⇒ 同序列（可重現計算） | `core` 測試 |
| L3 | 中點積分對線性被積函數精確 | `core` 測試 |
| L4 | Riesz 對偶配對線性 | `core` 測試 |
| L5 | canon 幪等：canon∘canon = canon | `core` 測試 |
| L6 | Dist 組合子密度可歸一 | `edsl` 測試 |
| L7 | Flow 複合之 log_det 可加（鏈式法則） | `edsl` 測試 |
| L8 | Obj 代數同態：(a+b).eval = a.eval + b.eval | `edsl` 測試 |
| L9 | Fisher 可加：I(獨立資料) = I₁ + I₂ | `edsl` 測試 |
| L10 | Score 可加：score(p·q) = score(p) + score(q) | `edsl` 測試 |
| L11 | 輸入防護：公開 API 對域外輸入明確 abort 拒絕（禁靜默 NaN/inf）；目標律/核由參數輸入，禁止硬編碼於演算法內 | `guard` 層 + P 掃描 |

## 3. 定理 → 三重特化 → 算法（摘要）

每條定理 **T** 均特化為三條演算法：**O**（正交空間：投影／Parseval／正交對角化／白化）、**D**（對偶空間：變分上確界／對偶配對／Stein）、**Q**（商空間：不變性／典範代表元／商流形）。全表見 `docs/THEOREMS.md`。

| T | 結構 | O | D | Q |
|---|------|---|---|---|
| T1 | MLE | `mle_orthogonal` | `mle_dual` | `mle_quotient` |
| T2 | ELBO | `elbo_orthogonal` | `elbo_dual` | `elbo_quotient` |
| T3 | KL | `kl_orthogonal` | `kl_dual` | `kl_quotient` |
| T4 | Change of Variables | `cov_orthogonal` | `cov_dual` | `cov_quotient_radial` |
| T5 | Score Matching | `score_orthogonal` | `score_dual` | `score_quotient` |
| T6 | Langevin | `langevin_orthogonal` | `langevin_dual_mirror` | `langevin_quotient_fold` |
| T7 | Fokker–Planck | `fp_orthogonal` | `fp_dual` | `fp_quotient` |
| T8 | WGF | `wgf_orthogonal` | `wgf_dual` | `wgf_quotient` |
| T9 | FIM | `fim_orthogonal` | `fim_dual` | `fim_quotient` |
| T10 | CD | `cd_orthogonal` | `cd_dual` | `cd_quotient` |

## 4. 核心邏輯閉環

1. **公理 → 定理**：G2+G5 ⟹ T4；G3+G1 ⟹ T3；G6+G7 ⟹ T7↔T8↔T6 三角閉環（JKO：WGF(KL) = FP = Langevin 的分佈演化）；G8 ⟹ T9/T5。
2. **定理 → 算法**：每 T 三特化 = 三條可執行演算法（上表 30 條）。
3. **算法 → 驗證**：每演算法配對 `moon test` 數值斷言（精確恆等式 tol 1e-8~1e-6；蒙地卡羅 tol 由種子固定）；`P:` 前綴測試為**屬性/組合掃描**（跨輸入網格 × 種子，斷言可失敗——含負控制），反制恆真永綠。
4. **驗證 → 公理**：`core`/`edsl` 局部公理測試保證計算基礎一致；全綠 = 閉環自洽。
5. **有限 ⟹ 無限（證明機制 M1–M8）**：測試只覆蓋有限網格/步數/樣本；
   餘歸納、超限歸納、反證法、機率法、局部-整體、雙射、泛性質、緊緻性
   按需把有限取證升級為無限命題——見 `docs/PROOFS.md` 對照表。
