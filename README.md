# statflow — 10 個統計學習數學結構的公理化 MoonBit 實作

以**公理化閉環**（axiom → theorem → algorithm → test）實作 MLE、ELBO、KL、
變量變換、Score Matching、Langevin、Fokker–Planck、W₂ Gradient Flow、
Fisher 資訊矩陣、Contrastive Divergence。核心統一定理：**JKO —— KL 的
W₂ 梯度流 = Fokker–Planck 方程**。

## 結構

```
statflow/
├── docs/AXIOMS.md      公理 G1–G8（幾何/資訊）、L1–L11（局部）、T1–T10 表
├── docs/THEOREMS.md    定理聲明 → 演算法 → 計算證據（含陷阱記錄）
├── docs/PROOFS.md      證明機制 M1–M8：有限驗證 ⟹ 無限命題（餘歸納/超限/緊緻性…）
├── core/               數值核心：vec/mat（Jacobi 特徵分解、SPD 平方根）、
│                       rng（Park–Miller 常態流）、quad、stats、dual、quotient
├── edsl/               15 個 newtype eDSL（每數學結構一個新型別，運算子重載
│                       + combinator）：Gauss、Dist、Model、Score、Obj、Elbo、
│                       KLDiv、Flow、Langevin、Fp、Wgf、Fisher、CD、CDPhase、Boltz
└── algo/               T1–T10 × (orthogonal / dual / quotient) = 30 演算法
                        + cmd/main（demo）
```

## 特化三空間（每定理 ≥3 演算法，共 30）

| 定理 | orthogonal（正交） | dual（對偶） | quotient（商） |
|---|---|---|---|
| T1 MLE | LsqFit 最小平方式 | 自然梯度矩匹配 | 高斯混合 EM+規範 |
| T2 ELBO | 投影憑證 ProjCert | DualTrack 界 | 規範對稱 GaugeFit |
| T3 KL | Parseval 級數 | Donsker–Varadhan | 商代表 min |
| T4 變量變換 | 旋轉群 R_a∘R_b | 推前期望 | Rayleigh 摺疊 |
| T5 Score | Hyvärinen 場 | Stein 矩系統 | 雙阱規範不變 |
| T6 Langevin | 預條件白化加速 | 鏡像坐標正值 | Z₂ 摺疊鏈 |
| T7 FP | Hermite 譜閉合 | 矩方程（ṁ=−m） | canon_mass1 |
| T8 W2/JKO | 高斯 JKO vs OU | Kantorovich 對偶 | 熵流 gauge |
| T9 FIM | 自然梯度 1 步 | Cramér–Rao 飽和 | Schur 補 |
| T10 CD | 正交化線搜索 | Stein CV | persistent 鏈 |

## 執行

```sh
export PATH="$HOME/.moon/bin:$PATH"
moon test          # 59 tests：core 8 + edsl 13 + algo 38（含 P: 屬性/組合掃描）
moon run cmd/main  # demo：JKO 管線端到端
```

## 深度優化 / 加速（底層）

- **白化 / 預條件**：Jacobi 特徵分解 → SPD 平方根 → 自然梯度 Langevin（T6-O）。
- **自然梯度**：Fisher 逆 × 梯度 = Newton 步（T9-O、T1-D）。
- **Parseval 級數法**：KL 由 Hermite 譜係數能量計算（T3-O、T7）。
- **精確線搜索共軛方向**：CD 上升的正交化（T10-O）。
- **Stein 控制變量**：方差縮減（T10-D）。

## 真實化（fix: extract hardcoded encoding）

- **輸入驅動**：鏡像 Langevin、Z₂ 折疊等演算法之目標律/score/密度/窗口皆由參數輸入；
  Stein 關係 `s_Y = x·s_X(x)+1` 把雙坐標核從目標**抽取**出來——同一演算法跑 Gamma(k,1) 族、
  變異數寬窄不同的雙阱，輸出隨輸入而變。
- **可失敗驗證**：`P:` 前綴測試跨 (參數 × 種子) 組合掃描（6~27 組合/測試），斷言為
  比較式/量級式（校準期間實測 3 次失敗後修正為誠實閾值）；Z₂ 恆等式附**負控制**
  （非奇 score 必須破壞該恆等式）——證明測試機制本身會失敗。
- **盡責防護**：公開 API 全面 `guard`（σ>0、bins>0、hi>lo、等長、tol>0、奇異矩陣…），
  域外輸入明確 abort，拒絕靜默 NaN/inf（公理 L11）。
- **防飄移**：`pkg.generated.mbti`（moon check 產生）為 API 真源；文檔型別/簽名與之同步。

## 關鍵工程教訓（詳見 docs/THEOREMS.md）

- Hermite 投影必須用對偶配對 ∫ρ·Heₙ/√(n!)dx（L²(dx) 下 φₙ 不正交）。
- 鏡像 Langevin 的 score 由 Stein 關係 s_Y = x·s_X(x)+1 給出。
- 對稱模型下奇函數控制變量與偶統計量零相關——CV 需匹配奇偶性。
- 對稱雙峰的掃描式初值會破壞對稱性——persistent 鏈須從對稱初值 burn-in。
