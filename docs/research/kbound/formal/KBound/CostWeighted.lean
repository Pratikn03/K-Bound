import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
# Cost-weighted worst-case rule (`prop:passa-t1`, real-arithmetic part)

A harmful update costs `lambda` times a missed gain. On the half-benefit scale
(benefit divided by twice the disagreement mass) the feasible interval at margin
`M` and budget `beta` is `[feasibleLower M beta, feasibleUpper M beta]`.

This file proves the comparison of `lambda * max (-L) 0` with `max U 0` for real
numbers. It does not prove that `L` and `U` are the attained endpoints for the
declared class of target laws, and it covers no randomized rule.
-/

namespace KBound

/-- Lower endpoint `L = max (M - β) (-1/2)`. -/
noncomputable def feasibleLower (M beta : ℝ) : ℝ := max (M - beta) (-(1 / 2))

/-- Upper endpoint `U = min (M + β) (1/2)`. -/
noncomputable def feasibleUpper (M beta : ℝ) : ℝ := min (M + beta) (1 / 2)

/-- Threshold `max (β (λ - 1) / (λ + 1)) (β - 1 / (2 λ))`. -/
noncomputable def costThreshold (lambda beta : ℝ) : ℝ :=
  max (beta * (lambda - 1) / (lambda + 1)) (beta - 1 / (2 * lambda))

theorem costThreshold_lt_iff {lambda beta M : ℝ} (hlambda : 1 ≤ lambda) :
    costThreshold lambda beta < M ↔
      beta * (lambda - 1) < M * (lambda + 1) ∧ lambda * (beta - M) < 1 / 2 := by
  have hpos : 0 < lambda := by linarith
  have hsum : 0 < lambda + 1 := by linarith
  have hinv : lambda * (1 / (2 * lambda)) = 1 / 2 := by field_simp
  rw [costThreshold, max_lt_iff, div_lt_iff₀ hsum]
  refine and_congr_right fun _ => ⟨fun h => ?_, fun h => ?_⟩
  · have := mul_lt_mul_of_pos_left h hpos
    linarith [mul_sub lambda beta (1 / (2 * lambda)), mul_sub lambda beta M]
  · refine lt_of_mul_lt_mul_left ?_ hpos.le
    linarith [mul_sub lambda beta (1 / (2 * lambda)), mul_sub lambda beta M]

theorem lt_costThreshold_iff {lambda beta M : ℝ} (hlambda : 1 ≤ lambda) :
    M < costThreshold lambda beta ↔
      M * (lambda + 1) < beta * (lambda - 1) ∨ 1 / 2 < lambda * (beta - M) := by
  have hpos : 0 < lambda := by linarith
  have hsum : 0 < lambda + 1 := by linarith
  have hinv : lambda * (1 / (2 * lambda)) = 1 / 2 := by field_simp
  rw [costThreshold, lt_max_iff, lt_div_iff₀ hsum]
  refine or_congr_right ⟨fun h => ?_, fun h => ?_⟩
  · have := mul_lt_mul_of_pos_left h hpos
    linarith [mul_sub lambda beta (1 / (2 * lambda)), mul_sub lambda beta M]
  · refine lt_of_mul_lt_mul_left ?_ hpos.le
    linarith [mul_sub lambda beta (1 / (2 * lambda)), mul_sub lambda beta M]

/-- Adapting has strictly smaller weighted worst case exactly above the threshold.
Holds for every `λ ≥ 1`, every `β ≥ 0` and every real `M`. -/
theorem cost_weighted_adapt_iff {lambda beta M : ℝ}
    (hlambda : 1 ≤ lambda) (hbeta : 0 ≤ beta) :
    lambda * max (-feasibleLower M beta) 0 < max (feasibleUpper M beta) 0 ↔
      costThreshold lambda beta < M := by
  rw [costThreshold_lt_iff hlambda, feasibleLower, feasibleUpper]
  have hprod : 0 ≤ (lambda - 1) * beta := mul_nonneg (by linarith) hbeta
  constructor
  · intro h
    by_contra hcon
    rw [not_and_or, not_lt, not_lt] at hcon
    refine absurd h (not_lt.mpr ?_)
    have hgap : 0 ≤ beta - M := by
      by_contra hneg
      rcases hcon with hcon | hcon
      · nlinarith
      · nlinarith [mul_pos (by linarith : 0 < lambda) (by linarith : 0 < M - beta)]
    rcases le_total (M - beta) (-(1 / 2)) with hclip | hclip
    · rw [max_eq_right hclip, max_eq_left (by norm_num : (0 : ℝ) ≤ -(-(1 / 2)))]
      exact max_le (le_trans (min_le_right _ _) (by linarith)) (by linarith)
    · rw [max_eq_left hclip, max_eq_left (by linarith : (0 : ℝ) ≤ -(M - beta))]
      have hscaled : 0 ≤ lambda * (beta - M) := mul_nonneg (by linarith) hgap
      refine max_le ?_ (by linarith)
      rcases hcon with hcon | hcon
      · exact le_trans (min_le_left _ _) (by linarith)
      · exact le_trans (min_le_right _ _) (by linarith)
  · rintro ⟨h1, h2⟩
    have hsum : 0 < M + beta := by
      by_contra hneg
      nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ lambda + 1)
        (by linarith : 0 ≤ -(M + beta)), mul_nonneg (by linarith : (0 : ℝ) ≤ lambda) hbeta]
    refine lt_of_lt_of_le ?_ (le_max_left _ _)
    rcases le_total (M - beta) 0 with hgap | hgap
    · have hle : max (-max (M - beta) (-(1 / 2))) 0 ≤ beta - M :=
        max_le (by linarith [le_max_left (M - beta) (-(1 / 2))]) (by linarith)
      refine lt_of_le_of_lt (mul_le_mul_of_nonneg_left hle (by linarith)) ?_
      exact lt_min (by linarith) h2
    · rw [max_eq_right (by linarith [le_max_left (M - beta) (-(1 / 2))] :
        -max (M - beta) (-(1 / 2)) ≤ 0), mul_zero]
      exact lt_min hsum (by norm_num)

/-- Not adapting has strictly smaller weighted worst case exactly below the
threshold, when `λ > 1` or `β ≤ 1/2`. For `λ = 1` and `β > 1/2` this fails. -/
theorem cost_weighted_not_adapt_iff {lambda beta M : ℝ}
    (hlambda : 1 ≤ lambda) (hbeta : 0 ≤ beta) (hregular : 1 < lambda ∨ beta ≤ 1 / 2) :
    max (feasibleUpper M beta) 0 < lambda * max (-feasibleLower M beta) 0 ↔
      M < costThreshold lambda beta := by
  rw [lt_costThreshold_iff hlambda, feasibleLower, feasibleUpper]
  have hprod : 0 ≤ (lambda - 1) * beta := mul_nonneg (by linarith) hbeta
  constructor
  · intro h
    by_contra hcon
    rw [not_or, not_lt, not_lt] at hcon
    obtain ⟨hc1, hc2⟩ := hcon
    rcases max_cases (-max (M - beta) (-(1 / 2))) 0 with ⟨h3, h3'⟩ | ⟨h3, h3'⟩ <;>
    rcases max_cases (min (M + beta) (1 / 2)) 0 with ⟨h4, h4'⟩ | ⟨h4, h4'⟩ <;>
    rw [h3, h4] at h <;>
    rcases max_cases (M - beta) (-(1 / 2)) with ⟨h1, h1'⟩ | ⟨h1, h1'⟩ <;>
    rcases min_cases (M + beta) (1 / 2) with ⟨h2, h2'⟩ | ⟨h2, h2'⟩ <;>
    rw [h1] at h3' <;> rw [h2] at h4' <;> (try rw [h1] at h) <;> (try rw [h2] at h) <;>
    nlinarith
  · intro h
    have hgap : 0 < beta - M := by
      by_contra hcon
      rcases h with h | h
      · nlinarith
      · nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ lambda) (by linarith : 0 ≤ M - beta)]
    have hscaled : 0 < lambda * (beta - M) := mul_pos (by linarith) hgap
    rcases le_total (M - beta) (-(1 / 2)) with hclip | hclip
    · rw [max_eq_right hclip, max_eq_left (by norm_num : (0 : ℝ) ≤ -(-(1 / 2)))]
      refine max_lt ?_ (by linarith)
      rcases hregular with hreg | hreg
      · exact lt_of_le_of_lt (min_le_right _ _) (by linarith)
      · rcases hlambda.lt_or_eq with hstrict | rfl
        · exact lt_of_le_of_lt (min_le_right _ _) (by linarith)
        · refine lt_of_le_of_lt (min_le_left _ _) ?_
          rcases h with h | h <;> linarith
    · rw [max_eq_left hclip, max_eq_left (by linarith : (0 : ℝ) ≤ -(M - beta))]
      refine max_lt ?_ (by linarith)
      rcases h with h | h
      · exact lt_of_le_of_lt (min_le_left _ _) (by linarith)
      · exact lt_of_le_of_lt (min_le_right _ _) (by linarith)

/-- Exact tie case: equality holds only at the threshold. -/
theorem cost_weighted_tie_iff {lambda beta M : ℝ}
    (hlambda : 1 ≤ lambda) (hbeta : 0 ≤ beta) (hregular : 1 < lambda ∨ beta ≤ 1 / 2) :
    lambda * max (-feasibleLower M beta) 0 = max (feasibleUpper M beta) 0 ↔
      M = costThreshold lambda beta := by
  have hadapt := cost_weighted_adapt_iff (M := M) hlambda hbeta
  have hnot := cost_weighted_not_adapt_iff (M := M) hlambda hbeta hregular
  constructor <;> intro h <;> apply le_antisymm
  · exact not_lt.mp fun hlt => (hadapt.mpr hlt).ne h
  · exact not_lt.mp fun hlt => (hnot.mpr hlt).ne' h
  · exact not_lt.mp fun hlt => (hnot.mp hlt).ne h
  · exact not_lt.mp fun hlt => (hadapt.mp hlt).ne' h

/-- Statement on the binary range with every constant written out. The range
hypotheses on `M` and the bound `β ≤ 1/2` are the paper's; the proof uses only
`λ ≥ 1` and `β ≥ 0`. The strict inequality on the left excludes ties. -/
theorem cost_weighted_rule {lambda beta M : ℝ}
    (hlambda : 1 ≤ lambda) (hbeta : 0 ≤ beta) (_hhalf : beta ≤ 1 / 2)
    (_hlow : -(1 / 2) ≤ M) (_hhigh : M ≤ 1 / 2) :
    lambda * max (-(max (M - beta) (-(1 / 2)))) 0 < max (min (M + beta) (1 / 2)) 0 ↔
      max (beta * (lambda - 1) / (lambda + 1)) (beta - 1 / (2 * lambda)) < M :=
  cost_weighted_adapt_iff hlambda hbeta

end KBound
