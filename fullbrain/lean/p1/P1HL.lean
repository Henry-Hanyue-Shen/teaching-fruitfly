import Mathlib

/-!
Real-arithmetic invariants for sign-constrained plasticity and leaky rate dynamics.
The scalar adjoint model below is an abstract mathematical template.
-/

namespace P1HL

noncomputable def softplus (θ : ℝ) : ℝ := Real.log (1 + Real.exp θ)

theorem softplus_pos (θ : ℝ) : 0 < softplus θ := by
  apply Real.log_pos
  linarith [Real.exp_pos θ]

theorem softplus_strictMono : StrictMono softplus := by
  intro x y hxy
  apply Real.log_lt_log
  · linarith [Real.exp_pos x]
  · linarith [Real.exp_lt_exp.mpr hxy]

theorem signed_softplus_positive (θ s : ℝ) (hs : s = 1) :
    0 < s * softplus θ := by
  simpa [hs] using softplus_pos θ

theorem signed_softplus_negative (θ s : ℝ) (hs : s = -1) :
    s * softplus θ < 0 := by
  simpa [hs] using neg_neg_of_pos (softplus_pos θ)

theorem signed_softplus_same_sign (θ s : ℝ) (hs : s = -1 ∨ s = 1) :
    0 < s * (s * softplus θ) := by
  rcases hs with rfl | rfl <;> simpa using softplus_pos θ

theorem softplus_inverse_init (c : ℝ) (hc : 0 < c) :
    softplus (Real.log (Real.exp c - 1)) = c := by
  have he : 0 < Real.exp c - 1 := by
    have := Real.exp_lt_exp.mpr hc
    rw [Real.exp_zero] at this
    linarith
  unfold softplus
  rw [Real.exp_log he]
  have hsum : 1 + (Real.exp c - 1) = Real.exp c := by ring
  rw [hsum, Real.log_exp]

/-- The signed count is recovered exactly in real arithmetic. -/
theorem signed_softplus_inverse_init (c s : ℝ) (hc : 0 < c) :
    s * softplus (Real.log (Real.exp c - 1)) = s * c := by
  rw [softplus_inverse_init c hc]

noncomputable def projectedUpdate (wmax w η d : ℝ) : ℝ :=
  min wmax (max 0 (w + η * d))

theorem projectedUpdate_mem_Icc (wmax w η d : ℝ) (hmax : 0 ≤ wmax) :
    projectedUpdate wmax w η d ∈ Set.Icc 0 wmax := by
  exact ⟨le_min hmax (le_max_left _ _), min_le_left _ _⟩

/-- Both the learning rate and update direction can vary arbitrarily with time. -/
noncomputable def projectedTrajectory (wmax w0 : ℝ) (η d : ℕ → ℝ) : ℕ → ℝ
  | 0 => w0
  | t + 1 => projectedUpdate wmax (projectedTrajectory wmax w0 η d t) (η t) (d t)

theorem projectedTrajectory_mem_Icc (wmax w0 : ℝ) (η d : ℕ → ℝ)
    (hmax : 0 ≤ wmax) (h0 : w0 ∈ Set.Icc 0 wmax) (t : ℕ) :
    projectedTrajectory wmax w0 η d t ∈ Set.Icc 0 wmax := by
  induction t with
  | zero => exact h0
  | succ t _ => exact projectedUpdate_mem_Icc _ _ _ _ hmax

/-- A finite list of (learning rate, direction) updates preserves the interval. -/
theorem projected_fold_mem_Icc (wmax w0 : ℝ) (updates : List (ℝ × ℝ))
    (hmax : 0 ≤ wmax) (h0 : w0 ∈ Set.Icc 0 wmax) :
    updates.foldl (fun w u => projectedUpdate wmax w u.1 u.2) w0 ∈ Set.Icc 0 wmax := by
  induction updates generalizing w0 with
  | nil => exact h0
  | cons u us ih => exact ih _ (projectedUpdate_mem_Icc _ _ _ _ hmax)

/-- Projection allows a zero weight, so this is a weak sign guarantee. -/
theorem projected_signed_nonnegative (wmax w η d s : ℝ)
    (hmax : 0 ≤ wmax) (hs : s = -1 ∨ s = 1) :
    0 ≤ s * (s * projectedUpdate wmax w η d) := by
  have h := (projectedUpdate_mem_Icc wmax w η d hmax).1
  rcases hs with rfl | rfl <;> simpa using h

noncomputable def rateStep (a r f : ℝ) : ℝ := (1 - a) * r + a * f

/-- The endpoint a = 0 is also allowed by the stronger statement. -/
theorem rateStep_mem_Icc (a r f R : ℝ) (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (hr : r ∈ Set.Icc 0 R) (hf : f ∈ Set.Icc 0 R) :
    rateStep a r f ∈ Set.Icc 0 R := by
  have h1a : 0 ≤ 1 - a := sub_nonneg.mpr ha1
  constructor
  · exact add_nonneg (mul_nonneg h1a hr.1) (mul_nonneg ha0 hf.1)
  · have hleft := mul_le_mul_of_nonneg_left hr.2 h1a
    have hright := mul_le_mul_of_nonneg_left hf.2 ha0
    unfold rateStep
    nlinarith

/-- Time-dependent Euler coefficients are permitted. -/
noncomputable def rateTrajectory (a f : ℕ → ℝ) (r0 : ℝ) : ℕ → ℝ
  | 0 => r0
  | t + 1 => rateStep (a t) (rateTrajectory a f r0 t) (f t)

theorem rateTrajectory_mem_Icc (a f : ℕ → ℝ) (r0 R : ℝ)
    (ha : ∀ t, a t ∈ Set.Icc 0 1) (hf : ∀ t, f t ∈ Set.Icc 0 R)
    (h0 : r0 ∈ Set.Icc 0 R) (t : ℕ) :
    rateTrajectory a f r0 t ∈ Set.Icc 0 R := by
  induction t with
  | zero => exact h0
  | succ t ih => exact rateStep_mem_Icc _ _ _ _ (ha t).1 (ha t).2 ih (hf t)

/-- A time window must be nonempty for the ordinary arithmetic mean. -/
theorem finite_time_mean_mem_Icc (v : ℕ → ℝ) (R : ℝ) (n : ℕ) (hn : 0 < n)
    (hv : ∀ t < n, v t ∈ Set.Icc 0 R) :
    (∑ t ∈ Finset.range n, v t) / (n : ℝ) ∈ Set.Icc 0 R := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  constructor
  · apply div_nonneg _ hnR.le
    exact Finset.sum_nonneg (fun t ht => (hv t (Finset.mem_range.mp ht)).1)
  · apply (div_le_iff₀ hnR).mpr
    calc
      (∑ t ∈ Finset.range n, v t) ≤ ∑ _t ∈ Finset.range n, R :=
        Finset.sum_le_sum (fun t ht => (hv t (Finset.mem_range.mp ht)).2)
      _ = R * (n : ℝ) := by simp [mul_comm]

theorem rate_time_mean_mem_Icc (a f : ℕ → ℝ) (r0 R : ℝ)
    (ha : ∀ t, a t ∈ Set.Icc 0 1) (hf : ∀ t, f t ∈ Set.Icc 0 R)
    (h0 : r0 ∈ Set.Icc 0 R) (start n : ℕ) (hn : 0 < n) :
    (∑ t ∈ Finset.range n, rateTrajectory a f r0 (start + t)) / (n : ℝ) ∈ Set.Icc 0 R := by
  apply finite_time_mean_mem_Icc _ R n hn
  intro t _
  exact rateTrajectory_mem_Icc a f r0 R ha hf h0 (start + t)

/-! Scalar finite-horizon differentiation. The initial state is independent of p. -/

noncomputable def scalarState (a c : ℝ) (φ : ℝ → ℝ) (x0 : ℝ) : ℕ → ℝ → ℝ
  | 0, _ => x0
  | t + 1, p =>
      (1 - a) * scalarState a c φ x0 t p +
      a * φ (c * scalarState a c φ x0 t p + p * scalarState a c φ x0 t p)

noncomputable def scalarInput (a c : ℝ) (φ : ℝ → ℝ) (x0 p : ℝ) (t : ℕ) : ℝ :=
  c * scalarState a c φ x0 t p + p * scalarState a c φ x0 t p

noncomputable def stateCoefficient (a c : ℝ) (φ φ' : ℝ → ℝ)
    (x0 p : ℝ) (t : ℕ) : ℝ :=
  (1 - a) + a * φ' (scalarInput a c φ x0 p t) * (c + p)

noncomputable def parameterCoefficient (a c : ℝ) (φ φ' : ℝ → ℝ)
    (x0 p : ℝ) (t : ℕ) : ℝ :=
  a * φ' (scalarInput a c φ x0 p t) * scalarState a c φ x0 t p

noncomputable def scalarTangent (a c : ℝ) (φ φ' : ℝ → ℝ)
    (x0 p : ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => stateCoefficient a c φ φ' x0 p t * scalarTangent a c φ φ' x0 p t +
      parameterCoefficient a c φ φ' x0 p t

/-- Only derivatives at the visited inputs before T are required. -/
theorem scalarState_hasDerivAt (a c : ℝ) (φ φ' : ℝ → ℝ) (x0 p : ℝ) (T : ℕ)
    (hφ : ∀ t < T, HasDerivAt φ (φ' (scalarInput a c φ x0 p t))
      (scalarInput a c φ x0 p t)) (t : ℕ) (ht : t ≤ T) :
    HasDerivAt (scalarState a c φ x0 t) (scalarTangent a c φ φ' x0 p t) p := by
  induction t with
  | zero => exact hasDerivAt_const p x0
  | succ t ih =>
      have hd := ih (by omega : t ≤ T)
      have hm := (hd.const_mul c).add ((hasDerivAt_id p).mul hd)
      have hp := (hφ t (by omega)).comp p hm
      have hout := (hd.const_mul (1 - a)).add (hp.const_mul a)
      convert hout using 1
      simp only [scalarState, scalarTangent, stateCoefficient, parameterCoefficient,
        scalarInput, id_eq]
      ring

/-- Includes x_0,...,x_T. Set k T = 0 for a loss omitting the terminal state. -/
noncomputable def scalarLoss (a c : ℝ) (φ : ℝ → ℝ) (x0 : ℝ)
    (k : ℕ → ℝ) (T : ℕ) (p : ℝ) : ℝ :=
  ∑ t ∈ Finset.range (T + 1), k t * scalarState a c φ x0 t p

theorem scalarLoss_hasDerivAt_tangent (a c : ℝ) (φ φ' : ℝ → ℝ)
    (x0 p : ℝ) (k : ℕ → ℝ) (T : ℕ)
    (hφ : ∀ t < T, HasDerivAt φ (φ' (scalarInput a c φ x0 p t))
      (scalarInput a c φ x0 p t)) :
    HasDerivAt (scalarLoss a c φ x0 k T)
      (∑ t ∈ Finset.range (T + 1), k t * scalarTangent a c φ φ' x0 p t) p := by
  apply HasDerivAt.sum
  intro t ht
  exact (scalarState_hasDerivAt a c φ φ' x0 p T hφ t
    (by have := Finset.mem_range.mp ht; omega)).const_mul (k t)

/-- Telescoping identity for an arbitrary scalar tangent and adjoint pair. -/
theorem adjoint_telescope (A b k y g : ℕ → ℝ) (T : ℕ)
    (hy : ∀ t < T, y (t + 1) = A t * y t + b t)
    (hg : ∀ t < T, g t = k t + A t * g (t + 1))
    (n : ℕ) (hn : n ≤ T) :
    (∑ t ∈ Finset.range n, k t * y t) + g n * y n =
      g 0 * y 0 + ∑ t ∈ Finset.range n, b t * g (t + 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
      have hi := ih (by omega : n ≤ T)
      have hnT : n < T := by omega
      have hstep : k n * y n + g (n + 1) * y (n + 1) =
          g n * y n + b n * g (n + 1) := by
        rw [hy n hnT, hg n hnT]
        ring
      rw [Finset.sum_range_succ, Finset.sum_range_succ]
      linarith

theorem adjoint_sum_identity (A b k y g : ℕ → ℝ) (T : ℕ)
    (hy0 : y 0 = 0) (hy : ∀ t < T, y (t + 1) = A t * y t + b t)
    (hg : ∀ t < T, g t = k t + A t * g (t + 1)) (hgT : g T = k T) :
    (∑ t ∈ Finset.range (T + 1), k t * y t) =
      ∑ t ∈ Finset.range T, b t * g (t + 1) := by
  simpa only [Finset.sum_range_succ, hgT, hy0, mul_zero, zero_add] using
    adjoint_telescope A b k y g T hy hg T le_rfl

/-- Reverse recursion, structurally recursive in the remaining transition count. -/
noncomputable def reverseAdjoint (A k : ℕ → ℝ) : ℕ → ℕ → ℝ
  | 0, t => k t
  | n + 1, t => k t + A t * reverseAdjoint A k n (t + 1)

/-- The constructed adjoint is only used at t ≤ T. -/
noncomputable def finiteAdjoint (A k : ℕ → ℝ) (T t : ℕ) : ℝ :=
  reverseAdjoint A k (T - t) t

theorem finiteAdjoint_terminal (A k : ℕ → ℝ) (T : ℕ) :
    finiteAdjoint A k T T = k T := by
  simp [finiteAdjoint, reverseAdjoint]

theorem finiteAdjoint_step (A k : ℕ → ℝ) (T t : ℕ) (ht : t < T) :
    finiteAdjoint A k T t = k t + A t * finiteAdjoint A k T (t + 1) := by
  have hsub : T - t = (T - (t + 1)) + 1 := by omega
  unfold finiteAdjoint
  conv_lhs => rw [hsub, reverseAdjoint]

/-- General finite-horizon BPTT: any reverse recursion satisfying its terminal
condition computes the actual derivative when φ' is the true derivative. -/
theorem scalar_bptt_hasDerivAt (a c : ℝ) (φ φ' : ℝ → ℝ)
    (x0 p : ℝ) (k g : ℕ → ℝ) (T : ℕ)
    (hφ : ∀ t < T, HasDerivAt φ (φ' (scalarInput a c φ x0 p t))
      (scalarInput a c φ x0 p t))
    (hg : ∀ t < T, g t = k t + (1 - a) * g (t + 1) +
      a * φ' (scalarInput a c φ x0 p t) * (c + p) * g (t + 1))
    (hgT : g T = k T) :
    HasDerivAt (scalarLoss a c φ x0 k T)
      (∑ t ∈ Finset.range T,
        a * φ' (scalarInput a c φ x0 p t) * scalarState a c φ x0 t p * g (t + 1)) p := by
  have hsum := adjoint_sum_identity
    (stateCoefficient a c φ φ' x0 p) (parameterCoefficient a c φ φ' x0 p)
    k (scalarTangent a c φ φ' x0 p) g T rfl (fun _ _ => rfl)
    (fun t ht => by rw [hg t ht]; unfold stateCoefficient; ring) hgT
  have hd := scalarLoss_hasDerivAt_tangent a c φ φ' x0 p k T hφ
  rw [hsum] at hd
  exact hd

theorem scalar_bptt_deriv (a c : ℝ) (φ φ' : ℝ → ℝ)
    (x0 p : ℝ) (k g : ℕ → ℝ) (T : ℕ)
    (hφ : ∀ t < T, HasDerivAt φ (φ' (scalarInput a c φ x0 p t))
      (scalarInput a c φ x0 p t))
    (hg : ∀ t < T, g t = k t + (1 - a) * g (t + 1) +
      a * φ' (scalarInput a c φ x0 p t) * (c + p) * g (t + 1))
    (hgT : g T = k T) :
    deriv (scalarLoss a c φ x0 k T) p =
      ∑ t ∈ Finset.range T,
        a * φ' (scalarInput a c φ x0 p t) * scalarState a c φ x0 t p * g (t + 1) :=
  (scalar_bptt_hasDerivAt a c φ φ' x0 p k g T hφ hg hgT).deriv

/-- The constructed reverse pass supplies the recurrence and terminal condition;
only the true-derivative hypotheses remain. This includes T = 0. -/
theorem scalar_bptt_constructed_hasDerivAt (a c : ℝ) (φ φ' : ℝ → ℝ)
    (x0 p : ℝ) (k : ℕ → ℝ) (T : ℕ)
    (hφ : ∀ t < T, HasDerivAt φ (φ' (scalarInput a c φ x0 p t))
      (scalarInput a c φ x0 p t)) :
    HasDerivAt (scalarLoss a c φ x0 k T)
      (∑ t ∈ Finset.range T,
        a * φ' (scalarInput a c φ x0 p t) * scalarState a c φ x0 t p *
          finiteAdjoint (stateCoefficient a c φ φ' x0 p) k T (t + 1)) p := by
  apply scalar_bptt_hasDerivAt a c φ φ' x0 p k _ T hφ
  · intro t ht
    rw [finiteAdjoint_step _ _ T t ht]
    unfold stateCoefficient
    ring
  · exact finiteAdjoint_terminal _ _ T

/-- Identical features imply identical outputs for any fixed decoder. -/
theorem fixed_decoder_equal_features {P F Z : Type*} (features : P → F)
    (D : F → Z) (p q : P) (h : features p = features q) :
    D (features p) = D (features q) := congrArg D h

/-- The exact change in logits for a fixed linear decoder. -/
theorem fixed_linear_decoder_change {F Z : Type*}
    [AddCommGroup F] [Module ℝ F] [AddCommGroup Z] [Module ℝ Z]
    (D : F →ₗ[ℝ] Z) (z₁ z₂ : F) : D z₂ - D z₁ = D (z₂ - z₁) :=
  (map_sub D z₂ z₁).symm

/-- Frozen centering and linear scaling (e.g. inverse standard deviations)
cancel in differences exactly as in the implemented fixed decoder. -/
theorem fixed_normalized_decoder_change {F Z : Type*}
    [AddCommGroup F] [Module ℝ F] [AddCommGroup Z] [Module ℝ Z]
    (D : F →ₗ[ℝ] Z) (S : F →ₗ[ℝ] F) (μ z₁ z₂ : F) :
    D (S (z₂ - μ)) - D (S (z₁ - μ)) = D (S (z₂ - z₁)) := by
  simp only [map_sub]
  abel

end P1HL
