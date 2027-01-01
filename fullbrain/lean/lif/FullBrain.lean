import Mathlib

/-!
Small, independent mathematical obligations for a discrete full-brain LIF prototype.
These theorems concern the models defined here, not a verified refinement of the simulator.
-/

namespace FullBrain

/-- A spike at `t` excludes spikes at the next `k` steps `t+1, ..., t+k`. -/
def Refractory (spike : ℕ → Prop) (k : ℕ) : Prop :=
  ∀ t s, spike t → t < s → s ≤ t + k → ¬ spike s

/-- Count spikes in the half-open window `[start, start + T)`. -/
noncomputable def spikeCount (spike : ℕ → Prop) (start T : ℕ) : ℕ := by
  classical
  exact ((Finset.range T).filter (fun n => spike (start + n))).card

/-- Characterize the ceiling using only natural-number division. -/
theorem ceiling_steps_le_iff (T k n : ℕ) :
    (T + k) / (k + 1) ≤ n ↔ T ≤ n * (k + 1) := by
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul (by omega : 0 < k + 1), Nat.succ_mul]
  omega

/-- T1: the integer expression on the right is `ceil (T / (k + 1))`. -/
theorem refractory_rate_bound (spike : ℕ → Prop) (k start T : ℕ)
    (_hk : 1 ≤ k) (href : Refractory spike k) :
    spikeCount spike start T ≤ (T + k) / (k + 1) := by
  classical
  unfold spikeCount
  let S := (Finset.range T).filter (fun n => spike (start + n))
  have hbin : ∀ n ∈ S, n / (k + 1) ∈ Finset.range ((T + k) / (k + 1)) := by
    intro n hn
    have hnT : n < T := (Finset.mem_filter.mp hn).1 |> Finset.mem_range.mp
    have hmul := Nat.div_mul_le_self n (k + 1)
    apply Finset.mem_range.mpr
    apply Nat.lt_of_succ_le
    apply (Nat.le_div_iff_mul_le (by omega : 0 < k + 1)).mpr
    nlinarith
  have hinj : Set.InjOn (fun n => n / (k + 1)) (S : Set ℕ) := by
    intro m hm n hn heq
    have hmsp : spike (start + m) := (Finset.mem_filter.mp hm).2
    have hnsp : spike (start + n) := (Finset.mem_filter.mp hn).2
    have hmdiv := Nat.mod_add_div m (k + 1)
    have hndiv := Nat.mod_add_div n (k + 1)
    have hmr := Nat.mod_lt m (by omega : 0 < k + 1)
    have hnr := Nat.mod_lt n (by omega : 0 < k + 1)
    change m / (k + 1) = n / (k + 1) at heq
    rw [heq] at hmdiv
    rcases lt_trichotomy m n with hlt | heq | hgt
    · exact False.elim (href (start + m) (start + n) hmsp (by omega) (by omega) hnsp)
    · exact heq
    · exact False.elim (href (start + n) (start + m) hnsp (by omega) (by omega) hmsp)
  simpa only [Finset.card_range] using Finset.card_le_card_of_injOn _ hbin hinj



/-- An initially empty ring. At step `t`, write the token `t`, read slot `t % L`,
then clear that slot. `ringState L d s slot w` means token `w` is present at the
START of step `s`. Tokens can stand for arbitrary batches of events. -/
def ringState (L d : ℕ) : ℕ → ℕ → ℕ → Prop
  | 0, _, _ => False
  | t + 1, slot, w =>
      slot ≠ t % L ∧ (ringState L d t slot w ∨ (slot = (t + d) % L ∧ w = t))

/-- The read includes the current write, then clearing is reflected in `ringState`. -/
def delivered (L d s w : ℕ) : Prop :=
  ringState L d s (s % L) w ∨ (s % L = (s + d) % L ∧ w = s)

theorem eq_of_mod_eq_of_close {L x y : ℕ} (hxy : x ≤ y) (hclose : y < x + L)
    (hmod : x % L = y % L) : x = y := by
  have hz := Nat.sub_mod_eq_zero_of_mod_eq hmod.symm
  have hlt : y - x < L := by omega
  rw [Nat.mod_eq_of_lt hlt] at hz
  omega

/-- Every resident token is precisely an earlier write that has not yet become due. -/
theorem ringState_invariant (L d : ℕ) (hd : d < L) (s slot w : ℕ) :
    ringState L d s slot w ↔ w < s ∧ s ≤ w + d ∧ slot = (w + d) % L := by
  induction s with
  | zero => simp [ringState]
  | succ s ih =>
      rw [ringState, ih]
      constructor
      · rintro ⟨hclear, hold | ⟨hslot, hw⟩⟩
        · rcases hold with ⟨hws, hsd, hslot⟩
          have hne : w + d ≠ s := by intro heq; apply hclear; rw [hslot, heq]
          exact ⟨by omega, by omega, hslot⟩
        · subst w
          have hd0 : d ≠ 0 := by intro heq; apply hclear; simpa [heq] using hslot
          exact ⟨by omega, by omega, hslot⟩
      · rintro ⟨hws, hsd, hslot⟩
        have hclear : slot ≠ s % L := by
          intro heq
          have heqmod : s % L = (w + d) % L := heq.symm.trans hslot
          have hwd := eq_of_mod_eq_of_close (by omega : s ≤ w + d)
            (by omega : w + d < s + L) heqmod
          omega
        refine ⟨hclear, ?_⟩
        by_cases hw : w < s
        · exact Or.inl ⟨hw, by omega, hslot⟩
        · have heq : w = s := by omega
          exact Or.inr ⟨by simpa [heq] using hslot, heq⟩

/-- T2: no loss, premature delivery, late delivery, or duplicate delivery of write tokens. -/
theorem delivered_iff_due (L d : ℕ) (hd : d < L) (s w : ℕ) :
    delivered L d s w ↔ w + d = s := by
  unfold delivered
  rw [ringState_invariant L d hd]
  constructor
  · rintro (⟨hws, hsd, hslot⟩ | ⟨hslot, hw⟩)
    · exact (eq_of_mod_eq_of_close hsd (by omega) hslot).symm
    · subst w
      exact (eq_of_mod_eq_of_close (by omega : s ≤ s + d) (by omega) hslot).symm
  · intro heq
    by_cases hw : w < s
    · exact Or.inl ⟨hw, by omega, by rw [heq]⟩
    · have hws : w = s := by omega
      exact Or.inr ⟨by simpa only [hws] using congrArg (fun n => n % L) heq.symm, hws⟩

/-- Natural subtraction must be guarded at start-up: there are no writes at negative times. -/
theorem delivered_iff_write_time (L d : ℕ) (hd : d < L) (s w : ℕ) :
    delivered L d s w ↔ d ≤ s ∧ w = s - d := by
  rw [delivered_iff_due L d hd]
  omega

/-- The set of write times whose event batches appear in this read. -/
noncomputable def readTokens (L d s : ℕ) : Finset ℕ := by
  classical
  exact (Finset.range (s + 1)).filter (delivered L d s)

theorem readTokens_correct (L d : ℕ) (hd : d < L) (s : ℕ) :
    readTokens L d s = if d ≤ s then {s - d} else ∅ := by
  classical
  ext w
  simp only [readTokens, Finset.mem_filter, Finset.mem_range,
    delivered_iff_write_time L d hd]
  split_ifs with hds
  · simp only [Finset.mem_singleton]
    constructor
    · exact fun h => h.2.2
    · intro heq; exact ⟨by omega, hds, heq⟩
  · simp [hds]

/-- Event payloads may be counts, real/vector weights, or any additive commutative monoid. -/
noncomputable def readPayload {A : Type*} [AddCommMonoid A]
    (input : ℕ → A) (L d s : ℕ) : A := ∑ w ∈ readTokens L d s, input w

theorem readPayload_correct {A : Type*} [AddCommMonoid A] (input : ℕ → A)
    (L d : ℕ) (hd : d < L) (s : ℕ) :
    readPayload input L d s = if d ≤ s then input (s - d) else 0 := by
  classical
  unfold readPayload
  rw [readTokens_correct L d hd]
  split_ifs <;> simp

/-- Requested 18-slot specialization, including wrap-around and start-up. -/
theorem ring18_correct {A : Type*} [AddCommMonoid A] (input : ℕ → A)
    (d : ℕ) (hd : d < 18) (s : ℕ) :
    readPayload input 18 d s = if d ≤ s then input (s - d) else 0 :=
  readPayload_correct input 18 d hd s


/-- Alternative schedule used for a full-ring delay: read and clear first, then write.
A write to the just-cleared slot survives until the next revolution. -/
def ringReadFirst (L d : ℕ) : ℕ → ℕ → ℕ → Prop
  | 0, _, _ => False
  | t + 1, slot, w =>
      (slot ≠ t % L ∧ ringReadFirst L d t slot w) ∨ (slot = (t + d) % L ∧ w = t)

/-- Read-first storage is correct for `0 < d ≤ L`, including `d = L`. -/
theorem ringReadFirst_invariant (L d : ℕ) (hd0 : 0 < d) (hdL : d ≤ L)
    (s slot w : ℕ) :
    ringReadFirst L d s slot w ↔ w < s ∧ s ≤ w + d ∧ slot = (w + d) % L := by
  induction s with
  | zero => simp [ringReadFirst]
  | succ s ih =>
      rw [ringReadFirst, ih]
      constructor
      · rintro (⟨hclear, hws, hsd, hslot⟩ | ⟨hslot, hw⟩)
        · have hne : w + d ≠ s := by intro heq; apply hclear; rw [hslot, heq]
          exact ⟨by omega, by omega, hslot⟩
        · subst w
          exact ⟨by omega, by omega, hslot⟩
      · rintro ⟨hws, hsd, hslot⟩
        by_cases hw : w < s
        · have hclear : slot ≠ s % L := by
            intro heq
            have heqmod : s % L = (w + d) % L := heq.symm.trans hslot
            have hwd := eq_of_mod_eq_of_close (by omega : s ≤ w + d)
              (by omega : w + d < s + L) heqmod
            omega
          exact Or.inl ⟨hclear, hw, by omega, hslot⟩
        · have heq : w = s := by omega
          exact Or.inr ⟨by simpa [heq] using hslot, heq⟩

theorem readFirst_delivered_iff_due (L d : ℕ) (hd0 : 0 < d) (hdL : d ≤ L)
    (s w : ℕ) :
    ringReadFirst L d s (s % L) w ↔ w + d = s := by
  rw [ringReadFirst_invariant L d hd0 hdL]
  constructor
  · rintro ⟨hws, hsd, hslot⟩
    exact (eq_of_mod_eq_of_close hsd (by omega) hslot).symm
  · intro heq
    exact ⟨by omega, by omega, by rw [heq]⟩

noncomputable def readFirstTokens (L d s : ℕ) : Finset ℕ := by
  classical
  exact (Finset.range (s + 1)).filter (ringReadFirst L d s (s % L))

theorem readFirstTokens_correct (L d : ℕ) (hd0 : 0 < d) (hdL : d ≤ L) (s : ℕ) :
    readFirstTokens L d s = if d ≤ s then {s - d} else ∅ := by
  classical
  ext w
  simp only [readFirstTokens, Finset.mem_filter, Finset.mem_range,
    readFirst_delivered_iff_due L d hd0 hdL]
  split_ifs with hds
  · simp only [Finset.mem_singleton]
    omega
  · simp only [Finset.not_mem_empty, iff_false, not_and]
    omega

noncomputable def readFirstPayload {A : Type*} [AddCommMonoid A]
    (input : ℕ → A) (L d s : ℕ) : A := ∑ w ∈ readFirstTokens L d s, input w

theorem readFirstPayload_correct {A : Type*} [AddCommMonoid A] (input : ℕ → A)
    (L d : ℕ) (hd0 : 0 < d) (hdL : d ≤ L) (s : ℕ) :
    readFirstPayload input L d s = if d ≤ s then input (s - d) else 0 := by
  classical
  unfold readFirstPayload
  rw [readFirstTokens_correct L d hd0 hdL]
  split_ifs <;> simp

/-- Full 1.8 ms delay with 0.1 ms steps in 18 slots, under the read-first schedule. -/
theorem ring18_full_delay_correct {A : Type*} [AddCommMonoid A]
    (input : ℕ → A) (s : ℕ) :
    readFirstPayload input 18 18 s = if 18 ≤ s then input (s - 18) else 0 :=
  readFirstPayload_correct input 18 18 (by norm_num) (by norm_num) s

/-- Write-first specialization matching an 18-step delay in 19 allocated slots. -/
theorem ring19_delay18_correct {A : Type*} [AddCommMonoid A]
    (input : ℕ → A) (s : ℕ) :
    readPayload input 19 18 s = if 18 ≤ s then input (s - 18) else 0 :=
  readPayload_correct input 19 18 (by norm_num) s


noncomputable section

def decay (tau t : ℝ) : ℝ := Real.exp (-t / tau)

def synapticCurrent (gInit ts t : ℝ) : ℝ := gInit * decay ts t

def membraneVoltage (vRest vInit gInit tm ts t : ℝ) : ℝ :=
  vRest + (vInit - vRest) * decay tm t +
    (gInit * ts / (tm - ts)) * (decay tm t - decay ts t)

theorem decay_hasDerivAt (tau t : ℝ) :
    HasDerivAt (decay tau) (-decay tau t / tau) t := by
  convert (((hasDerivAt_id t).neg.div_const tau).exp) using 1
  dsimp [decay]
  ring

theorem synapticCurrent_hasDerivAt (gInit ts t : ℝ) :
    HasDerivAt (synapticCurrent gInit ts) (-synapticCurrent gInit ts t / ts) t := by
  convert (decay_hasDerivAt ts t).const_mul gInit using 1
  dsimp [synapticCurrent]
  ring

theorem membraneVoltage_hasDerivAt (vRest vInit gInit tm ts t : ℝ)
    (htm : 0 < tm) (hts : 0 < ts) (hneq : tm ≠ ts) :
    HasDerivAt (membraneVoltage vRest vInit gInit tm ts)
      ((vRest - membraneVoltage vRest vInit gInit tm ts t + synapticCurrent gInit ts t) / tm) t := by
  have hd := ((hasDerivAt_const t vRest).add
    ((decay_hasDerivAt tm t).const_mul (vInit - vRest))).add
    (((decay_hasDerivAt tm t).sub (decay_hasDerivAt ts t)).const_mul
      (gInit * ts / (tm - ts)))
  convert hd using 1
  dsimp [membraneVoltage, synapticCurrent]
  have hm : tm ≠ 0 := ne_of_gt htm
  have hs : ts ≠ 0 := ne_of_gt hts
  have hdiff : tm - ts ≠ 0 := sub_ne_zero.mpr hneq
  field_simp
  ring

theorem lif_initial_values (vRest vInit gInit tm ts : ℝ) :
    membraneVoltage vRest vInit gInit tm ts 0 = vInit ∧
    synapticCurrent gInit ts 0 = gInit := by
  simp [membraneVoltage, synapticCurrent, decay]


/-- Combined T3 statement: the closed form has the specified initial values and
satisfies both differential equations at every real time. -/
theorem lif_closed_form_solves_ivp (vRest vInit gInit tm ts : ℝ)
    (htm : 0 < tm) (hts : 0 < ts) (hneq : tm ≠ ts) :
    membraneVoltage vRest vInit gInit tm ts 0 = vInit ∧
    synapticCurrent gInit ts 0 = gInit ∧
    ∀ t : ℝ,
      HasDerivAt (membraneVoltage vRest vInit gInit tm ts)
        ((vRest - membraneVoltage vRest vInit gInit tm ts t +
          synapticCurrent gInit ts t) / tm) t ∧
      HasDerivAt (synapticCurrent gInit ts) (-synapticCurrent gInit ts t / ts) t := by
  obtain ⟨hv, hg⟩ := lif_initial_values vRest vInit gInit tm ts
  exact ⟨hv, hg, fun t => ⟨membraneVoltage_hasDerivAt vRest vInit gInit tm ts t htm hts hneq,
    synapticCurrent_hasDerivAt gInit ts t⟩⟩

theorem decay_add (tau t h : ℝ) : decay tau (t + h) = decay tau t * decay tau h := by
  simp [decay, neg_add, add_div, Real.exp_add, mul_comm]

/-- Restarting the same formula at the current state agrees with one longer step. -/
theorem lif_flow_restart (vRest vInit gInit tm ts t h : ℝ) :
    membraneVoltage vRest
      (membraneVoltage vRest vInit gInit tm ts t)
      (synapticCurrent gInit ts t) tm ts h =
      membraneVoltage vRest vInit gInit tm ts (t + h) ∧
    synapticCurrent (synapticCurrent gInit ts t) ts h = synapticCurrent gInit ts (t + h) := by
  constructor <;> simp only [membraneVoltage, synapticCurrent, decay_add] <;> ring

end

/-- T4: a scalar magnitude recurrence with bounded additive disturbance stays in this ball. -/
theorem bounded_recurrence (x : ℕ → ℝ) (a U : ℝ)
    (ha0 : 0 ≤ a) (ha1 : a < 1) (_hU : 0 ≤ U)
    (hstep : ∀ t, |x (t + 1)| ≤ a * |x t| + U) :
    ∀ t, |x t| ≤ max |x 0| (U / (1 - a)) := by
  let M := max |x 0| (U / (1 - a))
  have hden : 0 < 1 - a := by linarith
  have hUM : U ≤ M * (1 - a) := by
    apply (div_le_iff₀ hden).mp
    exact le_max_right _ _
  intro t
  induction t with
  | zero => exact le_max_left _ _
  | succ t ih =>
      have hmul := mul_le_mul_of_nonneg_left ih ha0
      have hs := hstep t
      change |x (t + 1)| ≤ M
      nlinarith

/-- A bounded input to the affine recurrence supplies the hypothesis of T4. -/
theorem bounded_driven_recurrence (x u : ℕ → ℝ) (a U : ℝ)
    (ha0 : 0 ≤ a) (ha1 : a < 1) (hU : 0 ≤ U)
    (hinput : ∀ t, |u t| ≤ U)
    (hupdate : ∀ t, x (t + 1) = a * x t + u t) :
    ∀ t, |x t| ≤ max |x 0| (U / (1 - a)) := by
  apply bounded_recurrence x a U ha0 ha1 hU
  intro t
  rw [hupdate t]
  calc
    |a * x t + u t| ≤ |a * x t| + |u t| := abs_add _ _
    _ ≤ a * |x t| + U := by rw [abs_mul, abs_of_nonneg ha0]; exact add_le_add_left (hinput t) _

end FullBrain
