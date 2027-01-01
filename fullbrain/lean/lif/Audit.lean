import FullBrain

-- Print dependencies of every named theorem so the recorded build discloses axioms.
#print axioms FullBrain.ceiling_steps_le_iff
#print axioms FullBrain.refractory_rate_bound
#print axioms FullBrain.eq_of_mod_eq_of_close
#print axioms FullBrain.ringState_invariant
#print axioms FullBrain.delivered_iff_due
#print axioms FullBrain.delivered_iff_write_time
#print axioms FullBrain.readTokens_correct
#print axioms FullBrain.readPayload_correct
#print axioms FullBrain.ring18_correct
#print axioms FullBrain.ringReadFirst_invariant
#print axioms FullBrain.readFirst_delivered_iff_due
#print axioms FullBrain.readFirstTokens_correct
#print axioms FullBrain.readFirstPayload_correct
#print axioms FullBrain.ring18_full_delay_correct
#print axioms FullBrain.ring19_delay18_correct
#print axioms FullBrain.decay_hasDerivAt
#print axioms FullBrain.synapticCurrent_hasDerivAt
#print axioms FullBrain.membraneVoltage_hasDerivAt
#print axioms FullBrain.lif_initial_values
#print axioms FullBrain.lif_closed_form_solves_ivp
#print axioms FullBrain.decay_add
#print axioms FullBrain.lif_flow_restart
#print axioms FullBrain.bounded_recurrence
#print axioms FullBrain.bounded_driven_recurrence

-- Small boundary checks complement (and do not replace) the universally quantified proofs.
example : (0 + 21) / (21 + 1) = (0 : ℕ) := by norm_num
example : (1 + 21) / (21 + 1) = (1 : ℕ) := by norm_num
example : (10000 + 21) / (21 + 1) = (455 : ℕ) := by norm_num
example : FullBrain.readPayload (fun t => t + 1) 19 18 17 = 0 := by
  rw [FullBrain.ring19_delay18_correct]; norm_num
example : FullBrain.readPayload (fun t => t + 1) 19 18 18 = 1 := by
  rw [FullBrain.ring19_delay18_correct]; norm_num
example : FullBrain.readFirstPayload (fun t => t + 1) 18 18 54 = 37 := by
  rw [FullBrain.ring18_full_delay_correct]; norm_num
