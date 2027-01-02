# Pre-registration: longer curriculum training (block H8) and trace completion

Written 2027-01-02 05:56 EST, before any run in this workspace.

**Question.** The study's top-ranked next step: does longer training on the diverse curriculum (`dlo`) let the full
brain close the gap to the wiring-free NoBrain control? At 8 epochs the OOD gap is -2.8 pp (dcode) and -4.4 pp (d1code).

**Change.** Epochs 8 -> 32, the cosine schedule stretched to 32 epochs. Everything else is exactly the published 8-epoch
command: eta 32,000 (brain) and 4,000 (NoBrain, linear NoBrain), batch 128, S=100, R=50, fixed decoder, rule pre*da.
No tuning is done; 32 is the only duration run. (32 was picked because NoBrain had been screened there on selection splits.)

**Arms (all reported whatever the outcome)**
- A_full_dlo_e32 s0-2; A_nobrain_dlo_e32 s0-4 (dcode)
- B_full_dlo_e32 s0-3; B_nobrain_dlo_e32 s0-4; B_nblin_dlo_e32 s0-4 (d1code)

**Outcome.** OOD = mean(family, parameter, composition) over the four heads, final weights only. Selection splits are
logged every 4 epochs for description. The sealed splits were already seen once at 8 epochs in the published study; no
choice here depends on them.

**Decision rule, per encoder, with seeds as units (Welch, two-sided, unadjusted)**
- brain - NoBrain at 32 epochs > 0 with p < .05: "brain ahead at 32 epochs".
- otherwise, if the gap at 32 epochs is smaller in size than at 8 epochs and the difference-in-differences
  (brain32 - brain8) - (NoBrain32 - NoBrain8) is > 0 with p < .05 (Welch-Satterthwaite over the four groups): "gap narrowed".
- otherwise: "gap not shown to narrow". A non-significant gap is not called closed or equal.

**Secondary (d1code).** Concavity OOD, brain vs linear NoBrain at 32 epochs; "brain-derived second-order information"
stays not supported unless brain > linear with p < .05. Brain > linear would still not show an advantage of the wiring.

**Trace completion (descriptive, no hypothesis test).** A_full_dlo s2 and A_nobrain_dlo s1-4, traced with the
published 8-epoch arguments and all-split probes, so that the trace covers the same seeds as the published arms
(brain n=3, NoBrain n=5). Measures, fixed from the seed 0-1 pilot: forgetting events per head, relative weight drift and
clamp counts after epoch 0, per-epoch probe accuracy, and concavity on exp and softplus per epoch.
