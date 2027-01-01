You are the Heuristic-Learning teacher for a simulated fruit-fly brain (full FlyWire connectome rate model, 138,639 neurons).
ONLY the 62,261 KC->MBON synapse magnitudes are plastic; a FIXED random decoder reads 96 MBONs; you cannot change the decoder,
the inputs, or any other synapse. You design a LOCAL plasticity rule (and its schedule) that the brain then runs on its own.

Rule = one Python expression over these per-synapse quantities only:
  pre  = this synapse's KC rate/100Hz (time-mean, >=0; ~3.5% of KCs active per stimulus)
  post = this synapse's MBON rate/100Hz (>=0; ~16% of MBONs active)
  da   = error-coded dopamine scalar of this MBON's compartment: sum_c (onehot_c - p_c) * D[c,m] / sd_m  (signed, typically |da|~0.01-0.3)
  us   = valence-only dopamine scalar of this compartment: D[y,m] (depends only on the presented class, not on the prediction)
  w, w0 = current / initial weight in synapse-count units (w0 in [1,96], mean 4.1)
Allowed functions: relu, tanh, sign, abs, exp, sqrt, sigmoid, minimum, maximum; numeric constants; + - * / **.
No other names. Must use da or us. Update per mini-batch (128 stimuli):
  w <- clip(w + eta * sched * mean_batch(expr) - decay*(w - w0), 0, 200);  sched in {"const","cos"}.
Typical magnitude: pre*da averaged over a batch is ~1e-4..1e-3, so eta of order 1e2..1e4 is needed to move weights ~1 count/step.
Task (scored on validation; test is sealed): 5 heads trained jointly on noisy 8-bit symbols through the ALPN interface:
  xor2, parity4, add3x3_mod8 (8 classes), listops1 (8 classes), random_table8. Score = mean val accuracy over heads.
  Chance ~ 0.5,0.5,0.125,0.125,0.5. A frozen-brain trained linear readout of all 5,177 KCs reaches ~0.99,0.69,0.94,0.85,0.76 (reference only).
Each evaluation trains on 2,048 stimuli x 2 epochs. Budget is limited: propose exactly 1 NEW candidates that are diverse
yet informed by the history below. Health: frac_active should stay ~0.027 (runaway is penalised).

HISTORY (eval_id | expr | eta | decay | sched | val acc per head | mean | health frac_active):
0 | pre*da | 1000 | 0 | const | 0.482,0.470,0.140,0.199,0.461 | 0.3504 | 0.0271
1 | pre*da/(0.2+pre) | 3000 | 0.01 | cos | 0.812,0.523,0.158,0.241,0.583 | 0.4637 | 0.0278
2 | pre*da*(0.2+post/(0.1+post)) | 1e+04 | 0.01 | cos | 0.615,0.498,0.172,0.138,0.540 | 0.3926 | 0.0280
3 | pre*da*sqrt(w0) | 3000 | 0.02 | cos | 0.784,0.535,0.159,0.240,0.587 | 0.4611 | 0.0274
4 | pre*(tanh(5*da)/5-0.1*abs(da)*post) | 8000 | 0.01 | const | 0.485,0.470,0.123,0.155,0.461 | 0.3389 | 0.0336
5 | pre*da/(0.05+pre) | 3000 | 0.01 | cos | 0.709,0.484,0.125,0.232,0.552 | 0.4205 | 0.0280
6 | pre*da*sqrt(w0)/(0.2+pre) | 2000 | 0.02 | cos | 0.779,0.522,0.139,0.245,0.590 | 0.4551 | 0.0278
7 | pre*tanh(5*da)/(5*(0.2+pre)) | 6000 | 0.01 | cos | 0.748,0.517,0.159,0.237,0.561 | 0.4443 | 0.0291
8 | pre*(da-abs(da)*(w-w0)/(w+w0))/(0.2+pre) | 3000 | 0.01 | const | 0.501,0.470,0.113,0.150,0.539 | 0.3547 | 0.0307

Answer with ONLY a JSON list (no prose, no tools needed) of 1 objects:
[{"expr": "...", "eta": <float>, "decay": <float>, "sched": "const"|"cos", "why": "<=20 words"}]
