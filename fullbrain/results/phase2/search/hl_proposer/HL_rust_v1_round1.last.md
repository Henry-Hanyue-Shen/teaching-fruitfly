[
  {
    "expr": "pre*da/(0.05+pre)",
    "eta": 3000.0,
    "decay": 0.01,
    "sched": "cos",
    "why": "Tests stronger presynaptic normalization, extending the best observed rule toward equal influence among active KCs."
  },
  {
    "expr": "pre*da*sqrt(w0)/(0.2+pre)",
    "eta": 2000.0,
    "decay": 0.02,
    "sched": "cos",
    "why": "Combines the two strongest observed mechanisms, with reduced learning rate to compensate for structural scaling."
  },
  {
    "expr": "pre*tanh(5*da)/(5*(0.2+pre))",
    "eta": 6000.0,
    "decay": 0.01,
    "sched": "cos",
    "why": "Tests stronger normalized learning while compressing large dopamine errors and retaining cosine annealing."
  },
  {
    "expr": "pre*(da-abs(da)*(w-w0)/(w+w0))/(0.2+pre)",
    "eta": 3000.0,
    "decay": 0.01,
    "sched": "const",
    "why": "Adds weight-dependent negative feedback around initial strengths; tests sustained learning without cosine annealing."
  }
]