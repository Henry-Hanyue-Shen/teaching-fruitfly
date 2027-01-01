[
  {
    "expr": "pre*da/(0.2+pre)",
    "eta": 3000.0,
    "decay": 0.01,
    "sched": "cos",
    "why": "Normalize presynaptic activity to strengthen weak KC contributions while limiting domination by high firing rates."
  },
  {
    "expr": "pre*da*(0.2+post/(0.1+post))",
    "eta": 10000.0,
    "decay": 0.01,
    "sched": "cos",
    "why": "Favor responsive MBONs while retaining updates for silent neurons; test stronger learning than the near-chance baseline."
  },
  {
    "expr": "pre*da*sqrt(w0)",
    "eta": 3000.0,
    "decay": 0.02,
    "sched": "cos",
    "why": "Scale plasticity sublinearly with anatomical synapse strength; stronger restoration limits departure from initial connectivity."
  },
  {
    "expr": "pre*(tanh(5*da)/5-0.1*abs(da)*post)",
    "eta": 8000.0,
    "decay": 0.01,
    "sched": "const",
    "why": "Bound dopamine outliers and add activity-dependent depression to explore sustained stronger updates with local runaway control."
  }
]