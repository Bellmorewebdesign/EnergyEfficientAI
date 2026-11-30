"""Qwen3 quick-vs-thinking experiments (MediPredict-AI v0.3).

Research question: can automatic routing between Qwen3's quick (think=false) and
thinking (think=true) modes reduce GPU energy per answer while preserving
accuracy on medical education questions?

Modules
  prompts    – the one system instruction / user template used everywhere
  questions  – question-file loading, fingerprints, protected hold-out sets
  ollama     – streaming Ollama /api/chat client that never keeps reasoning text
  gpu        – GPU energy (NVML counter, else integrated power samples)
  grading    – answer flags, automatic grading, blind human-grading sheets
  router     – cheap, explainable routing rule + fitting on dev results
  benchmark  – runs conditions (quick / thinking / auto) and writes results
"""
