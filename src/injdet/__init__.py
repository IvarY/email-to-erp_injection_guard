"""injdet: small local LLMs (via Ollama) as prompt-injection detectors.

The package holds the code the chosen detector needs at run time (config,
Ollama client, answer scoring, the decision rule) plus the shared helpers
the experiment scripts in `experiments/` use (metrics, thresholds, I/O).
"""

__version__ = "0.1.0"
