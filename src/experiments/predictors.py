"""Import alias for bundled joblib files created with the original module path.

AI assistance attribution: OpenAI Codex consolidated these adapters.
"""

from src.services.adapters import LexicalURLPredictor, NeuralURLPredictor

__all__ = ["LexicalURLPredictor", "NeuralURLPredictor"]
