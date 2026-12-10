from neurosymbolic_ocr.decoding.heuristics import (
    build_length_heuristic,
    CharacterLevelGeometricMeanHeuristic,
    GeometricMeanHeuristic,
    GeometricMeanOvershootHeuristic,
    Heuristic,
    StaticNeuralProbabilityHeuristic,
    TokenLengthHeuristic,
)

__all__ = [
    "A_star_decoding",
    "A_star_decoding_VLM",
    "A_star_decoding_with_independence_assumption",
    "CharacterLevelGeometricMeanHeuristic",
    "GeometricMeanHeuristic",
    "GeometricMeanOvershootHeuristic",
    "Heuristic",
    "StaticNeuralProbabilityHeuristic",
    "TokenLengthHeuristic",
    "build_length_heuristic",
    "is_complete_node",
    "is_complete_sequence",
]

_ASTAR_EXPORTS = {
    "A_star_decoding",
    "A_star_decoding_VLM",
    "A_star_decoding_with_independence_assumption",
    "is_complete_node",
    "is_complete_sequence",
}


def __getattr__(name):
    if name in _ASTAR_EXPORTS:
        from neurosymbolic_ocr.decoding import astar

        return getattr(astar, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
