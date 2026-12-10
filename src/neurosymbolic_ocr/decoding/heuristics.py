class Heuristic:
    def compute(self, proposed_neighbor):
        raise NotImplementedError("Subclasses should implement this method.")


class TokenLengthHeuristic(Heuristic):
    def __init__(self, neural_ocr_token_length):
        self.neural_ocr_token_length = neural_ocr_token_length

    def compute(self, proposed_neighbor):
        # 0.0223 is the negative log of 0.95.
        nb_total_tokens = sum([len(sequence) for sequence in proposed_neighbor.partial_sequences_tokens])
        return max(0, self.neural_ocr_token_length - nb_total_tokens) * 0.0223


class GeometricMeanHeuristic(Heuristic):
    def __init__(self, neural_ocr_token_length):
        self.neural_ocr_token_length = neural_ocr_token_length

    def compute(self, proposed_neighbor):
        nb_total_tokens = sum([len(sequence) for sequence in proposed_neighbor.partial_sequences_tokens])
        return max(0, (self.neural_ocr_token_length - nb_total_tokens) / nb_total_tokens) * proposed_neighbor.g_score


class GeometricMeanOvershootHeuristic(Heuristic):
    def __init__(self, neural_ocr_token_length, overshootfactor=1.1):
        self.neural_ocr_token_length = neural_ocr_token_length
        self.overshootfactor = overshootfactor

    def compute(self, proposed_neighbor):
        nb_total_tokens = sum([len(sequence) for sequence in proposed_neighbor.partial_sequences_tokens])
        if nb_total_tokens <= (self.neural_ocr_token_length * self.overshootfactor):
            return max(0, (self.neural_ocr_token_length - nb_total_tokens) / nb_total_tokens) * proposed_neighbor.g_score
        return (1.05 ** (nb_total_tokens - (self.neural_ocr_token_length * self.overshootfactor))) - 1.05


class CharacterLevelGeometricMeanHeuristic(Heuristic):
    def __init__(self, neural_ocr_character_length):
        self.neural_ocr_character_length = neural_ocr_character_length

    def compute(self, proposed_neighbor):
        prefix_strings = [
            sequence[1:] if sequence[-1] != "</s>" else sequence[1:-1]
            for sequence in proposed_neighbor.partial_sequences_tokens
        ]
        nb_total_characters = sum([len("".join(sequence)) for sequence in prefix_strings])
        return max(0, (self.neural_ocr_character_length - nb_total_characters) / nb_total_characters) * proposed_neighbor.g_score


class StaticNeuralProbabilityHeuristic(Heuristic):
    def __init__(self, neural_ocr_token_neg_log_probs):
        self.neural_ocr_token_neg_log_probs = neural_ocr_token_neg_log_probs

    def compute(self, proposed_neighbor):
        h = 0.0
        for i, partial_sequence_token_ids in enumerate(proposed_neighbor.partial_sequences_token_ids):
            nb_tokens = len(partial_sequence_token_ids)
            h += sum(self.neural_ocr_token_neg_log_probs[i][nb_tokens:])
        return h


def build_length_heuristic(heuristic, neural_token_length):
    if heuristic is None:
        return None
    if isinstance(heuristic, Heuristic):
        return heuristic

    heuristic_name = str(heuristic).replace("_", "").replace("-", "").lower()
    if heuristic_name in {"none", ""}:
        return None
    if heuristic_name == "geometricmean":
        return GeometricMeanHeuristic(neural_token_length)
    if heuristic_name == "geometricmeanovershoot":
        return GeometricMeanOvershootHeuristic(neural_token_length, overshootfactor=1.1)
    if heuristic_name == "tokenlength":
        return TokenLengthHeuristic(neural_token_length)

    raise ValueError(f"Unknown length heuristic: {heuristic}")
