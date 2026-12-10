class Node:
    def __init__(self, partial_sequences_token_ids, partial_sequences_tokens, g_score=0, h_score=0, next_token_predictions=None):
        """
        Initialize a node representing one or more partial decoded token sequences.

        Args:
            partial_sequences_token_ids (list): A list of lists of token IDs.
            partial_sequences_tokens (list): A list of lists of token strings.
            g_score (float): Cost from the start node to this node.
            h_score (float): Estimated cost from this node to a goal node.
        """
        self.partial_sequences_token_ids = partial_sequences_token_ids
        self.partial_sequences_tokens = partial_sequences_tokens
        self.nb_of_images = len(partial_sequences_token_ids)
        self.g_score = g_score
        self.h_score = h_score
        self.f_score = g_score + h_score
        self.key = tuple(tuple(seq) for seq in partial_sequences_token_ids)
        if next_token_predictions is None:
            self.next_token_predictions = {i: None for i in range(self.nb_of_images)}
        else:
            self.next_token_predictions = next_token_predictions

    def __lt__(self, other):
        return self.f_score < other.f_score

    def __repr__(self):
        return (
            f"Node(partial_sequences_token_ids={self.partial_sequences_token_ids}, "
            f"\n     partial_sequences_tokens={self.partial_sequences_tokens}, "
            f"\n     g_score={self.g_score}, h_score={self.h_score}, f_score={self.f_score})"
        )
