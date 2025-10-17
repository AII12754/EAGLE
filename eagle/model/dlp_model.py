import torch
from torch import nn
import torch.nn.functional as F

class PlannerNetwork(nn.Module):
    """
    A transformer-based model to generate the planning sequence.
    It takes intermediate activations from the target model and generates a planning sequence.
    """
    def __init__(self, d_model, nhead, num_layers, dim_feedforward):
        super().__init__()
        self.d_model = d_model
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, src_activations):
        """
        Forward pass of the PlannerNetwork.

        Args:
            src_activations (torch.Tensor): Intermediate activations from the target model.
                                            Shape: (batch_size, seq_len, d_model)

        Returns:
            torch.Tensor: The planning sequence. Shape: (batch_size, seq_len, d_model)
        """
        planning_sequence = self.transformer_encoder(src_activations)
        planning_sequence = self.output_proj(planning_sequence)
        return planning_sequence

class CandidateGenerationModel(nn.Module):
    """
    A small auto-regressive transformer model to generate a candidate token tree,
    guided by a planning sequence.
    """
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, vocab_size, max_seq_len=64):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

        # Input to the transformer is a concatenation of token embedding and planning vector.
        self.input_proj = nn.Linear(d_model * 2, d_model)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.lm_head = nn.Linear(d_model, vocab_size)
        self.max_seq_len = max_seq_len

    def _generate_causal_mask(self, sz, device):
        mask = (torch.triu(torch.ones(sz, sz, device=device)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, input_ids, planning_vectors):
        """
        Forward pass for generating from a sequence.

        Args:
            input_ids (torch.Tensor): The input token IDs for the sequence. Shape: (batch_size, seq_len)
            planning_vectors (torch.Tensor): The planning vectors for the sequence. Shape: (batch_size, seq_len, d_model)

        Returns:
            torch.Tensor: The logits for the next tokens. Shape: (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = input_ids.shape

        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds model's max sequence length {self.max_seq_len}")

        # 1. Get token embeddings
        token_embeds = self.embedding(input_ids) # (batch_size, seq_len, d_model)

        # 2. Concatenate with planning vectors
        combined_input = torch.cat([token_embeds, planning_vectors], dim=-1) # (batch_size, seq_len, d_model * 2)

        # 3. Project to the model's dimension
        projected_input = self.input_proj(combined_input) # (batch_size, seq_len, d_model)

        # 4. Pass through transformer encoder with a causal mask
        causal_mask = self._generate_causal_mask(seq_len, device=input_ids.device)

        transformer_output = self.transformer_encoder(projected_input, mask=causal_mask) # (batch_size, seq_len, d_model)

        # 5. Get logits
        logits = self.lm_head(transformer_output) # (batch_size, seq_len, vocab_size)

        return logits