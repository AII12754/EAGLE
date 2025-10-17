import torch
from .dlp_model import PlannerNetwork, CandidateGenerationModel
import torch.nn.functional as F

def planning_worker(
    activation_queue,
    candidate_queue,
    dlp_model_config,
    vocab_size,
    device,
    max_depth=5,
    num_branches=3
):
    """
    Final corrected implementation of the DLP worker.
    Generates candidate paths by aligning each token with a planning vector.
    """

    # 1. Initialize models
    planner_network = PlannerNetwork(
        d_model=dlp_model_config.d_model,
        nhead=dlp_model_config.nhead,
        num_layers=dlp_model_config.num_layers,
        dim_feedforward=dlp_model_config.dim_feedforward
    ).to(device)

    candidate_generation_model = CandidateGenerationModel(
        d_model=dlp_model_config.d_model,
        nhead=dlp_model_config.nhead,
        num_layers=dlp_model_config.num_layers,
        dim_feedforward=dlp_model_config.dim_feedforward,
        vocab_size=vocab_size
    ).to(device)

    planner_network.eval()
    candidate_generation_model.eval()

    # 2. Main worker loop
    while True:
        data = activation_queue.get()
        if data is None:
            break

        last_hidden_state, last_accepted_token = data
        last_hidden_state = last_hidden_state.to(device)
        last_accepted_token = last_accepted_token.to(device)

        with torch.no_grad():
            # 1. Generate the full planning sequence
            planning_sequence = planner_network(last_hidden_state)

            # 2. Generate candidate branches auto-regressively
            # Each of the `num_branches` is an independent generation sequence

            # Start each branch with the last accepted token
            # Shape: (num_branches, 1)
            current_paths = last_accepted_token.repeat(num_branches, 1)

            # The generation length is limited by max_depth or the planning sequence length
            gen_len = min(max_depth, planning_sequence.shape[1])

            for i in range(gen_len):
                # For the i-th step of generation, we use the i-th planning vector
                # Shape: (1, 1, d_model)
                planning_vector_for_step = planning_sequence[:, i:i+1, :]

                # Broadcast the planning vector to match the number of branches
                # Shape: (num_branches, 1, d_model)
                planning_vectors = planning_vector_for_step.repeat(num_branches, 1, 1)

                # We only need to condition on the *last* token of each path
                # Shape: (num_branches, 1)
                last_tokens = current_paths[:, -1:]

                # Get logits for the next token for each branch
                logits = candidate_generation_model(last_tokens, planning_vectors)

                # We only care about the logits for the single token we passed in
                next_token_logits = logits[:, -1, :]

                # Sample the next token for each branch
                next_tokens = torch.multinomial(F.softmax(next_token_logits, dim=-1), 1)

                # Append the new tokens to their respective paths
                current_paths = torch.cat([current_paths, next_tokens], dim=1)

            # The final generated paths are the tree_choices
            tree_choices = current_paths.tolist()

        candidate_queue.put(tree_choices)

    del planner_network
    del candidate_generation_model
    if 'cuda' in device:
        torch.cuda.empty_cache()