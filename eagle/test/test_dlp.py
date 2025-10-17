import torch
import unittest
from eagle.model.ea_model import EaModel
import os
import torch.multiprocessing as mp

# Define DLPConfig outside the class so it's reusable
class DLPConfig:
    d_model = 2048
    nhead = 8
    num_layers = 2
    dim_feedforward = 4096
    device = 'cpu'
    max_depth = 4
    num_branches = 2

class TestDLP(unittest.TestCase):

    def setUp(self):
        # Set the multiprocessing start method to 'spawn'
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass # context has already been set

    def test_dlp_generation(self):
        base_model_path = "princeton-nlp/Sheared-Llama-1.3B"
        ea_model_path = "EAGLE-7B-v1/llama-1.3b-EAGLE"

        if not os.path.exists(base_model_path) or not os.path.exists(ea_model_path):
             self.skipTest(f"Model paths not available. Searched for {base_model_path} and {ea_model_path}. Skipping DLP test.")
             return

        dlp_config = DLPConfig()
        # For Sheared-Llama-1.3B, hidden_size is 2048.
        # Ensure the config d_model matches the model's hidden size.
        # This would typically be loaded from the model's config, but we hardcode for the test.
        self.assertEqual(dlp_config.d_model, 2048)

        model = EaModel.from_pretrained(
            base_model_path=base_model_path,
            ea_model_path=ea_model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            dlp_config=dlp_config
        )

        tokenizer = model.get_tokenizer()
        prompt = "Once upon a time,"
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.base_model.device)

        with torch.no_grad():
            output_ids = model.eagenerate(input_ids, max_new_tokens=10)

        self.assertIsNotNone(output_ids)
        self.assertTrue(isinstance(output_ids, torch.Tensor))
        self.assertGreater(output_ids.shape[1], input_ids.shape[1])

        # Ensure the worker is shutdown cleanly
        model.shutdown_dlp_worker()
        self.assertFalse(model.dlp_worker_process.is_alive())


if __name__ == '__main__':
    unittest.main()