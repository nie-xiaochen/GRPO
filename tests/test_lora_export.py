import importlib.util
import unittest
from pathlib import Path
import torch

p = Path(__file__).resolve().parents[1] / 'scripts' / 'export_grpo3b_lora.py'
spec = importlib.util.spec_from_file_location('lora_export', p)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class TestExport(unittest.TestCase):
    def test_extract_and_normalize(self):
        state = {
            'base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight': torch.zeros((4,4)),
            'base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight': torch.ones((2,4)),
            'base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight': torch.ones((4,2)),
        }
        got, targets = mod.normalize_and_extract(state)
        self.assertEqual(targets, ['q_proj'])
        self.assertEqual(len(got), 2)
        self.assertIn('base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight', got)
        self.assertTrue(torch.equal(got['base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight'], torch.ones((2,4))))
    def test_missing_pair_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unpaired'):
            mod.normalize_and_extract({'model.q_proj.lora_A.weight':torch.ones(2,4)})
    def test_missing_keys_rejected(self):
        with self.assertRaisesRegex(ValueError,'No LoRA'):
            mod.normalize_and_extract({'model.q_proj.weight':torch.ones(4,4)})

if __name__=='__main__': unittest.main()
