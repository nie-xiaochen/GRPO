import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'scripts/train_3b_grpo_lora.sh'
sys.path.insert(0,str(ROOT/'src'))
import rewards_strict_v3


class GRPO3BTests(unittest.TestCase):
    def test_dry_run_default(self):
        result=subprocess.check_output(['bash',str(SCRIPT),'--dry-run'],text=True)
        for x in ('actor_rollout_ref.model.lora_rank=16',
                  'actor_rollout_ref.rollout.load_format=safetensors',
                  'actor_rollout_ref.actor.fsdp_config.param_offload=True',
                  'actor_rollout_ref.rollout.tensor_model_parallel_size=1',
                  'data.max_response_length=512',
                  'critic.enable=False','trainer.save_freq=-1',
                  'algorithm.adv_estimator=grpo',
                  'data_v3_strict'):
            self.assertIn(x,result)
    def test_dry_run_strict(self):
        result=subprocess.check_output(['bash',str(SCRIPT),'--dry-run','--profile','full'],
                                      text=True,env={**os.environ,'REWARD_MODE':'strict'})
        self.assertIn('rewards_strict_v3.py',result)
        self.assertIn('actor_rollout_ref.rollout.n=4',result)
    def test_strict_reward(self):
        f=rewards_strict_v3.compute_score
        self.assertEqual(f('openai/gsm8k','work\n#### 1,234','1234'),1.0)
        self.assertEqual(f('openai/gsm8k','work\n#### 42\nextra','42'),0.0)
        self.assertEqual(f('openai/gsm8k','#### Calculation:\nanswer 42','42'),0.0)
        self.assertEqual(f('openai/gsm8k','answer is 42','42'),0.0)


if __name__=='__main__': unittest.main()
