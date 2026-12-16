import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from decimal import Decimal

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from rewards import extract_answer, extract_strict_answer, compute_score, normalize_number, compute_strict_score
from prepare_gsm8k_strict_v3 import get_gold, to_record, INSTRUCTION, PROMPT_VERSION
from compare_evals import exact_mcnemar_p, compare
from progress import compact
from evaluate import _as_prompt


class RewardTests(unittest.TestCase):
    def test_strict_and_flexible(self):
        self.assertEqual(compute_score('openai/gsm8k','work\n#### 12.00','12'),1.)
        self.assertEqual(extract_strict_answer('reason\n#### 1,234'),Decimal(1234))
        self.assertEqual(compute_strict_score('Therefore answer is 12.','12'),0.)
    def test_conclusion_fallback(self):
        self.assertEqual(compute_score('openai/gsm8k','The answer is 12.','12'),1.)
        self.assertEqual(compute_score('openai/gsm8k','Therefore, I get $108.','108'),1.)
        self.assertEqual(extract_answer('Thus, the result is \\boxed{114}.'),Decimal(114))
        self.assertEqual(extract_answer('So, the total is **$1350**.'),Decimal(1350))
    def test_no_intermediate_credit(self):
        self.assertIsNone(extract_answer('Computed 12 * 3 = 36.'))
        self.assertIsNone(extract_answer('So, 3 + 5 = 8.'))
        self.assertEqual(compute_score('openai/gsm8k','So, it took 79 minutes.','66'),0.)
        self.assertEqual(compute_score('openai/gsm8k','The answer is 11.','12'),0.)
        self.assertIsNone(extract_answer('\\boxed{42} plus an additional 3'))
    def test_safe_parsing(self):
        self.assertIsNone(normalize_number('NaN'))
        self.assertIsNone(extract_answer('#### __import__("os").system("rm -rf /")'))
        self.assertEqual(normalize_number('-1,250.50'),Decimal('-1250.50'))
    def test_dataset(self):
        self.assertEqual(get_gold('calculate #### 1,000'),'1000')
        x=to_record({'question':'How many?','answer':'steps #### 7'},'val',42)
        self.assertEqual(x['reward_model']['ground_truth'],'7')
        self.assertEqual(x['extra_info']['prompt_version'],PROMPT_VERSION)
        self.assertIn(INSTRUCTION,x['prompt'][0]['content'])
        self.assertEqual(x['extra_info']['index'],42)


class CliTests(unittest.TestCase):
    def test_log_compaction(self):
        line='(Worker pid=10) step:1 - critic/loss:8.0 - critic/rewards/mean:0.25 - actor/loss:0.001 - noise/length:999'
        output=compact(line)
        self.assertIn('critic/loss=8.0',output)
        self.assertNotIn('noise',output)
    def test_prompt_conversion(self):
        self.assertEqual(_as_prompt([{'role':'user','content':'hi'}]),[{'role':'user','content':'hi'}])


class DataIntegrationTests(unittest.TestCase):
    def test_fixed_split_and_new_prompt_without_real_parquet_backend(self):
        from unittest.mock import patch as mockpatch
        from prepare_gsm8k_strict_v3 import prepare, PROMPT_VERSION
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            source=base/'raw'; source.mkdir()
            tr=source/'train.jsonl'; te=source/'test.jsonl'
            tr.write_text(''.join(json.dumps({'question':f'Question {i}',
                 'answer':f'solution #### {i}'})+'\n' for i in range(7473)))
            te.write_text(''.join(json.dumps({'question':f'Test question {i}',
                 'answer':f'solution #### {i}'})+'\n' for i in range(1319)))
            # Local environment lacks pyarrow. Mock only disk writer, not data conversion.
            def write_small_stub(df, path, **kwargs):
                Path(path).write_text(str(len(df)))
                if len(df)==500:
                    self.assertTrue(all(PROMPT_VERSION==x['prompt_version'] for x in df['extra_info']))
                    self.assertTrue(all(INSTRUCTION in x[0]['content'] for x in df['prompt']))
            with mockpatch.object(pd.DataFrame,'to_parquet',write_small_stub):
                a=prepare(source,base/'v2',val_size=500,seed=42)
                b=prepare(source,base/'v2again',val_size=500,seed=777,
                          reuse_manifest=base/'v2/split_manifest.json')
            self.assertEqual(a['validation_indices'],b['validation_indices'])
            self.assertEqual(a['train_indices'],b['train_indices'])
            self.assertEqual(len(set(a['validation_indices']).intersection(a['train_indices'])),0)
            self.assertEqual(len((base/'v2/validation.jsonl').read_text().splitlines()),500)


class CompareTests(unittest.TestCase):
    def test_exact_test(self):
        self.assertAlmostEqual(exact_mcnemar_p(3,0),.25)
        with tempfile.TemporaryDirectory() as d:
            b,t=Path(d)/'b.jsonl',Path(d)/'t.jsonl'
            mk=lambda idx,correct: {'index':idx,'question':str(idx),'ground_truth':'42',
                                     'prompt':[{'role':'user','content':'x'}],
                                     'reward_version':'final_answer_v2','max_new_tokens':384,
                                     'correct':correct,'strict_correct':correct}
            b.write_text('\n'.join(json.dumps(mk(i,i==0)) for i in range(3)))
            t.write_text('\n'.join(json.dumps(mk(i,i<2)) for i in range(3)))
            self.assertEqual(compare(b,t)['wrong_to_right'],1)
            self.assertEqual(compare(b,t,'strict_correct')['trained_correct'],2)
            rows=[json.loads(line) for line in t.read_text().splitlines()]
            rows[0]['max_new_tokens']=256
            t.write_text('\n'.join(json.dumps(row) for row in rows))
            with self.assertRaises(ValueError): compare(b,t)

if __name__=='__main__': unittest.main()
