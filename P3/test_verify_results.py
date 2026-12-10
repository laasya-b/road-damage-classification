"""Check the audit accepts real evidence and rejects corrupted evidence."""
import shutil
import tempfile
from pathlib import Path
import unittest

import pandas as pd

from verify_results import ROOT, verify


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / 'P1').mkdir()
        (self.root / 'P2').mkdir()
        shutil.copyfile(ROOT / 'P1/splits.csv', self.root / 'P1/splits.csv')
        shutil.copyfile(ROOT / 'P2/train_baseline.py', self.root / 'P2/train_baseline.py')
        shutil.copytree(ROOT / 'P3/results', self.root / 'P3/results')

    def test_committed_evidence_passes(self):
        result = verify(self.root)
        self.assertEqual(result['dev_rows_checked'], 5161)
        self.assertFalse(result['training_performed'])

    def test_changed_logit_is_rejected(self):
        path = self.root / 'P3/results/selected_dev_logits.csv'
        data = pd.read_csv(path)
        data.loc[0, 'logit_D00'] = 999
        data.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'argmax'):
            verify(self.root)

    def test_missing_pair_is_rejected(self):
        path = self.root / 'P3/results/comparison.csv'
        pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            verify(self.root)

    def test_wrong_transition_is_rejected(self):
        path = self.root / 'P3/results/paired_dev_predictions.csv'
        data = pd.read_csv(path)
        data.loc[0, 'status'] = 'regressed'
        data.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'statuses'):
            verify(self.root)


if __name__ == '__main__':
    unittest.main()
