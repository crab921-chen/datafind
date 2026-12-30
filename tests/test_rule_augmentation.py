import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from classification_models import add_sidecar_features
from cluster_association import coverage, select_rules


class RuleAugmentationTests(unittest.TestCase):
    def test_union_coverage_and_redundancy(self):
        metrics = coverage(0b1101, 0b1001, 4)
        self.assertEqual(metrics['covered'], 3)
        self.assertEqual(metrics['frauds'], 2)
        self.assertAlmostEqual(metrics['precision'], 2 / 3)
        rules = pd.DataFrame([
            {'antecedent': 'a=x', 'train_joint_count': 2, 'train_lift': 2,
             'train_confidence': .5, 'train_antecedent_count': 3},
            {'antecedent': 'b=y', 'train_joint_count': 2, 'train_lift': 2,
             'train_confidence': .5, 'train_antecedent_count': 3},
        ])
        selected, decisions = select_rules(rules, [0b0111, 0b0111], 0b0101,
                                           max_rules=2, min_count=1, min_share=.1,
                                           min_lift=1, base_rate=.5)
        self.assertEqual(selected, [0])
        self.assertEqual(decisions.iloc[1]['marginal_train_count'], 0)

    def test_sidecar_alignment_uses_transaction_ids(self):
        rules = pd.DataFrame({'TransactionID': [3, 1, 2], 'rule_hit_count': [2, 0, 1]})
        clusters = pd.DataFrame({'TransactionID': [2, 3, 1], 'split': ['validation', 'test', 'train'],
                                 'cluster': [4, 7, 0]})
        with patch('classification_models.pd.read_csv', side_effect=[rules, clusters]):
            data = pd.DataFrame({'TransactionID': [1, 2, 3]})
            result = add_sidecar_features(data, Path('rules.csv'), Path('clusters.csv'), 1, 2)
            self.assertEqual(result['rule_hit_count'].tolist(), [0, 1, 2])
            self.assertEqual(result['cluster_id'].tolist(), ['cluster_0', 'cluster_4', 'cluster_7'])


if __name__ == '__main__':
    unittest.main()
