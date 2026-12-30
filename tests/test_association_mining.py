import unittest

import numpy as np

from cluster_association import FRAUD_ITEM, apriori, eclat, fraud_rules, pack_mask, rule_metrics


class AssociationMiningTests(unittest.TestCase):
    def test_known_itemsets_and_rule_metrics(self):
        masks = {
            "x=a": pack_mask(np.array([1, 1, 1, 0, 0, 0], dtype=bool)),
            "x=d": pack_mask(np.array([0, 0, 0, 1, 1, 1], dtype=bool)),
            "y=b": pack_mask(np.array([1, 1, 0, 1, 0, 0], dtype=bool)),
            "y=c": pack_mask(np.array([0, 0, 1, 0, 1, 1], dtype=bool)),
            FRAUD_ITEM: pack_mask(np.array([1, 0, 1, 0, 1, 0], dtype=bool)),
        }
        first = apriori(masks, min_count=1, max_len=3)
        second = eclat(masks, min_count=1, max_len=3)
        self.assertEqual(first, second)
        self.assertEqual(first[("x=a",)], 3)
        self.assertEqual(first[("x=a", "y=b")], 2)
        self.assertNotIn(("x=a", "x=d"), first)
        result = rule_metrics(("x=a",), FRAUD_ITEM, masks, 6)
        self.assertEqual(result["antecedent_count"], 3)
        self.assertEqual(result["joint_count"], 2)
        self.assertAlmostEqual(result["confidence"], 2 / 3)
        self.assertAlmostEqual(result["lift"], 4 / 3)
        rules = fraud_rules(masks, 6, min_count=1, min_confidence=0, min_lift=0,
                            min_antecedent_count=1, max_len=3)
        self.assertTrue(any(row["antecedent"] == "x=a" for row in rules))


if __name__ == "__main__":
    unittest.main()
