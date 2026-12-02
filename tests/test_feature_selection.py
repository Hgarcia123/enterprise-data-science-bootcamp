"""Tests for src/feature_selection.py (Paulo's section). Run them from the project folder with:

    python -m unittest

or only this file with `python -m tests.test_feature_selection`.
"""

import unittest

import pandas as pd

from src.feature_selection import agreement_rate, chi_square_vs_target


class TestChiSquareVsTarget(unittest.TestCase):
    """Checks on `chi_square_vs_target`, with tables built from handmade counts.

    The table has 40,000 rows (4,400 ones, 11%) and 4 columns:
    - strong: a = 20,000 rows with 1,000 ones (5%), b = 20,000 with 3,400 (17%) -> keep,
      spread 12 pp;
    - tiny: first half 2,100 ones (10.5%), second half 2,300 (11.5%) -> still significant
      with 40,000 rows -> keep, spread 1 pp;
    - flat: every other row of each target value in b, so both levels at 11% -> drop,
      spread 0 pp;
    - with_rare: a / b alternating, plus "c" (100 rows, 0.25%) and "d" (40 rows,
      0.1%), which are pooled.
    """

    def setUp(self):
        n = 40_000
        index = pd.RangeIndex(n, name="encounter_id")
        half = n // 2
        y = [1 if i < 2100 else 0 for i in range(half)] + [1 if i < 2300 else 0 for i in range(half)]
        self.y = pd.Series(y, index=index, name="target")
        ones, zeros = self.y.index[self.y == 1], self.y.index[self.y == 0]
        tiny = ["a"] * half + ["b"] * half
        strong = pd.Series("b", index=index)
        strong.loc[ones[:1000]] = "a"  # 1,000 of the 4,400 ones in a
        strong.loc[zeros[:19_000]] = "a"  # and 19,000 of the 35,600 zeros
        flat = pd.Series("a", index=index)
        flat.loc[ones[::2]] = "b"
        flat.loc[zeros[::2]] = "b"
        with_rare = pd.Series(["a", "b"] * half, index=index)
        with_rare.iloc[:100] = "c"
        with_rare.iloc[100:140] = "d"
        self.X = pd.DataFrame(
            {"strong": strong, "tiny": tiny, "flat": flat, "with_rare": with_rare,
             "patient_nbr": range(n)},
            index=index,
        )
        self.columns = ["strong", "tiny", "flat", "with_rare"]

    def screen(self, **kwargs):
        return chi_square_vs_target(self.X, self.y, self.columns, **kwargs)

    def test_verdicts(self):
        """keep if it passes the Bonferroni cut-off (strong, tiny), drop otherwise (flat)."""
        out = self.screen()
        self.assertEqual(out.loc["strong", "verdict"], "keep")
        self.assertEqual(out.loc["tiny", "verdict"], "keep")
        self.assertEqual(out.loc["flat", "verdict"], "drop")
        self.assertTrue(out.loc["tiny", "bonferroni_pass"])
        self.assertFalse(out.loc["flat", "bonferroni_pass"])
        self.assertEqual(set(out["verdict"]), {"keep", "drop"})

    def test_verdict_follows_cutoff(self):
        """tiny (p about 0.0014) passes 0.05 / 4 but not a stricter alpha of 0.001 / 4."""
        out = self.screen(alpha=0.001)
        self.assertEqual(out.loc["tiny", "verdict"], "drop")
        self.assertEqual(out.loc["strong", "verdict"], "keep")

    def test_cutoff(self):
        """bonferroni_cutoff = alpha / number of columns."""
        out = self.screen(alpha=0.05)
        self.assertTrue((out["bonferroni_cutoff"] == 0.05 / 4).all())
        out = chi_square_vs_target(self.X, self.y, ["strong", "tiny"], alpha=0.1)
        self.assertTrue((out["bonferroni_cutoff"] == 0.1 / 2).all())

    def test_rate_spread(self):
        """Highest minus lowest rate, in percentage points: 12, 1 and 0."""
        out = self.screen()
        self.assertAlmostEqual(out.loc["strong", "rate_spread_pp"], 12.0)
        self.assertAlmostEqual(out.loc["tiny", "rate_spread_pp"], 1.0)
        self.assertAlmostEqual(out.loc["flat", "rate_spread_pp"], 0.0)

    def test_rate_spread_leaves_out_rare_levels(self):
        """c and d (rows 0-139, all ones: rate 100%) are pooled and left out of the spread,
        which uses only a and b."""
        out = self.screen()
        main = self.X["with_rare"].iloc[140:]
        rates = [self.y.iloc[140:][main == lvl].mean() for lvl in ["a", "b"]]
        expected = (max(rates) - min(rates)) * 100
        self.assertLess(expected, 1.0)  # a and b alternate: almost the same rate
        self.assertAlmostEqual(out.loc["with_rare", "rate_spread_pp"], expected)

    def test_tiny_extreme_level_does_not_change_spread(self):
        """Adding a 2-row level with a 100% rate changes the chi-square input but not the spread."""
        x = self.X["strong"].copy()
        x.loc[self.y.index[self.y == 1][:2]] = "tiny_level"  # 2 rows, both ones
        X = self.X.assign(strong=x)
        out = chi_square_vs_target(X, self.y, ["strong"])
        self.assertEqual(out.loc["strong", "levels_pooled"], ["tiny_level"])
        # a: 20,000 rows with 998 ones (the 2 moved rows were ones in a); b unchanged: 3,400 / 20,000
        self.assertAlmostEqual(out.loc["strong", "rate_spread_pp"], (3400 / 20000 - 998 / 19998) * 100)
        self.assertLess(out.loc["strong", "rate_spread_pp"], 13)  # not 100 - 5 = 95

    def test_rare_levels_pooled_and_listed(self):
        """c and d (< 1%) are listed and pooled: 4 levels, dof 2 (a, b, _rare)."""
        out = self.screen()
        self.assertEqual(out.loc["with_rare", "levels"], 4)
        self.assertEqual(out.loc["with_rare", "levels_pooled"], ["c", "d"])
        self.assertEqual(out.loc["with_rare", "dof"], 2)
        self.assertEqual(out.loc["strong", "levels_pooled"], [])
        self.assertTrue(out.loc["with_rare", "reliable"])

    def test_reliable_flag(self):
        """Without pooling, d (40 rows x 11% = 4.4 expected ones) makes the test unreliable."""
        out = self.screen(rare_share=0.0)
        self.assertEqual(out.loc["with_rare", "levels_pooled"], [])
        self.assertEqual(out.loc["with_rare", "dof"], 3)
        self.assertAlmostEqual(out.loc["with_rare", "min_expected"], 40 * 0.11)
        self.assertFalse(out.loc["with_rare", "reliable"])

    def test_columns_and_order(self):
        """One row per column, in the order given, with every output column."""
        out = self.screen()
        self.assertEqual(list(out.index), self.columns)
        self.assertEqual(
            list(out.columns),
            ["levels", "levels_pooled", "chi2", "dof", "p_value", "bonferroni_cutoff",
             "bonferroni_pass", "rate_spread_pp", "min_expected", "reliable", "verdict"],
        )

    def test_non_binary_y_raises(self):
        """y with a value other than 0/1 raises ValueError naming it."""
        y = self.y.copy()
        y.iloc[0] = 2
        with self.assertRaises(ValueError) as ctx:
            chi_square_vs_target(self.X, y, self.columns)
        self.assertIn("2", str(ctx.exception))

    def test_missing_y_raises(self):
        """A missing target value raises ValueError."""
        y = self.y.astype(float)
        y.iloc[0] = float("nan")
        with self.assertRaises(ValueError):
            chi_square_vs_target(self.X, y, self.columns)

    def test_misaligned_raises(self):
        """y with a different index raises ValueError."""
        with self.assertRaises(ValueError):
            chi_square_vs_target(self.X, self.y.iloc[::-1], self.columns)

    def test_inputs_unchanged(self):
        """X and y are not modified (the pooling is for the test only)."""
        X_before, y_before = self.X.copy(), self.y.copy()
        self.screen()
        pd.testing.assert_frame_equal(self.X, X_before)
        pd.testing.assert_series_equal(self.y, y_before)


class TestAgreementRate(unittest.TestCase):
    """Checks on `agreement_rate`, with handmade 0/1 rows."""

    def test_identical(self):
        """Two copies of the same column agree on every row."""
        a = pd.Series([1, 0, 1, 1, 0])
        self.assertEqual(agreement_rate(a, a.copy()), 1.0)

    def test_opposite(self):
        """A column and its negation never agree."""
        a = pd.Series([1, 0, 1, 1, 0])
        self.assertEqual(agreement_rate(a, 1 - a), 0.0)

    def test_partial(self):
        """3 of 4 rows equal -> 0.75; the result is symmetric."""
        a, b = pd.Series([1, 1, 0, 0]), pd.Series([1, 0, 0, 0])
        self.assertEqual(agreement_rate(a, b), 0.75)
        self.assertEqual(agreement_rate(b, a), 0.75)

    def test_bool_input(self):
        """True/False is treated as 1/0 (e.g. n_meds_taken > 0)."""
        a = pd.Series([1, 0, 1])
        self.assertEqual(agreement_rate(a, pd.Series([True, False, False])), 2 / 3)

    def test_non_binary_raises(self):
        """A value other than 0/1 raises ValueError naming it."""
        with self.assertRaises(ValueError) as ctx:
            agreement_rate(pd.Series([1, 0, 3]), pd.Series([1, 0, 1]))
        self.assertIn("3", str(ctx.exception))

    def test_missing_raises(self):
        """A missing value raises ValueError."""
        with self.assertRaises(ValueError):
            agreement_rate(pd.Series([1.0, None]), pd.Series([1, 0]))

    def test_misaligned_raises(self):
        """Different indexes raise ValueError."""
        with self.assertRaises(ValueError):
            agreement_rate(pd.Series([1, 0], index=[1, 2]), pd.Series([1, 0], index=[2, 3]))

    def test_inputs_unchanged(self):
        """a and b are not modified."""
        a, b = pd.Series([1, 0, 1]), pd.Series([True, False, True])
        a0, b0 = a.copy(), b.copy()
        agreement_rate(a, b)
        pd.testing.assert_series_equal(a, a0)
        pd.testing.assert_series_equal(b, b0)


if __name__ == "__main__":
    unittest.main()
