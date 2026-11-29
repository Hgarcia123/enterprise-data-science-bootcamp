"""Tests for src/feature_selection.py (Paulo's section). Run them from the project folder with:

    python -m unittest

or only this file with `python -m tests.test_feature_selection`.
"""

import unittest

import pandas as pd

from src.feature_selection import chi_square_vs_target, cramers_v, cramers_v_matrix


def rows_from_counts(counts, name):
    """Build (x, y) from {(level, y_value): number of rows}, in a fixed order."""
    xs, ys = [], []
    for (level, target), n in counts.items():
        xs += [level] * n
        ys += [target] * n
    index = pd.RangeIndex(len(xs), name="encounter_id")
    return pd.Series(xs, index=index, name=name), pd.Series(ys, index=index, name="target")


class TestCramersV(unittest.TestCase):
    """Checks on `cramers_v`."""

    def test_perfect_association(self):
        """x fully determines y -> V = 1."""
        x = pd.Series(["a", "a", "b", "b", "a", "b"])
        y = pd.Series([1, 1, 0, 0, 1, 0])
        self.assertAlmostEqual(cramers_v(x, y), 1.0)

    def test_perfect_association_three_levels(self):
        """3 x 3 one-to-one mapping -> V = 1."""
        x = pd.Series(list("abcabcabc"))
        y = pd.Series(list("xyzxyzxyz"))
        self.assertAlmostEqual(cramers_v(x, y), 1.0)

    def test_independence(self):
        """Same target rate in every level -> V = 0."""
        x, y = rows_from_counts({("a", 0): 90, ("a", 1): 10, ("b", 0): 90, ("b", 1): 10}, "x")
        self.assertAlmostEqual(cramers_v(x, y), 0.0)

    def test_close_to_zero(self):
        """Slightly different rates -> small V (0.010 by hand: chi2 = 0.4, n = 4,000)."""
        x, y = rows_from_counts(
            {("a", 0): 1800, ("a", 1): 200, ("b", 0): 1790, ("b", 1): 210}, "x"
        )
        self.assertLess(cramers_v(x, y), 0.02)
        self.assertGreater(cramers_v(x, y), 0.0)

    def test_single_level(self):
        """A constant variable has no measurable association -> 0."""
        self.assertEqual(cramers_v(pd.Series(["a"] * 4), pd.Series([0, 1, 0, 1])), 0.0)


class TestChiSquareVsTarget(unittest.TestCase):
    """Checks on `chi_square_vs_target`, with tables built from handmade counts.

    The table has 40,000 rows (4,400 ones, 11%) and 4 columns:
    - strong: a = 20,000 rows with 1,000 ones (5%), b = 20,000 with 3,400 (17%) -> keep;
    - tiny: first half 2,100 ones (10.5%), second half 2,300 (11.5%) -> significant
      with 40,000 rows, but V about 0.016 -> review;
    - flat: every other row of each target value in b, so both levels at 11% -> drop;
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

    def test_three_verdicts(self):
        """keep (strong), review (tiny), drop (flat)."""
        out = self.screen()
        self.assertEqual(out.loc["strong", "verdict"], "keep")
        self.assertEqual(out.loc["tiny", "verdict"], "review")
        self.assertEqual(out.loc["flat", "verdict"], "drop")
        self.assertTrue(out.loc["tiny", "bonferroni_pass"])
        self.assertLess(out.loc["tiny", "cramers_v"], 0.02)
        self.assertGreaterEqual(out.loc["strong", "cramers_v"], 0.02)
        self.assertFalse(out.loc["flat", "bonferroni_pass"])

    def test_cutoff(self):
        """bonferroni_cutoff = alpha / number of columns."""
        out = self.screen(alpha=0.05)
        self.assertTrue((out["bonferroni_cutoff"] == 0.05 / 4).all())
        out = chi_square_vs_target(self.X, self.y, ["strong", "tiny"], alpha=0.1)
        self.assertTrue((out["bonferroni_cutoff"] == 0.1 / 2).all())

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
             "bonferroni_pass", "cramers_v", "min_expected", "reliable", "verdict"],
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


class TestCramersVMatrix(unittest.TestCase):
    """Checks on `cramers_v_matrix`, with 200 handmade rows."""

    def setUp(self):
        """Columns: a (3 levels), a_copy (same as a, renamed levels), b (independent of a),
        c (4 levels, one of them with 1 row, which is pooled)."""
        a = ["x", "y", "z", "x"] * 50
        b = ["p"] * 4 * 25 + ["q"] * 4 * 25  # 100 p then 100 q: same mix of a in each
        c = ["k", "l", "m", "k"] * 50
        c[0] = "rare"
        self.X = pd.DataFrame(
            {"a": a, "a_copy": [{"x": 1, "y": 2, "z": 3}[v] for v in a], "b": b, "c": c}
        )
        self.cols = ["a", "a_copy", "b", "c"]

    def test_symmetric_diagonal_range(self):
        """Square, symmetric, 1 on the diagonal, every value in [0, 1]."""
        m = cramers_v_matrix(self.X, self.cols)
        self.assertEqual(list(m.index), self.cols)
        self.assertEqual(list(m.columns), self.cols)
        pd.testing.assert_frame_equal(m, m.T)
        for col in self.cols:
            self.assertEqual(m.loc[col, col], 1.0)
        self.assertTrue(((m >= 0) & (m <= 1 + 1e-12)).all().all())

    def test_duplicated_column_gives_one(self):
        """A column and a relabelled copy of it -> V = 1."""
        m = cramers_v_matrix(self.X, self.cols)
        self.assertAlmostEqual(m.loc["a", "a_copy"], 1.0)

    def test_independent_columns(self):
        """a and b are independent by construction -> V = 0."""
        m = cramers_v_matrix(self.X, self.cols)
        self.assertAlmostEqual(m.loc["a", "b"], 0.0)

    def test_pooling_same_as_screening(self):
        """The 1-row level of c is pooled into _rare, as in chi_square_vs_target."""
        m = cramers_v_matrix(self.X, self.cols)
        pooled_c = self.X["c"].where(self.X["c"] != "rare", "_rare")
        self.assertAlmostEqual(m.loc["a", "c"], cramers_v(self.X["a"].astype(str), pooled_c))
        unpooled = cramers_v_matrix(self.X, self.cols, rare_share=0.0)
        self.assertAlmostEqual(unpooled.loc["a", "c"], cramers_v(self.X["a"].astype(str), self.X["c"]))

    def test_input_unchanged(self):
        """X is not modified."""
        before = self.X.copy()
        cramers_v_matrix(self.X, self.cols)
        pd.testing.assert_frame_equal(self.X, before)


if __name__ == "__main__":
    unittest.main()
