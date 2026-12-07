"""RCA IT-021: capacity (cap{r}) and learning-curve (curve{r}n{m}) diagnostic roles."""
import inspect
import unittest

from wp09 import train

FOLD = dict(train=["A", "B", "C", "D", "E", "F", "G", "H"], test=["X", "Y"],
            inner=[dict(validation=["A", "B"]), dict(validation=["C", "D"]), dict(validation=["E", "F"]),
                   dict(validation=["G", "H"])])


class DiagnosticRoles(unittest.TestCase):
    def test_capacity_trains_on_every_outer_training_tool_and_predicts_nothing(self):
        for r in range(4):
            sp = train.roles_split("nonastreda", 0, FOLD, f"cap{r}")
            self.assertEqual(sp["fit"], sorted(FOLD["train"]))
            self.assertEqual((sp["monitor"], sp["predict"], sp["sealed"]), ([], [], False))
            self.assertFalse(set(sp["fit"]) & set(FOLD["test"]))  # never an outer test tool

    def test_curve_uses_nested_subsets_of_the_inner_fit_tools_and_the_same_validation(self):
        for r in range(4):
            inner = train.roles_split("nonastreda", 0, FOLD, f"inner{r}")
            prev = set()
            for m in (2, 3, 4):
                sp = train.roles_split("nonastreda", 0, FOLD, f"curve{r}n{m}")
                self.assertEqual(len(sp["fit"]), m)
                self.assertTrue(set(sp["fit"]) <= set(inner["fit"]))
                self.assertTrue(prev <= set(sp["fit"]))  # nested in m
                prev = set(sp["fit"])
                self.assertEqual((sp["monitor"], sp["predict"]), (inner["monitor"], inner["predict"]))
                self.assertFalse(set(sp["fit"]) & set(sp["predict"]))
        with self.assertRaises(ValueError):
            train.roles_split("nonastreda", 0, FOLD, "curve0n9")

    def test_overlap_guard_is_unchanged(self):
        src = inspect.getsource(train.fit_and_forecast)
        self.assertIn('if set(fit) & set(sp["predict"]) or set(monitor) & set(sp["predict"]):', src)

    def test_capacity_trains_to_the_ceilings_and_roles_reach_the_cli(self):
        src = inspect.getsource(train._run_locked)
        self.assertIn('if role.startswith("cap")', src)
        self.assertIn('epochs = dict(ceilings or P["phase_ceilings"])', src)
        self.assertEqual(len(train.DIAGNOSTIC_ROLES), 16)
        self.assertFalse(set(train.DIAGNOSTIC_ROLES) & set(train.ROLES))  # registered roles unchanged
        self.assertEqual(train.ROLES, ("inner0", "inner1", "inner2", "inner3", "refit"))
        self.assertIn("choices=ROLES + DIAGNOSTIC_ROLES", inspect.getsource(train))

    def test_diagnostic_roles_never_enter_the_registered_plan(self):
        from wp09 import jobs
        src = inspect.getsource(jobs)
        self.assertIn('roles = ("inner0", "inner1", "inner2", "inner3", "refit")', src)
        for r in train.DIAGNOSTIC_ROLES:
            self.assertNotIn(f'"{r}"', src)


if __name__ == "__main__":
    unittest.main()
