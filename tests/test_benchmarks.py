"""Tests for FormulaBench datasets."""

import pytest
from pathlib import Path

np = pytest.importorskip("numpy")

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


@pytest.mark.skipif(
    not (DATA_DIR / "LiquidFormulationsDataset_2023.json").exists(),
    reason="Shampoo dataset not downloaded"
)
class TestShampooStability:

    def test_loads(self):
        from openmix.benchmarks import ShampooStability
        ds = ShampooStability()
        assert len(ds) == 812
        assert ds.n_stable == 294
        assert ds.n_unstable == 518

    def test_split(self):
        from openmix.benchmarks import ShampooStability
        ds = ShampooStability()
        train, val, test = ds.split_random()
        assert len(train) + len(val) + len(test) == len(ds)

    def test_to_formula(self):
        from openmix.benchmarks import ShampooStability
        ds = ShampooStability()
        formula = ds[0].to_formula()
        assert formula.total_percentage > 99
        assert len(formula.ingredients) >= 2

    def test_to_arrays(self):
        from openmix.benchmarks import ShampooStability
        ds = ShampooStability()
        X, y = ds.to_arrays()
        assert X.shape == (812, 18)
        assert y.shape == (812,)


@pytest.mark.skipif(
    not (DATA_DIR / "chemixhub_medicine_formulations.csv").exists(),
    reason="Pharma dataset not downloaded"
)
class TestPharmaSolubility:

    def test_loads(self):
        from openmix.benchmarks import PharmaSolubility
        ds = PharmaSolubility()
        assert len(ds) == 251

    def test_solubility_range(self):
        from openmix.benchmarks import PharmaSolubility
        ds = PharmaSolubility()
        sols = ds.solubilities
        assert min(sols) > 0
        assert max(sols) < 20

    def test_split(self):
        from openmix.benchmarks import PharmaSolubility
        ds = PharmaSolubility()
        train, val, test = ds.split_random()
        assert len(train) + len(val) + len(test) == len(ds)

    def test_to_formula(self):
        from openmix.benchmarks import PharmaSolubility
        ds = PharmaSolubility()
        formula = ds[0].to_formula()
        assert len(formula.ingredients) >= 2

    def test_to_arrays(self):
        from openmix.benchmarks import PharmaSolubility
        ds = PharmaSolubility()
        X, y = ds.to_arrays()
        assert X.shape == (251, 6)
        assert y.shape == (251,)


@pytest.mark.skipif(
    not (DATA_DIR / "DEL.csv").exists(),
    reason="Drug-excipient dataset not downloaded"
)
class TestDrugExcipientCompatibility:

    def test_loads(self):
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        assert len(ds) > 4000
        assert ds.n_compatible > ds.n_incompatible

    def test_class_balance(self):
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        assert ds.n_compatible + ds.n_incompatible == len(ds)
        # Expect ~83% compatible
        ratio = ds.n_compatible / len(ds)
        assert 0.7 < ratio < 0.95

    def test_unique_compounds(self):
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        assert ds.unique_drugs > 100
        assert ds.unique_excipients > 100

    def test_split_random(self):
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        train, val, test = ds.split_random()
        assert len(train) + len(val) + len(test) == len(ds)
        # Check stratification preserved
        assert any(r.compatible for r in test)
        assert any(not r.compatible for r in test)

    def test_split_leave_drugs_out(self):
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        train, test = ds.split_leave_drugs_out()
        assert len(train) + len(test) == len(ds)
        # Verify no drug overlap
        train_drugs = set(r.drug_cid for r in train)
        test_drugs = set(r.drug_cid for r in test)
        assert train_drugs.isdisjoint(test_drugs)

    def test_to_arrays(self):
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        X, y = ds.to_arrays()
        assert X.shape == (len(ds), 1762)
        assert y.shape == (len(ds),)
        # Fingerprint bits should be 0 or 1
        assert set(np.unique(X).astype(int)).issubset({0, 1})

    def test_to_fingerprint_arrays(self):
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        X_drug, X_exc, y = ds.to_fingerprint_arrays()
        assert X_drug.shape == (len(ds), 881)
        assert X_exc.shape == (len(ds), 881)
        assert y.shape == (len(ds),)

    def test_record_fingerprint_length(self):
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        record = ds[0]
        assert len(record.drug_fp) == 881
        assert len(record.excipient_fp) == 881
        assert len(record.feature_vector) == 1762

    def test_distinct_pairs(self):
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        pairs = ds.distinct_pairs()
        assert len(pairs) == 3510
        assert sum(not r.compatible for r in pairs) == 149
        assert len({(r.drug_cid, r.excipient_cid) for r in pairs}) == len(pairs)

    def test_folds_hold_out_whole_drugs(self):
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        tested = 0
        for train, test in ds.folds(hold_out="drug"):
            assert {r.drug_cid for r in train}.isdisjoint({r.drug_cid for r in test})
            tested += len(test)
        assert tested == len(ds.distinct_pairs())
        assert len(list(ds.folds(hold_out="pairs"))) == 5
        with pytest.raises(ValueError):
            next(ds.folds(hold_out="rows"))

    def test_shortcut_table_matches_the_audit(self):
        """examples/preprint/audit_de_interact.py prints these figures (section 3, distinct pairs)."""
        from openmix.benchmarks import DrugExcipientCompatibility
        ds = DrugExcipientCompatibility()
        rows = {(r.held_out, r.table): r for r in ds.shortcut_table()}
        unseen_drugs = rows[("drug", "excipient")]
        assert unseen_drugs.auroc_mean == pytest.approx(0.847, abs=0.0005)
        assert unseen_drugs.auroc_sd == pytest.approx(0.039, abs=0.0005)
        unseen_excipients = rows[("excipient", "drug")]
        assert unseen_excipients.auroc_mean == pytest.approx(0.925, abs=0.0005)
        assert unseen_excipients.auroc_sd == pytest.approx(0.040, abs=0.0005)
        assert rows[("drug", "drug")].control
        assert rows[("drug", "drug")].auroc_mean == pytest.approx(0.5)


class TestPairShortcuts:
    """Synthetic pairs, so no dataset file is needed."""

    def test_distinct_pairs_drops_copies_and_conflicts(self):
        from openmix.benchmarks.pair_shortcuts import distinct_pairs
        left = ["a", "a", "b", "b", "c"]
        right = ["x", "x", "x", "x", "y"]
        labels = [1, 1, 0, 1, 0]
        keep, conflicting = distinct_pairs(left, right, labels)
        assert keep == [0, 4]
        assert conflicting == [("b", "x")]

    def test_group_folds_keep_an_id_together(self):
        from openmix.benchmarks.pair_shortcuts import group_folds
        ids = [i % 13 for i in range(200)]
        fold = group_folds(ids, n_folds=5, seed=3)
        for group in set(ids):
            assert len({fold[i] for i, v in enumerate(ids) if v == group}) == 1
        assert set(fold.tolist()) == {0, 1, 2, 3, 4}
        # The folds do not depend on whether the IDs are numbers or text.
        assert (fold == group_folds([str(i) for i in ids], n_folds=5, seed=3)).all()

    def test_stratified_folds_spread_each_class(self):
        from openmix.benchmarks.pair_shortcuts import stratified_folds
        labels = [1] * 10 + [0] * 90
        fold = stratified_folds(labels, n_folds=5, seed=0)
        for k in range(5):
            assert sum(1 for f, y in zip(fold, labels) if f == k and y == 1) == 2
            assert sum(1 for f, y in zip(fold, labels) if f == k and y == 0) == 18

    def test_lookup_scores_shrink_toward_the_base_rate(self):
        from openmix.benchmarks.pair_shortcuts import lookup_scores
        scores = lookup_scores(["a", "a", "b", "b"], [1, 1, 0, 1], ["a", "b", "never seen"])
        base = 0.75
        assert scores == pytest.approx([(2 + base) / 3, (1 + base) / 3, base])

    def test_auroc(self):
        from openmix.benchmarks.pair_shortcuts import auroc
        assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
        assert auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
        assert auroc([0, 1], [0.5, 0.5]) == 0.5
        assert auroc([0, 1, 1], [0.5, 0.5, 0.9]) == pytest.approx(0.75)
        assert np.isnan(auroc([1, 1], [0.1, 0.2]))

    def test_auroc_agrees_with_scikit_learn(self):
        metrics = pytest.importorskip("sklearn.metrics")
        from openmix.benchmarks.pair_shortcuts import auroc
        rng = np.random.default_rng(0)
        for _ in range(50):
            n = int(rng.integers(5, 60))
            y = rng.integers(0, 2, n)
            scores = rng.integers(0, 6, n) / 5.0  # few distinct values, so many ties
            if 0 < y.sum() < n:
                assert auroc(y, scores) == pytest.approx(metrics.roc_auc_score(y, scores), abs=1e-12)

    def test_shortcut_table_finds_a_label_that_follows_one_side(self):
        from openmix.benchmarks.pair_shortcuts import distinct_pairs, shortcut_table
        rng = np.random.default_rng(0)
        left = rng.integers(0, 40, 2000).tolist()
        right = rng.integers(0, 30, 2000).tolist()
        labels = [int(a % 4 == 0) for a in left]  # a property of the left ID alone
        keep, conflicting = distinct_pairs(left, right, labels)
        assert conflicting == []
        rows = {(r.held_out, r.table): r for r in shortcut_table(left, right, labels, keep=keep)}
        # The left table is perfect on right IDs it has never seen.
        assert rows[("right", "left")].auroc_mean == pytest.approx(1.0)
        # Keyed on the held-out side, a table knows nothing.
        assert rows[("left", "left")].control
        assert rows[("left", "left")].auroc_mean == pytest.approx(0.5)
        # The right ID says nothing about this label.
        assert 0.3 < rows[("left", "right")].auroc_mean < 0.7

    def test_folds_rejects_an_unknown_hold_out(self):
        from openmix.benchmarks.pair_shortcuts import folds
        with pytest.raises(ValueError):
            next(folds([1, 2], [3, 4], [0, 1], held_out="drug"))
