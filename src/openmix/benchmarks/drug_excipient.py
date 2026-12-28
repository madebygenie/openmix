"""
Drug-Excipient Compatibility Dataset — FormulaBench Task 3.

4,248 rows, each a drug, an excipient, a compatibility label and
PubChem fingerprints (881 bits per compound). The rows hold 3,514
distinct drug-excipient pairs. The task the file was built for: predict
whether a drug and excipient are compatible based on molecular
structure. Incompatible drug-excipient combinations cause degradation,
loss of potency, or adverse reactions.

Read "What this file can measure" before reporting a score on it.

Source: Patel et al. 2023, International Journal of Pharmaceutics
        "DE-INTERACT: A machine-learning-based predictive tool for
        the drug-excipient interaction study during product development"
        DOI: 10.1016/j.ijpharm.2023.122839
        Data: https://github.com/nghiencuuthuoc/Drug-Excipient-Interaction-Prediction
        (DEL.csv, uploaded August 2021). The authors' repository,
        https://github.com/Swayamprakashpatel/DE_Interact.github.io, holds
        a later and larger file, which this loader does not read.
License: neither repository states one. The file is not redistributed here.

Dataset characteristics:
- 4,248 rows (3,549 compatible + 699 incompatible)
- 3,514 distinct pairs. Four carry both labels. Of the other 3,510,
  149 are incompatible (4.2%)
- 470 drug IDs and 266 excipient IDs (PubChem CIDs)
- Features: 881 PubChem fingerprint bits per drug + 881 per excipient = 1,762 bits
- No SMILES or compound names in the raw data, only PubChem CIDs
  (names/SMILES can be resolved via PubChem API from the CIDs)

What this file can measure:
Every figure here is printed by examples/preprint/audit_de_interact.py.
- Rows repeat. The article says the incompatible class was replicated four
  times to balance the classes, and the file holds the data after that
  step. Of the 149 incompatible pairs, 148 appear 4, 8 or 12 times, and
  every copy is the same in all 1,762 bits. Of the 3,361 compatible pairs,
  3,209 appear once. That is why 16.5% of rows are incompatible against
  4.2% of pairs.
- The copies were made before the split, so a random split of rows tests
  on rows the model was trained on.
  Under the split in the authors' notebook, 109 of the 112 incompatible
  rows in the validation set have their identical pair in the training
  set. `split_random` also splits rows, so it has the same fault.
- The label mostly follows the drug or the excipient, not the pair. For
  441 of the 470 drugs, every pair carries the same label. A lookup table
  that sees only the drug's ID, and no structure, reaches an accuracy of
  0.950 on that validation set.
- One substance can sit under two IDs with different labels. Lactose is
  entered under two IDs whose fingerprints are identical: under one it is
  never incompatible (0 of 140 pairs), under the other it is incompatible
  in 23 of 59, and seven drugs are labelled compatible with one and
  incompatible with the other.
- Some polymers are entered as their monomer (povidone as
  N-vinyl-2-pyrrolidone).
- A compatible label can mean only that a marketed product contains both
  substances. The article took the excipients listed on the FDA label of a
  reference listed drug as compatible with that drug.

Accuracy on a random split of this file does not measure how well a model
predicts compatibility. Keep one row per pair, hold out whole drugs or
whole excipients, and compare against a model that is given one molecule.
`distinct_pairs` and `folds` on the class below do the first two.
`shortcut_table` gives a comparison that costs nothing to run: two lookup
tables, each keyed on one ID, that hold no structure
(openmix.benchmarks.pair_shortcuts).

Other limitations:
- No SMILES in raw CSV, only CIDs and pre-computed PubChem fingerprints
- Drug/excipient names require PubChem CID resolution (network call)
- Fingerprints are PubChem CACTVS substructure keys (881 bits), not
  interpretable chemical descriptors
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

from openmix.benchmarks import pair_shortcuts
from openmix.benchmarks.pair_shortcuts import ShortcutRow


DATA_DIR = Path(__file__).parent.parent.parent.parent / "data"

# How `folds` names what is held out, and the name pair_shortcuts uses for it.
_HOLD_OUT = {"drug": "left", "excipient": "right", "pairs": "pairs"}

# Number of PubChem fingerprint bits per compound
FP_BITS = 881

# Total fingerprint columns: drug FP (881) + excipient FP (881)
TOTAL_FP_COLS = FP_BITS * 2

# Column layout in DEL.csv:
# Col 0: Drugs (PubChem CID)
# Col 1: Excipients (PubChem CID)
# Cols 2-882: Drug PubChem fingerprint bits (PubchemFP0..PubchemFP880)
# Cols 883-1763: Excipient PubChem fingerprint bits (PubchemFP0..PubchemFP880)
# Col 1764: Output Value ("Compatible" or "Imcompatible")

DOWNLOAD_URL = (
    "https://github.com/nghiencuuthuoc/Drug-Excipient-Interaction-Prediction"
)


@dataclass
class DrugExcipientRecord:
    """A single drug-excipient compatibility observation."""
    id: int
    drug_cid: int  # PubChem Compound ID
    excipient_cid: int  # PubChem Compound ID
    compatible: bool
    drug_fp: list[int] = field(repr=False)  # 881 PubChem fingerprint bits
    excipient_fp: list[int] = field(repr=False)  # 881 PubChem fingerprint bits
    drug_name: Optional[str] = None  # Resolved from CID (not in raw data)
    excipient_name: Optional[str] = None
    drug_smiles: Optional[str] = None  # Resolved from CID (not in raw data)
    excipient_smiles: Optional[str] = None

    @property
    def feature_vector(self) -> list[int]:
        """Return the 1762 fingerprint bits as a flat vector (drug + excipient)."""
        return self.drug_fp + self.excipient_fp


class DrugExcipientCompatibility:
    """
    Drug-excipient compatibility benchmark dataset.

    4,248 rows: 3,549 compatible (83.5%), 699 incompatible (16.5%).
    3,514 distinct drug-excipient pairs, 470 drug IDs, 266 excipient IDs.
    1,762 fingerprint features (881 per compound).

    This is a binary classification task on highly imbalanced data with
    pre-computed molecular fingerprints as features. Rows repeat, so a
    random split tests on rows seen in training: see the module docstring.

    Source: Patel et al. 2023, Int. J. Pharmaceutics (DE-INTERACT)

    Usage:
        from openmix.benchmarks import DrugExcipientCompatibility

        ds = DrugExcipientCompatibility()
        print(f"{len(ds)} rows, {ds.n_compatible} compatible")

        # One record per pair, five folds, whole drugs held out
        for train, test in ds.folds(hold_out="drug"):
            X_train, y_train = ds.to_arrays(train)

        # What two lookup tables with no chemistry score on the same folds
        for row in ds.shortcut_table():
            print(row)

        # Random split of rows (stratified). Copies of a pair land on both sides.
        train, val, test = ds.split_random()

        # Leave-drugs-out, all rows of the held-out drugs
        train, test = ds.split_leave_drugs_out()
    """

    def __init__(self, data_path: str | Path | None = None):
        self._data_path = (
            Path(data_path) if data_path
            else DATA_DIR / "raw" / "DEL.csv"
        )
        self._records: list[DrugExcipientRecord] = []
        self._load()

    def _load(self):
        if not self._data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {self._data_path}. "
                f"Download DEL.csv from: {DOWNLOAD_URL}"
            )

        with open(self._data_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)

            # Validate expected structure
            n_cols = len(header)
            if n_cols != 2 + TOTAL_FP_COLS + 1:
                raise ValueError(
                    f"Expected {2 + TOTAL_FP_COLS + 1} columns, got {n_cols}. "
                    f"The DEL.csv format may have changed."
                )

            for i, row in enumerate(reader):
                if len(row) != n_cols:
                    continue  # Skip malformed rows

                drug_cid = int(row[0])
                excipient_cid = int(row[1])

                # Drug fingerprint: columns 2 through 882 (881 bits)
                drug_fp = [int(row[j]) for j in range(2, 2 + FP_BITS)]

                # Excipient fingerprint: columns 883 through 1763 (881 bits)
                excipient_fp = [
                    int(row[j]) for j in range(2 + FP_BITS, 2 + TOTAL_FP_COLS)
                ]

                label = row[-1].strip()
                # Original data uses "Imcompatible" (typo) and "Compatible"
                compatible = label == "Compatible"

                self._records.append(DrugExcipientRecord(
                    id=i + 1,
                    drug_cid=drug_cid,
                    excipient_cid=excipient_cid,
                    compatible=compatible,
                    drug_fp=drug_fp,
                    excipient_fp=excipient_fp,
                ))

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> DrugExcipientRecord:
        return self._records[idx]

    def __iter__(self):
        return iter(self._records)

    @property
    def records(self) -> list[DrugExcipientRecord]:
        return self._records

    @property
    def n_compatible(self) -> int:
        return sum(1 for r in self._records if r.compatible)

    @property
    def n_incompatible(self) -> int:
        return sum(1 for r in self._records if not r.compatible)

    @property
    def labels(self) -> list[int]:
        """Binary labels: 1=compatible, 0=incompatible."""
        return [1 if r.compatible else 0 for r in self._records]

    @property
    def unique_drugs(self) -> int:
        return len(set(r.drug_cid for r in self._records))

    @property
    def unique_excipients(self) -> int:
        return len(set(r.excipient_cid for r in self._records))

    def split_random(
        self,
        test_size: float = 0.15,
        val_size: float = 0.15,
        seed: int = 42,
    ) -> tuple[
        list[DrugExcipientRecord],
        list[DrugExcipientRecord],
        list[DrugExcipientRecord],
    ]:
        """
        Stratified random split of rows, preserving class balance.

        Almost every incompatible pair is repeated in the file, so its copies
        land in more than one of the three lists. A score on this split says
        little about pairs the model has not seen (module docstring).

        Returns (train, val, test) lists of DrugExcipientRecord.
        """
        rng = np.random.RandomState(seed)

        compat_idx = [i for i, r in enumerate(self._records) if r.compatible]
        incompat_idx = [i for i, r in enumerate(self._records) if not r.compatible]

        rng.shuffle(compat_idx)
        rng.shuffle(incompat_idx)

        def _split_indices(
            indices: list[int],
        ) -> tuple[list[int], list[int], list[int]]:
            n = len(indices)
            n_test = max(1, int(n * test_size))
            n_val = max(1, int(n * val_size))
            return (
                indices[: -(n_test + n_val)],
                indices[-(n_test + n_val): -n_test],
                indices[-n_test:],
            )

        c_train, c_val, c_test = _split_indices(compat_idx)
        i_train, i_val, i_test = _split_indices(incompat_idx)

        train = [self._records[i] for i in sorted(c_train + i_train)]
        val = [self._records[i] for i in sorted(c_val + i_val)]
        test = [self._records[i] for i in sorted(c_test + i_test)]

        return train, val, test

    def split_leave_drugs_out(
        self,
        n_held_out: int | None = None,
        seed: int = 42,
    ) -> tuple[list[DrugExcipientRecord], list[DrugExcipientRecord]]:
        """
        Hold out entire drugs the model has never seen.

        Tests molecular generalization: can we predict compatibility
        for a drug not in the training set?

        If n_held_out is None, holds out ~10% of unique drugs.
        """
        rng = np.random.RandomState(seed)
        all_drugs = list(set(r.drug_cid for r in self._records))
        rng.shuffle(all_drugs)

        if n_held_out is None:
            n_held_out = max(10, len(all_drugs) // 10)

        held_out = set(all_drugs[:n_held_out])

        train = [r for r in self._records if r.drug_cid not in held_out]
        test = [r for r in self._records if r.drug_cid in held_out]

        return train, test

    def distinct_pairs(self) -> list[DrugExcipientRecord]:
        """
        One record per drug-excipient pair, in file order.

        The file repeats rows (module docstring). This keeps the first row of
        each pair and leaves out the pairs that carry both labels.
        """
        keep, _ = pair_shortcuts.distinct_pairs(
            [r.drug_cid for r in self._records],
            [r.excipient_cid for r in self._records],
            [not r.compatible for r in self._records],
        )
        return [self._records[i] for i in keep]

    def folds(
        self,
        records: list[DrugExcipientRecord] | None = None,
        hold_out: str = "drug",
        n_folds: int = 5,
        seed: int = 0,
    ) -> Iterator[tuple[list[DrugExcipientRecord], list[DrugExcipientRecord]]]:
        """
        Yield (train, test) lists of records, once per fold.

        hold_out="drug" puts every record of a drug in one fold, so each test
        fold holds drugs the training folds have not seen. "excipient" does
        the same for excipients. "pairs" splits records at random, stratified
        by label. Uses one record per pair (`distinct_pairs`) unless records
        are given.
        """
        if hold_out not in _HOLD_OUT:
            raise ValueError(f"hold_out must be one of {tuple(_HOLD_OUT)}, got {hold_out!r}")
        recs = self.distinct_pairs() if records is None else records
        for train, test in pair_shortcuts.folds(
            [r.drug_cid for r in recs],
            [r.excipient_cid for r in recs],
            [not r.compatible for r in recs],
            _HOLD_OUT[hold_out],
            n_folds,
            seed,
        ):
            yield [recs[i] for i in train], [recs[i] for i in test]

    def shortcut_table(
        self,
        records: list[DrugExcipientRecord] | None = None,
        n_folds: int = 5,
        seeds: Sequence[int] = range(5),
    ) -> list[ShortcutRow]:
        """
        AUROC of two lookup tables that hold no chemistry, on the folds of `folds`.

        One table is keyed on the drug's ID and one on the excipient's ID.
        Each records, for every ID it meets in training, the share of that
        ID's records labelled incompatible. A model's AUROC on the same folds
        shows that it has learned something about pairs only where it is
        above both tables. Uses one record per pair unless records are given.
        """
        recs = self.distinct_pairs() if records is None else records
        return pair_shortcuts.shortcut_table(
            [r.drug_cid for r in recs],
            [r.excipient_cid for r in recs],
            [not r.compatible for r in recs],
            n_folds=n_folds,
            seeds=seeds,
            names=("drug", "excipient"),
        )

    def to_arrays(
        self,
        records: list[DrugExcipientRecord] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert records to numpy arrays for ML.

        Returns (X, y) where X is (n, 1762) fingerprint bits
        and y is (n,) binary compatibility labels.
        """
        recs = records or self._records
        X = np.array([r.feature_vector for r in recs], dtype=np.float32)
        y = np.array([1 if r.compatible else 0 for r in recs], dtype=np.int32)
        return X, y

    def to_fingerprint_arrays(
        self,
        records: list[DrugExcipientRecord] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return separate drug and excipient fingerprint arrays.

        Returns (X_drug, X_excipient, y) where:
        - X_drug is (n, 881) drug fingerprint bits
        - X_excipient is (n, 881) excipient fingerprint bits
        - y is (n,) binary labels
        """
        recs = records or self._records
        X_drug = np.array([r.drug_fp for r in recs], dtype=np.float32)
        X_excipient = np.array([r.excipient_fp for r in recs], dtype=np.float32)
        y = np.array([1 if r.compatible else 0 for r in recs], dtype=np.int32)
        return X_drug, X_excipient, y

    def __str__(self) -> str:
        return (
            f"DrugExcipientCompatibility: {len(self)} rows "
            f"({self.n_compatible} compatible, {self.n_incompatible} incompatible), "
            f"{self.unique_drugs} drugs, {self.unique_excipients} excipients"
        )
