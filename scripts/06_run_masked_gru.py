#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from dengue_forecasting.modeling import DEFAULT_SEED, eligible_landmarks, load_dataset, patient_folds, patient_table
from dengue_forecasting.neural_utils import (
    SequenceBuilder,
    choose_sequence_variables,
    fit_transform_tabular,
    make_tabular_preprocessor,
    set_seed,
    sqrt_pos_weight,
)


torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
try:
    torch.backends.mkldnn.enabled = False
except AttributeError:
    pass


class MaskedGRU(nn.Module):
    def __init__(self, n_features: int, n_static: int, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(n_features * 3 + 1, hidden, batch_first=True)
        self.static = nn.Sequential(nn.Linear(n_static, 16), nn.GELU()) if n_static else None
        self.head = nn.Sequential(
            nn.Linear(hidden + (16 if n_static else 0), 32),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward(self, values, masks, gaps, valid, static):
        scaled_gaps = torch.log1p(torch.clamp(gaps, 0, 30)) / float(np.log(31.0))
        sequence = torch.cat([values, masks, scaled_gaps, valid.unsqueeze(-1)], dim=-1)
        outputs, _ = self.gru(sequence)
        hidden = outputs[:, -1]
        if self.static is not None:
            hidden = torch.cat([hidden, self.static(static)], dim=1)
        return self.head(hidden)


def prepare_sequences(data, train, test, manifest, static_groups, max_vars):
    """Build the sequence tensors and the static side-input for the comparator.

    `static_groups` controls which manifest groups reach the static branch. The
    default (`static_bio`) reproduces the reported run, in which the comparator
    saw neither `static_care` nor `treatment_process`. That matters for
    interpretation: with the default the comparator is information-matched to the
    Dynamic / Dynamic+Obs tree models, NOT to Full care-aware, so it must not be
    described as evidence about sequence architectures relative to Full. Pass
    `--static-groups static_bio,static_care,treatment_process` for the
    information-matched comparison against Full.
    """
    variables = choose_sequence_variables(train, manifest, max_vars=max_vars)
    history = data[data["pid"].isin(set(train["pid"]) | set(test["pid"]))].copy()
    builder = SequenceBuilder(history, variables, seq_len=7).fit_stats(train)
    x_train = builder.build(train)
    x_test = builder.build(test)
    static_candidates = []
    for group in static_groups:
        static_candidates.extend(manifest[group])
    static_candidates = list(dict.fromkeys(static_candidates))
    preprocessor, static_cols = make_tabular_preprocessor(train, static_candidates, min_frequency=8)
    static_train, static_test = fit_transform_tabular(
        preprocessor,
        train[static_cols],
        test[static_cols],
    )
    return (*x_train, static_train), (*x_test, static_test), len(variables), len(static_cols)


def train_model(train_arrays, test_arrays, labels, seed):
    set_seed(seed)
    x, masks, gaps, valid, static = train_arrays
    x_test, masks_test, gaps_test, valid_test, static_test = test_arrays

    dataset = TensorDataset(
        *[
            torch.tensor(array, dtype=torch.float32)
            for array in [x, masks, gaps, valid, static, labels.astype(np.float32)]
        ]
    )
    loader = DataLoader(dataset, batch_size=512, shuffle=True)
    model = MaskedGRU(x.shape[-1], static.shape[1], hidden=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_weight = torch.tensor(float(sqrt_pos_weight(labels, 8.0)), dtype=torch.float32)

    for _ in range(10):
        model.train()
        for batch in loader:
            *features, y = batch
            optimizer.zero_grad()
            logits = model(*features).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(
            model(
                *[
                    torch.tensor(array, dtype=torch.float32)
                    for array in [x_test, masks_test, gaps_test, valid_test, static_test]
                ]
            ).squeeze(-1)
        ).numpy()
    return p


def main():
    parser = argparse.ArgumentParser(description="Run the fixed lightweight MaskedGRU comparator on one outer fold.")
    parser.add_argument("--work-dir", default="artifacts")
    parser.add_argument("--repeat", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 5))
    parser.add_argument(
        "--static-groups",
        default="static_bio",
        help=(
            "Comma-separated manifest groups for the static branch. Default reproduces the "
            "reported run (dynamic-matched). Use static_bio,static_care,treatment_process "
            "to information-match the Full care-aware model."
        ),
    )
    parser.add_argument(
        "--max-vars",
        type=int,
        default=48,
        help="Number of sequence variables (reported run used 48).",
    )
    parser.add_argument(
        "--column",
        default="p_masked_gru",
        help="Prediction column to write, so variant runs do not overwrite the reported one.",
    )
    args = parser.parse_args()
    static_groups = [g.strip() for g in args.static_groups.split(",") if g.strip()]

    work_dir = Path(args.work_dir)
    prediction_path = work_dir / f"outer_r{args.repeat}_f{args.fold}.pkl"
    predictions = pd.read_pickle(prediction_path)
    if args.column in predictions:
        print(f"skip: {args.column} prediction already exists")
        return

    data, manifest = load_dataset(work_dir)
    landmarks = eligible_landmarks(data)
    patients = patient_table(landmarks)
    train_ids, test_ids = patient_folds(patients, args.repeat)[args.fold - 1]
    train = landmarks[landmarks["pid"].isin(train_ids)].copy()
    test = landmarks[landmarks["pid"].isin(test_ids)].copy()

    started = time.time()
    train_arrays, test_arrays, n_variables, n_static = prepare_sequences(
        data, train, test, manifest, static_groups, args.max_vars
    )
    predictions[args.column] = train_model(
        train_arrays,
        test_arrays,
        train["y48_any"].to_numpy(),
        DEFAULT_SEED + 15000 + args.repeat * 100 + args.fold,
    )
    predictions.to_pickle(prediction_path)
    print(
        f"done repeat={args.repeat} fold={args.fold} column={args.column} "
        f"sequence_vars={n_variables} static_inputs={n_static} "
        f"static_groups={'+'.join(static_groups)} seconds={time.time() - started:.1f}"
    )


if __name__ == "__main__":
    main()
