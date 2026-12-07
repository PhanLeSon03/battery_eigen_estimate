"""
ablation_eigen_bml.py - Ablation rows of the paper (Table "Ablation"), MATR splits.

Every variant uses the same 78 steps as the proposed model (end cycles 23..100)
and the same ensemble settings as train_eigen_bml.py. The MATR1 and MATR2 splits
share the training cells, so each variant is trained once and tested on both.

Variants:
    both          : log eigenvalue + binned eigenvector (proposed features)
    eigenvalue    : log eigenvalue sequence only
    eigenvector   : binned eigenvector sequence only
    raw_q         : binned Q(V) curve of the end cycle of each step (no eigen step)
    delta_q       : binned Q_n(V) - Q_10(V) of each step (no eigen step)
    single        : first member (seed 42) of the "both" ensemble
    pcr_last_step : PCA + linear regression (log10 life) on the last step of "both"

How to run:
    python ablation_eigen_bml.py --content_dir ./content_bml/MATR
"""

import argparse

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset_clf_bml import load_all_npz
from train_eigen_bml import (MATR_TRAIN_IDS, MATR1_TEST_IDS, MATR2_TEST_IDS,
                             compute_eigen_sequence, downsample_vector,
                             get_early_curves, predict_ensemble, select_cells,
                             train_ensemble)

REFERENCE_CYCLE_INDEX = 9      # cycle 10 (0-based index), as in Severson et al.


def build_curve_sequence(curve_matrix: np.ndarray, num_vec_bins: int,
                         end_cycle_list: list, reference_curve: np.ndarray) -> np.ndarray:
    """(numSteps, num_vec_bins): binned curve of each end cycle minus reference_curve."""
    step_list = [downsample_vector(curve_matrix[end_cycle, :] - reference_curve, num_vec_bins)
                 for end_cycle in end_cycle_list]
    return np.stack(step_list)


def build_all_variants(cells: dict, args) -> tuple:
    """Return cell ids, cycle life and a dict variant name -> (numCells, numSteps, numFeats)."""
    cell_ids        = []
    cycle_life_list = []
    variant_lists   = {"both": [], "raw_q": [], "delta_q": []}

    for cell_id, cell in cells.items():
        qdlins         = get_early_curves(cell, "qdlin", args.first_cycle, args.num_cycles)
        eigen_sequence = compute_eigen_sequence(qdlins, args.num_vec_bins, step_cycles=1)

        # same end cycles as compute_eigen_sequence: 2..num_cycles-1, first num_vec_bins skipped
        num_steps      = eigen_sequence.shape[0]
        end_cycle_list = list(range(args.num_cycles - num_steps, args.num_cycles))

        zero_curve   = np.zeros(qdlins.shape[1])
        raw_sequence = build_curve_sequence(qdlins, args.num_vec_bins, end_cycle_list, zero_curve)
        delta_sequence = build_curve_sequence(qdlins, args.num_vec_bins, end_cycle_list,
                                              qdlins[REFERENCE_CYCLE_INDEX, :])

        cell_ids.append(cell_id)
        cycle_life_list.append(int(cell["cycle_life"]))
        variant_lists["both"].append(eigen_sequence)
        variant_lists["raw_q"].append(raw_sequence)
        variant_lists["delta_q"].append(delta_sequence)

    variant_arrs = {name: np.stack(seq_list).astype(np.float32)
                    for name, seq_list in variant_lists.items()}
    variant_arrs["eigenvalue"]  = variant_arrs["both"][:, :, :1]
    variant_arrs["eigenvector"] = variant_arrs["both"][:, :, 1:]
    cycle_life_arr = np.array(cycle_life_list, dtype=np.float64)
    return cell_ids, cycle_life_arr, variant_arrs


def compute_metrics(true_life: np.ndarray, pred_life: np.ndarray) -> tuple:
    rmse = np.sqrt(np.mean((pred_life - true_life) ** 2))
    mape = np.mean(np.abs(pred_life - true_life) / true_life) * 100
    return rmse, mape


def fit_predict_pcr(train_feats: np.ndarray, train_life: np.ndarray,
                    test_feats: np.ndarray) -> np.ndarray:
    """PCA + linear regression on log10 life; the number of components is chosen
    by 5-fold CV on the training cells only."""
    num_max_components = min(train_feats.shape[1], 15)
    pcr_model  = make_pipeline(StandardScaler(), PCA(), LinearRegression())
    param_grid = {"pca__n_components": list(range(1, num_max_components + 1))}
    search     = GridSearchCV(pcr_model, param_grid, cv=5, scoring="neg_mean_squared_error")
    search.fit(train_feats, np.log10(train_life))
    print(f"  PCR components chosen by CV: {search.best_params_['pca__n_components']}")
    return 10.0 ** search.predict(test_feats)


def main(args):
    cells = load_all_npz(args.content_dir)
    cell_ids, cycle_life_arr, variant_arrs = build_all_variants(cells, args)
    print(f"Steps per cell: {variant_arrs['both'].shape[1]}")

    train_idx      = select_cells(cell_ids, MATR_TRAIN_IDS)
    test_idx_dict  = {"MATR1": select_cells(cell_ids, MATR1_TEST_IDS),
                      "MATR2": select_cells(cell_ids, MATR2_TEST_IDS)}
    train_life     = cycle_life_arr[train_idx]
    pred_dict      = {}    # variant -> split -> predicted life

    for variant_name in ["both", "eigenvalue", "eigenvector", "raw_q", "delta_q"]:
        print(f"\nVariant: {variant_name}  features: {variant_arrs[variant_name].shape[2]}")
        sequence_arr = variant_arrs[variant_name]
        member_list  = train_ensemble(sequence_arr[train_idx, :, :], train_life, args)
        pred_dict[variant_name] = {}
        for split_name, test_idx in test_idx_dict.items():
            mean_life, _ = predict_ensemble(member_list, sequence_arr[test_idx, :, :])
            pred_dict[variant_name][split_name] = mean_life
        if variant_name == "both":
            pred_dict["single"] = {split_name: member_list[0].predict(sequence_arr[test_idx, :, :])
                                   for split_name, test_idx in test_idx_dict.items()}

    print("\nVariant: pcr_last_step")
    last_step_arr = variant_arrs["both"][:, -1, :]          # (numCells, 1 + num_vec_bins)
    pred_dict["pcr_last_step"] = {
        split_name: fit_predict_pcr(last_step_arr[train_idx, :], train_life,
                                    last_step_arr[test_idx, :])
        for split_name, test_idx in test_idx_dict.items()}

    print("\n" + "=" * 64)
    print(f"{'variant':15s} {'MATR1 RMSE':>11s} {'MAPE':>6s} {'MATR2 RMSE':>11s} {'MAPE':>6s}")
    for variant_name, split_pred in pred_dict.items():
        row_text = f"{variant_name:15s}"
        for split_name, test_idx in test_idx_dict.items():
            rmse, mape = compute_metrics(cycle_life_arr[test_idx], split_pred[split_name])
            row_text += f" {rmse:11.1f} {mape:6.1f}"
        print(row_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--content_dir",  default="./content_bml/MATR")
    parser.add_argument("--first_cycle",  type=int,   default=1)
    parser.add_argument("--num_cycles",   type=int,   default=99)
    parser.add_argument("--num_vec_bins", type=int,   default=20)
    # ensemble settings: same defaults as train_eigen_bml.py
    parser.add_argument("--num_members",  type=int,   default=10)
    parser.add_argument("--hidden_dim",   type=int,   default=16)
    parser.add_argument("--num_layers",   type=int,   default=2)
    parser.add_argument("--dropout",      type=float, default=0.0)
    parser.add_argument("--epochs",       type=int,   default=200)
    parser.add_argument("--batch_size",   type=int,   default=16)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--seed",         type=int,   default=42)
    main(parser.parse_args())
