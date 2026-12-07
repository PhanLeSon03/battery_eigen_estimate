"""
train_eigen_bml.py - Predict cycle life with a GRU network from a sequence of
per-cycle eigen features of qdlin.

Early life-span estimation: only the first num_cycles (default 100) cycles are used.

Splits (--split), all at cell level:
    random : 8:1:1 split, train on 80 %, test on 10 % (same test cells as train_rf_bml.py)
    matr1  : published MATR train (41 cells) / primary test (42 cells, b2c1 removed)
    matr2  : published MATR train (41 cells) / secondary test (40 batch-3 cells)
    hust   : published HUST train (55 cells) / test (the other 22 cells)
    cv     : k-fold cross-validation over all cells (--num_folds)

How to run:
    python train_eigen_bml.py --content_dir ./content_bml --output_dir ./checkpoints_eigen_bml
    python train_eigen_bml.py --content_dir ./content_bml/MATR --output_dir ./checkpoints_eigen_bml_MATR
    python train_eigen_bml.py --content_dir ./content_bml/MATR --output_dir ./checkpoints_eigen_bml_MATR --split matr1
    python train_eigen_bml.py --content_dir ./content_bml/MATR --output_dir ./checkpoints_eigen_bml_MATR --split cv
    python train_eigen_bml.py --content_dir ./content_bml/HUST --output_dir ./checkpoints_eigen_bml_HUST --split hust

Main outputs:
    checkpoints_eigen_bml/predictions_<split>.npz   (ENN mean and variance of cycle life)
    checkpoints_eigen_bml/eigen_parity_<split>.png
    checkpoints_eigen_bml/eigen_enn.pt, eigen_enn_scaler.pkl   (single split only)
"""

import argparse
import os

import joblib
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset_clf_bml import load_all_npz, V_BINS



if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")   # Apple Silicon GPU
else:
    device = torch.device("cpu")
print(f"Device: {device}")

# z-value of a two-sided 99 % confidence interval (normal distribution)
Z_SCORE_99 = 2.576

# ── Published MATR splits (Severson et al. 2019), copied from BatteryML
# https://github.com/microsoft/BatteryML/blob/main/batteryml/train_test_split/MATR_split.py
MATR_TRAIN_IDS = [
    'b1c1', 'b1c3', 'b1c5', 'b1c7', 'b1c11', 'b1c15',
    'b1c17', 'b1c19', 'b1c21', 'b1c24', 'b1c26', 'b1c28',
    'b1c30', 'b1c32', 'b1c34', 'b1c36', 'b1c38', 'b1c40',
    'b1c42', 'b1c44', 'b2c0', 'b2c2', 'b2c4', 'b2c6',
    'b2c11', 'b2c13', 'b2c17', 'b2c19', 'b2c21', 'b2c23',
    'b2c25', 'b2c27', 'b2c29', 'b2c31', 'b2c33', 'b2c35',
    'b2c37', 'b2c39', 'b2c41', 'b2c43', 'b2c45',
]
# MATR-1 (primary test); b2c1 removed as outlier, same as BatteryML
MATR1_TEST_IDS = [
    'b1c0', 'b1c2', 'b1c4', 'b1c6', 'b1c9', 'b1c14',
    'b1c16', 'b1c18', 'b1c20', 'b1c23', 'b1c25', 'b1c27',
    'b1c29', 'b1c31', 'b1c33', 'b1c35', 'b1c37', 'b1c39',
    'b1c41', 'b1c43', 'b1c45', 'b2c3', 'b2c5',
    'b2c10', 'b2c12', 'b2c14', 'b2c18', 'b2c20', 'b2c22',
    'b2c24', 'b2c26', 'b2c28', 'b2c30', 'b2c32', 'b2c34',
    'b2c36', 'b2c38', 'b2c40', 'b2c42', 'b2c44', 'b2c46',
    'b2c47',
]
# MATR-2 (secondary test)
MATR2_TEST_IDS = [
    'b3c0', 'b3c1', 'b3c3', 'b3c4', 'b3c5', 'b3c6',
    'b3c7', 'b3c8', 'b3c9', 'b3c10', 'b3c11', 'b3c12',
    'b3c13', 'b3c14', 'b3c15', 'b3c16', 'b3c17', 'b3c18',
    'b3c19', 'b3c20', 'b3c21', 'b3c22', 'b3c24', 'b3c25',
    'b3c26', 'b3c27', 'b3c28', 'b3c29', 'b3c30', 'b3c31',
    'b3c33', 'b3c34', 'b3c35', 'b3c36', 'b3c38', 'b3c39',
    'b3c40', 'b3c41', 'b3c44', 'b3c45',
]

# ── Published HUST split, copied from BatteryML
# https://github.com/microsoft/BatteryML/blob/main/batteryml/train_test_split/HUST_split.py
# 55 train cells; every other HUST cell (22) is a test cell, as in BatteryML.
HUST_TRAIN_IDS = [
    '1-3', '1-4', '1-5', '1-6', '1-7', '1-8',
    '2-2', '2-3', '2-4', '2-6', '2-7', '2-8',
    '3-2', '3-3', '3-4', '3-5', '3-6', '3-7', '3-8',
    '4-1', '4-2', '4-3', '4-4', '4-6', '4-7', '4-8',
    '5-1', '5-2', '5-4', '5-5', '5-6', '5-7',
    '6-3', '6-4', '6-5',
    '7-1', '7-2', '7-3', '7-4', '7-7', '7-8',
    '8-2', '8-3', '8-4', '8-7',
    '9-1', '9-2', '9-3', '9-5', '9-7', '9-8',
    '10-2', '10-3', '10-5', '10-8',
]


# -------------------------------------------------------------------------
# Eigen features
# -------------------------------------------------------------------------
def get_early_curves(cell: dict, key: str, first_cycle: int, num_cycles: int) -> np.ndarray:
    """Stack the curves of the early cycles into (numCycles, V_BINS)."""
    curve_list   = cell[key][first_cycle:first_cycle + num_cycles]
    curve_matrix = np.stack([np.asarray(x, dtype=np.float64).reshape(-1)[:V_BINS]
                             for x in curve_list])
    curve_matrix = np.nan_to_num(curve_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    return curve_matrix


def compute_first_eigen(curve_matrix: np.ndarray) -> tuple:
    
    # consecutive-cycle differences: Q(n) - Q(n-1), n = 1..last  -> (numCycles - 1, V_BINS)
    # delta_dqlins = curve_matrix[1:,:] - curve_matrix[0, :]
    
    delta_dqlins = curve_matrix - curve_matrix.mean(axis=0, keepdims=True)


    cycle_gram = delta_dqlins @ delta_dqlins.T                 # (numDeltas, numDeltas)
    eigen_values, cycle_vectors = np.linalg.eigh(cycle_gram)

    first_value  = eigen_values[-1]                            # eigh sorts ascending
    
    first_vector = delta_dqlins.T @ cycle_vectors[:, -1] 

    if first_vector[np.argmax(np.abs(first_vector))] < 0:
        first_vector = -first_vector

    
    return first_value, first_vector


def downsample_vector(vector: np.ndarray, num_bins: int) -> np.ndarray:
    """Average the vector inside num_bins equal-width voltage windows."""
    return np.array([chunk.mean() for chunk in np.array_split(vector, num_bins)])

NUM_SCALAR_FEATS = 1

def compute_eigen_sequence(curve_matrix: np.ndarray, num_vec_bins: int,
                           step_cycles: int) -> np.ndarray:
    """Return (numSteps, NUM_SCALAR_FEATS + num_vec_bins): scalar features
    and the binned first eigenvector of cycles 0..end_cycle, one row per end_cycle.

    """
    num_cycles      = curve_matrix.shape[0]
    first_end_cycle = max(step_cycles - 1, 1)
    end_cycles      = list(range(first_end_cycle, num_cycles, step_cycles))
    eigen_seq_arr   = np.zeros((len(end_cycles)-num_vec_bins//2, NUM_SCALAR_FEATS + num_vec_bins))

    for idx, end_cycle in enumerate(end_cycles):
        window_matrix = curve_matrix[:end_cycle + 1, :]

        if idx >= num_vec_bins//2: 
            first_eigenvalue, first_vector = compute_first_eigen(window_matrix)
            eigen_seq_arr[idx-num_vec_bins//2, :NUM_SCALAR_FEATS] = np.log10(first_eigenvalue + 1e-12)
            eigen_seq_arr[idx-num_vec_bins//2, NUM_SCALAR_FEATS:] = downsample_vector(first_vector,
                                                                                        num_vec_bins)
    return eigen_seq_arr


def compute_sliding_eigen_sequence(curve_matrix: np.ndarray, num_vec_bins: int) -> np.ndarray:
    """Return (numSteps, NUM_SCALAR_FEATS + num_vec_bins): scalar features and the
    binned first eigenvector of a sliding window of cycles, one row per window.

    Window length = 2 * num_vec_bins cycles, hop = num_vec_bins cycles.
    Example (100 cycles, num_vec_bins = 20): windows 0-39, 20-59, 40-79, 60-99.
    """
    assert num_vec_bins > 0, "sliding window needs num_vec_bins > 0"
    num_cycles    = curve_matrix.shape[0]
    window_length = 2 * num_vec_bins
    hop_length    = num_vec_bins
    start_cycles  = list(range(0, num_cycles - window_length + 1, hop_length))
    eigen_seq_arr = np.zeros((len(start_cycles), NUM_SCALAR_FEATS + num_vec_bins))

    for step, start_cycle in enumerate(start_cycles):
        window_matrix = curve_matrix[start_cycle:start_cycle + window_length, :]

        first_eigenvalue, first_vector = compute_first_eigen(window_matrix)
        eigen_seq_arr[step, :NUM_SCALAR_FEATS] = np.log10(first_eigenvalue + 1e-12)
        eigen_seq_arr[step, NUM_SCALAR_FEATS:] = downsample_vector(first_vector, num_vec_bins)
    return eigen_seq_arr


def build_sequences(cells: dict, args) -> tuple:
    cell_ids        = []
    sequence_list   = []
    cycle_life_list = []
    for cid, cell in cells.items():

        qdlins = get_early_curves(cell, "qdlin", args.first_cycle, args.num_cycles)
        if args.window_type == "sliding":
            sequence = compute_sliding_eigen_sequence(qdlins, args.num_vec_bins)
        else:
            sequence = compute_eigen_sequence(qdlins, args.num_vec_bins, args.step_cycles)
        if args.eigenvalue_only:
            # keep the same windows, drop the eigenvector columns -> (numSteps, NUM_SCALAR_FEATS)
            sequence = sequence[:, :NUM_SCALAR_FEATS]
        
        cell_ids.append(cid)
        sequence_list.append(sequence)
        cycle_life_list.append(int(cell["cycle_life"]))

    sequence_arr   = np.stack(sequence_list).astype(np.float32)   # (numCells, numCycles, numFeats)
    cycle_life_arr = np.array(cycle_life_list, dtype=np.float64)
    return cell_ids, sequence_arr, cycle_life_arr


# -------------------------------------------------------------------------
# Network
# -------------------------------------------------------------------------
class EigenRNNRegressor(nn.Module):
    def __init__(self, num_feats: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.rnn  = nn.RNN(num_feats, hidden_dim, num_layers=num_layers, nonlinearity="relu",
                           batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        rnn_out, _ = self.rnn(sequence)                     # (batch, numSteps, hidden)
        return self.head(rnn_out[:, -1, :]).squeeze(-1)     # (batch,)



class SequenceModel:
    """Feature scaler + target scaler + RNN predicting cycle life (in cycles)"""

    def __init__(self, args):
        self.args           = args
        self.feature_scaler = StandardScaler()
        self.target_scaler  = StandardScaler()   # z-score of log10(cycle life)
        self.network        = None

    def scale_features(self, sequence_arr: np.ndarray) -> np.ndarray:
        """Z-score every feature with the scaler fitted on the training cells."""
        num_cells, num_steps, num_feats = sequence_arr.shape
        flat_arr   = sequence_arr.reshape(num_cells * num_steps, num_feats)
        scaled_arr = self.feature_scaler.transform(flat_arr)
        return scaled_arr.reshape(num_cells, num_steps, num_feats)

    def fit(self, sequence_arr: np.ndarray, cycle_life_arr: np.ndarray) -> None:
        args = self.args
        torch.manual_seed(args.seed)

        num_cells, num_steps, num_feats = sequence_arr.shape

        # input: z-score every feature, fitted on the training cells only
        self.feature_scaler.fit(sequence_arr.reshape(num_cells * num_steps, num_feats))
        scaled_sequence_arr = self.scale_features(sequence_arr)
        # scaled_sequence_arr = sequence_arr

        # target: z-score of log10(cycle life), fitted on the training cells only
        life_column = cycle_life_arr.reshape(-1, 1)                 # (numCells, 1)
        self.target_scaler.fit(life_column)
        
        scaled_life = self.target_scaler.transform(life_column)[:, 0]   # (numCells,)
        x_train = torch.tensor(scaled_sequence_arr, dtype=torch.float32, device=device)
        y_train = torch.tensor(scaled_life, dtype=torch.float32, device=device)

        self.network = EigenRNNRegressor(num_feats, args.hidden_dim, args.num_layers,
                                             args.dropout).to(device)
        optimizer    = torch.optim.AdamW(self.network.parameters(), lr=args.lr,
                                         weight_decay=args.weight_decay)
        criterion    = nn.L1Loss()

        for epoch in range(1, args.epochs + 1):
            self.network.train()
            permutation = torch.randperm(num_cells,device=device)
            total_loss  = 0.0
            for batch_begin in range(0, num_cells, args.batch_size):
                batch_idx = permutation[batch_begin:batch_begin + args.batch_size]
                optimizer.zero_grad()
                loss = criterion(self.network(x_train[batch_idx, :, :]), y_train[batch_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item() * len(batch_idx)
            if epoch % 50 == 0 or epoch == 1:
                print(f"    epoch {epoch:4d}  train loss {total_loss / num_cells:.4f}")

    @torch.no_grad()
    def predict(self, sequence_arr: np.ndarray) -> np.ndarray:
        """Return predicted cycle life (in cycles)."""
        if len(sequence_arr) == 0:
            return np.zeros(0)
        self.network.eval()
        x_test          = torch.tensor(self.scale_features(sequence_arr), dtype=torch.float32, device=device)
        # x_test          = torch.tensor(sequence_arr, dtype=torch.float32, device=device)

        pred_scaled_life = self.network(x_test).cpu().numpy()
        pred_column      = pred_scaled_life.reshape(-1, 1)          # (numCells, 1)
        pred_life        = self.target_scaler.inverse_transform(pred_column)[:, 0]   # cycles
        return pred_life


# -------------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------------
def print_metrics(name: str, true_life: np.ndarray, pred_life: np.ndarray) -> tuple:
    rmse = np.sqrt(np.mean((pred_life - true_life) ** 2))
    mae  = np.mean(np.abs(pred_life - true_life))
    mape = np.mean(np.abs(pred_life - true_life) / true_life) * 100
    print(f"{name:6s} RMSE: {rmse:7.1f} cycles   MAE: {mae:7.1f} cycles   MAPE: {mape:5.1f} %")
    return rmse, mape


def print_uncertainty(name: str, true_life: np.ndarray,
                      mean_life: np.ndarray, var_life: np.ndarray) -> None:
    """Accuracy of the mean + calibration of the 99 % interval (in cycles)."""
    print_metrics(name, true_life, mean_life)
    std_life = np.sqrt(var_life)
    coverage = np.mean(np.abs(true_life - mean_life) <= Z_SCORE_99 * std_life) * 100
    width    = np.mean(2 * Z_SCORE_99 * std_life)
    print(f"{'':6s} 99% interval: coverage {coverage:5.1f} %   mean width {width:7.1f} cycles")


# -------------------------------------------------------------------------
# ENN — ensemble of GRUs (different seeds) for a confidence estimate
# -------------------------------------------------------------------------
def train_ensemble(sequence_arr: np.ndarray, cycle_life_arr: np.ndarray, args) -> list:
    member_list = []
    for member_index in range(args.num_members):
        member_args = argparse.Namespace(**{**vars(args), "seed": args.seed + member_index})
        print(f"  ENN member {member_index + 1}/{args.num_members} (seed {member_args.seed})")
        member = SequenceModel(member_args)
        member.fit(sequence_arr, cycle_life_arr)
        member_list.append(member)
    return member_list


def fit_predict_elastic_net(train_sequence_arr: np.ndarray, train_cycle_life_arr: np.ndarray,
                            test_sequence_arr: np.ndarray, seed: int) -> np.ndarray:
    """Baseline: elastic net on the scalar features of the last step (all num_cycles).

    If this simple linear model beats the GRU on a split, the GRU is overfitting.
    train_cycle_life_arr is in cycles; the model is fitted on log10(cycles).
    Returns predicted cycle life (in cycles).
    """
    if len(test_sequence_arr) == 0:
        return np.zeros(0)
    train_feats = train_sequence_arr[:, -1, :NUM_SCALAR_FEATS]   # (numCells, NUM_SCALAR_FEATS)
    test_feats  = test_sequence_arr[:, -1, :NUM_SCALAR_FEATS]
    enet_model  = make_pipeline(StandardScaler(),
                                ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=5,
                                             random_state=seed, max_iter=10000))
    train_log_life_arr = np.log10(train_cycle_life_arr)        # cycles -> log10(cycles)
    enet_model.fit(train_feats, train_log_life_arr)
    pred_log_life = enet_model.predict(test_feats)
    pred_life     = 10.0 ** pred_log_life      # log10(cycles) -> cycles
    return pred_life


def predict_ensemble(member_list: list, sequence_arr: np.ndarray) -> tuple:
    """Return (mean, variance) of cycle life over the ensemble members."""
    pred_life_arr = np.stack([member.predict(sequence_arr) for member in member_list])   # cycles
    return pred_life_arr.mean(axis=0), pred_life_arr.var(axis=0, ddof=1)


# -------------------------------------------------------------------------
# Splits
# -------------------------------------------------------------------------
def select_cells(cell_ids: list, short_ids: list, prefix: str = "MATR") -> list:

    wanted    = {f"{prefix}_{sid}" for sid in short_ids}
    positions = [i for i, cell_id in enumerate(cell_ids) if cell_id.split("__")[-1] in wanted]
    if len(positions) == 0:
        raise ValueError(f"none of the listed {prefix} cells found; "
                         f"does --split match --content_dir?")
    if len(positions) != len(short_ids):
        print(f"  WARNING: found {len(positions)} of {len(short_ids)} listed cells")
    return positions


def make_folds(cell_ids: list, args, all_cell_ids: list = None) -> list:
    """List of (train positions, test positions).

    all_cell_ids: every loaded cell id, before short cells were skipped. The random
    split shuffles this list, the same way as train_rf_bml.py, so the test cells
    match even when some cells were skipped. Defaults to cell_ids.
    """
    if args.split == "cv":
        k_fold = KFold(n_splits=args.num_folds, shuffle=True, random_state=args.seed)
        return [(list(train_positions), list(test_positions))
                for train_positions, test_positions in k_fold.split(cell_ids)]

    if args.split == "random":
        if all_cell_ids is None:
            all_cell_ids = cell_ids
        shuffled_ids = list(all_cell_ids)
        rng = np.random.default_rng(42)
        rng.shuffle(shuffled_ids)
        num_val = max(1, int(len(shuffled_ids) * 0.1))
        # same test cells as train_rf_bml.py; the 10 % val cells are not used
        val_id_set  = set(shuffled_ids[:num_val])
        test_id_set = set(shuffled_ids[num_val:2 * num_val])
        test_positions  = [i for i, cell_id in enumerate(cell_ids) if cell_id in test_id_set]
        train_positions = [i for i, cell_id in enumerate(cell_ids)
                           if cell_id not in test_id_set and cell_id not in val_id_set]
        return [(train_positions, test_positions)]

    if args.split == "hust":
        train_positions = select_cells(cell_ids, HUST_TRAIN_IDS, prefix="HUST")
        train_set       = set(train_positions)
        test_positions  = [i for i in range(len(cell_ids)) if i not in train_set]
        return [(train_positions, test_positions)]

    test_list = MATR1_TEST_IDS if args.split == "matr1" else MATR2_TEST_IDS
    return [(select_cells(cell_ids, MATR_TRAIN_IDS), select_cells(cell_ids, test_list))]


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
def train(args):
    os.makedirs(args.output_dir, exist_ok=True)

    print("\nLoading BML data...")
    cells = load_all_npz(args.content_dir)

    print(f"\nComputing per-cycle features from cycles "
          f"{args.first_cycle}..{args.first_cycle + args.num_cycles - 1}...")
    cell_ids, sequence_arr, cycle_life_arr = build_sequences(cells, args)
    print(f"Sequences: {sequence_arr.shape}  (cells, steps, features)")

    fold_list = make_folds(cell_ids, args, all_cell_ids=list(cells.keys()))
    enn_mean  = np.full(len(cell_ids), np.nan)
    enn_var   = np.full(len(cell_ids), np.nan)   # ensemble variance
    enet_pred = np.full(len(cell_ids), np.nan)   # elastic-net baseline
    for fold, (train_idx, test_idx) in enumerate(fold_list):
        print(f"\nSplit ({args.split}) fold {fold + 1}/{len(fold_list)} — "
              f"Train: {len(train_idx)} cells  Test: {len(test_idx)} cells")
        member_list = train_ensemble(sequence_arr[train_idx], cycle_life_arr[train_idx], args)
        enn_mean[test_idx], enn_var[test_idx] = predict_ensemble(member_list,
                                                                 sequence_arr[test_idx])


        
        enet_pred[test_idx] = fit_predict_elastic_net(sequence_arr[train_idx],
                                                      cycle_life_arr[train_idx],
                                                      sequence_arr[test_idx], args.seed)

    # ── Evaluate on every cell that was predicted ─────────────────────────
    tested    = ~np.isnan(enn_mean)
    true_life = cycle_life_arr[tested]
    mean_life = enn_mean[tested]
    var_life  = enn_var[tested]
    print(f"\nTest cells: {tested.sum()}")
    print_uncertainty("ENN", true_life, mean_life, var_life)
    print_metrics("ENet", true_life, enet_pred[tested])
    mean_error = np.mean(mean_life - true_life)
    print(f"ENN mean error (bias): {mean_error:+.1f} cycles   "
          f"(large |bias| -> distribution shift, not random scatter)")

    # enn_mean_life / enn_var_life are in cycles
    np.savez(os.path.join(args.output_dir, f"predictions_{args.split}.npz"),
             cell_ids=np.array(cell_ids)[tested], true_life=true_life,
             enn_mean_life=mean_life, enn_var_life=var_life)

    # save the ENN members of a single split (not for CV)
    # (all members share the same feature scaler: same training cells)
    if len(fold_list) == 1:
        torch.save({"args": vars(args),
                    "state_dicts": [member.network.state_dict() for member in member_list]},
                   os.path.join(args.output_dir, "eigen_enn.pt"))
        first_member = member_list[0]
        joblib.dump({"feature_scaler": first_member.feature_scaler,
                     "target_scaler":  first_member.target_scaler},
                    os.path.join(args.output_dir, "eigen_enn_scaler.pkl"))
        print(f"\nSaved to {args.output_dir}/eigen_enn.pt, eigen_enn_scaler.pkl")

    # ── Parity plot with 99 % intervals ───────────────────────────────────
    std_life       = np.sqrt(var_life)
    pred_life      = mean_life
    interval_error = Z_SCORE_99 * std_life
    max_life       = max(true_life.max(), pred_life.max()) * 1.1

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.errorbar(true_life, pred_life, yerr=interval_error,
                fmt="o", ms=4, alpha=0.7, elinewidth=0.8)
    ax.plot([0, max_life], [0, max_life], "k--", lw=1)
    ax.set_xlim(0, max_life)
    ax.set_ylim(0, max_life)
    ax.set_xlabel("True cycle life")
    ax.set_ylabel("Predicted cycle life")
    ax.set_title(f"ENN cycle life with 99 % interval\nqdlin eigen sequence, split: {args.split}",
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, f"eigen_parity_{args.split}.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved to {args.output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--content_dir",   default="./content_bml")
    parser.add_argument("--output_dir",    default="./checkpoints_eigen_bml")
    parser.add_argument("--split",         default="random",
                        choices=["random", "matr1", "matr2", "hust", "cv"],
                        help="random: 8:1:1 cell split; matr1 / matr2: published MATR "
                             "primary / secondary test split; hust: published HUST "
                             "split; cv: k-fold over all cells")
    parser.add_argument("--num_folds",     type=int,   default=5,
                        help="folds for --split cv (KFold needs at least 2)")
    parser.add_argument("--first_cycle",   type=int,   default=1)
    parser.add_argument("--num_cycles",    type=int,   default=99)
    parser.add_argument("--step_cycles",   type=int,   default=1,
                        help="one sequence step every step_cycles cycles")
    parser.add_argument("--num_vec_bins",  type=int,   default=20,
                        help="binned first-eigenvector values per step (0 = scalar features only)")
    parser.add_argument("--window_type",   default="expanding", choices=["sliding", "expanding"],
                        help="sliding: window of 2*num_vec_bins cycles, hop num_vec_bins; "
                             "expanding: cycles 0..n for every n (method in the paper)")
    parser.add_argument("--eigenvalue_only", action="store_true",
                        help="use only the log eigenvalue sequence; same windows as with "
                             "--num_vec_bins, the eigenvector columns are dropped")
    parser.add_argument("--num_members",   type=int,   default=10,
                        help="number of GRUs in the ENN (ensemble)")
    parser.add_argument("--hidden_dim",    type=int,   default=16)
    parser.add_argument("--num_layers",    type=int,   default=2)
    parser.add_argument("--dropout",       type=float, default=0.0)
    parser.add_argument("--epochs",        type=int,   default=200)
    parser.add_argument("--batch_size",    type=int,   default=16)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--weight_decay",  type=float, default=1e-2)
    parser.add_argument("--seed",          type=int,   default=42)
    args = parser.parse_args()
    if args.num_members < 2:
        parser.error("--num_members must be at least 2 (ensemble variance needs 2 members)")

    train(args)
