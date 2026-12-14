import argparse
import os

import catboost as ctb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def create_features(path_dataset, num_frames):
    games = sorted(
        g
        for g in os.listdir(path_dataset)
        if not g.startswith(".") and os.path.isdir(os.path.join(path_dataset, g))
    )
    dfs = []
    for game in tqdm(games):
        game_dir = os.path.join(path_dataset, game)
        clips = sorted(
            c
            for c in os.listdir(game_dir)
            if not c.startswith(".") and os.path.isdir(os.path.join(game_dir, c))
        )
        for clip in clips:
            label_csv = os.path.join(game_dir, clip, "Label.csv")
            if not os.path.isfile(label_csv):
                continue
            labels = pd.read_csv(label_csv)

            eps = 1e-15
            for i in range(1, num_frames):
                labels[f"x_lag_{i}"] = labels["x-coordinate"].shift(i)
                labels[f"x_lag_inv_{i}"] = labels["x-coordinate"].shift(-i)
                labels[f"y_lag_{i}"] = labels["y-coordinate"].shift(i)
                labels[f"y_lag_inv_{i}"] = labels["y-coordinate"].shift(-i)
                labels[f"x_diff_{i}"] = abs(labels[f"x_lag_{i}"] - labels["x-coordinate"])
                labels[f"y_diff_{i}"] = labels[f"y_lag_{i}"] - labels["y-coordinate"]
                labels[f"x_diff_inv_{i}"] = abs(labels[f"x_lag_inv_{i}"] - labels["x-coordinate"])
                labels[f"y_diff_inv_{i}"] = labels[f"y_lag_inv_{i}"] - labels["y-coordinate"]
                labels[f"x_div_{i}"] = abs(labels[f"x_diff_{i}"] / (labels[f"x_diff_inv_{i}"] + eps))
                labels[f"y_div_{i}"] = labels[f"y_diff_{i}"] / (labels[f"y_diff_inv_{i}"] + eps)

            labels["target"] = (labels["status"] == 2).astype(int)
            for i in range(1, num_frames):
                labels = labels[labels[f"x_lag_{i}"].notna()]
                labels = labels[labels[f"x_lag_inv_{i}"].notna()]
            labels = labels[labels["x-coordinate"].notna()]

            labels["status"] = labels["status"].astype(int)
            dfs.append(labels)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def create_train_test(df, num_frames):
    colnames_x = (
        [f"x_diff_{i}" for i in range(1, num_frames)]
        + [f"x_diff_inv_{i}" for i in range(1, num_frames)]
        + [f"x_div_{i}" for i in range(1, num_frames)]
    )
    colnames_y = (
        [f"y_diff_{i}" for i in range(1, num_frames)]
        + [f"y_diff_inv_{i}" for i in range(1, num_frames)]
        + [f"y_div_{i}" for i in range(1, num_frames)]
    )
    colnames = colnames_x + colnames_y
    df_train, df_test = train_test_split(df, test_size=0.25, random_state=5)
    return df_train[colnames], df_train["target"], df_test[colnames], df_test["target"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_dataset", type=str, required=True, help="path to the TrackNet dataset")
    parser.add_argument("--path_save_model", type=str, required=True, help="path for saving model with .cbm format")
    args = parser.parse_args()

    NUM_FEATURE_FRAMES = 3
    df_features = create_features(args.path_dataset, NUM_FEATURE_FRAMES)
    X_train, y_train, X_test, y_test = create_train_test(df_features, NUM_FEATURE_FRAMES)

    train_dataset = ctb.Pool(X_train, y_train)
    model_ctb = ctb.CatBoostRegressor(loss_function="RMSE")
    grid = {
        "iterations": [150, 200, 250],
        "learning_rate": [0.03, 0.1],
        "depth": [2, 4, 6],
        "l2_leaf_reg": [0.2, 0.5, 1, 3],
    }
    model_ctb.grid_search(grid, train_dataset)

    pred_ctb = model_ctb.predict(X_test)
    y_pred_bin = (pred_ctb > 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_bin).ravel()
    print(f"tn = {tn}, fp = {fp}, fn = {fn}, tp = {tp}")
    print(f"accuracy = {accuracy_score(y_test, y_pred_bin)}")

    model_ctb.save_model(args.path_save_model)
