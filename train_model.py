"""
Train Valence/Arousal Regressors on DEAM Dataset
==================================================
This script:
  1. Loads DEAM audio files + static V/A annotations
  2. Extracts the same librosa features used in main.py
  3. Trains two SVR models (one for Valence, one for Arousal)
  4. Saves the trained pipeline (scaler + models) as a joblib file

Dataset: DEAM (MediaEval Database for Emotional Analysis of Music)
  - Download from: https://cvml.unige.ch/databases/DEAM/
  - You need:
      (a) DEAM_audio/  folder with .mp3 files (named like 1.mp3, 2.mp3, ...)
      (b) annotations/annotations averaged per song/
          static_annotations_averaged_songs_1_2000.csv
          static_annotations_averaged_songs_2000_2058.csv

Usage:
    python train_model.py --audio_dir /path/to/DEAM_audio \
                          --annotations_dir /path/to/annotations \
                          -o emotion_model.joblib

Output: emotion_model.joblib  (contains scaler, svr_valence, svr_arousal, feature_names)
"""

import argparse
import os
import sys
import glob
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import librosa
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
import joblib

# Reuse feature extraction from main.py
sys.path.insert(0, os.path.dirname(__file__))
from main import extract_features


# ===========================================================================
#  Load DEAM Annotations
# ===========================================================================
def load_deam_annotations(annotations_dir: str) -> pd.DataFrame:
    """
    Load DEAM static annotations (averaged per song).
    Returns DataFrame with columns: song_id, valence_mean, arousal_mean
    """
    csv_files = glob.glob(os.path.join(
        annotations_dir,
        "annotations averaged per song",
        "static_annotations_averaged_songs_*.csv"
    ))

    if not csv_files:
        # Try flat directory
        csv_files = glob.glob(os.path.join(
            annotations_dir, "static_annotations_averaged_songs_*.csv"
        ))

    if not csv_files:
        raise FileNotFoundError(
            f"No DEAM annotation CSVs found in {annotations_dir}.\n"
            "Expected: static_annotations_averaged_songs_*.csv"
        )

    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        # DEAM CSVs have columns: song_id, valence_mean, valence_std, arousal_mean, arousal_std
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(combined)} annotations from {len(csv_files)} file(s)")
    return combined


# ===========================================================================
#  Feature Extraction (batch)
# ===========================================================================
def extract_features_for_file(filepath: str, sr: int = 22050,
                               duration: float = 45.0) -> dict | None:
    """Load audio file and extract features. Returns None on failure."""
    try:
        audio, sr = librosa.load(filepath, sr=sr, duration=duration, mono=True)
        if len(audio) < sr * 2:  # skip if less than 2 seconds
            return None
        return extract_features(audio, sr)
    except Exception as e:
        print(f"  SKIP {os.path.basename(filepath)}: {e}")
        return None


def build_feature_matrix(audio_dir: str, annotations: pd.DataFrame,
                          sr: int = 22050) -> tuple:
    """
    For each annotated song, find the audio file and extract features.
    Returns: X (n_samples, n_features), y_valence, y_arousal, feature_names
    """
    rows_X = []
    rows_valence = []
    rows_arousal = []
    feature_names = None

    total = len(annotations)
    found = 0

    for idx, row in annotations.iterrows():
        song_id = int(row["song_id"])

        # Try common naming patterns
        candidates = [
            os.path.join(audio_dir, f"{song_id}.mp3"),
            os.path.join(audio_dir, f"{song_id}.wav"),
            os.path.join(audio_dir, f"MEMD_audio_{song_id}.mp3"),
        ]
        filepath = None
        for c in candidates:
            if os.path.exists(c):
                filepath = c
                break

        if filepath is None:
            continue

        found += 1
        print(f"  [{found}/{total}] Extracting: {os.path.basename(filepath)}", end="\r")

        feats = extract_features_for_file(filepath, sr=sr)
        if feats is None:
            continue

        if feature_names is None:
            feature_names = sorted(feats.keys())

        feat_vec = [feats[k] for k in feature_names]
        rows_X.append(feat_vec)

        # DEAM annotations are on 1-9 scale, normalize to [-1, 1]
        v = (row["valence_mean"] - 5.0) / 4.0
        a = (row["arousal_mean"] - 5.0) / 4.0
        rows_valence.append(v)
        rows_arousal.append(a)

    print(f"\nExtracted features for {len(rows_X)} / {total} songs ({found} audio files found)")

    X = np.array(rows_X)
    y_v = np.array(rows_valence)
    y_a = np.array(rows_arousal)
    return X, y_v, y_a, feature_names


# ===========================================================================
#  Training
# ===========================================================================
def train_svr(X: np.ndarray, y: np.ndarray, label: str) -> tuple:
    """
    Train an SVR with RBF kernel + StandardScaler.
    Uses grid search for C and gamma.
    Returns: (scaler, best_svr, cv_score)
    """
    print(f"\nTraining SVR for {label}...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Grid search
    param_grid = {
        "C": [0.1, 1.0, 10.0, 50.0],
        "gamma": ["scale", 0.01, 0.05, 0.1],
        "epsilon": [0.05, 0.1, 0.2],
    }

    svr = SVR(kernel="rbf")
    grid = GridSearchCV(svr, param_grid, cv=5, scoring="r2",
                        n_jobs=-1, verbose=0)
    grid.fit(X_scaled, y)

    best = grid.best_estimator_
    print(f"  Best params: {grid.best_params_}")
    print(f"  Best CV R²:  {grid.best_score_:.4f}")

    # Also report MAE via cross-val
    mae_scores = cross_val_score(best, X_scaled, y, cv=5,
                                  scoring="neg_mean_absolute_error")
    print(f"  CV MAE:      {-mae_scores.mean():.4f} ± {mae_scores.std():.4f}")

    return scaler, best, grid.best_score_


def main():
    parser = argparse.ArgumentParser(
        description="Train V/A emotion regressors on DEAM dataset"
    )
    parser.add_argument("--audio_dir", required=True,
                        help="Path to DEAM audio folder")
    parser.add_argument("--annotations_dir", required=True,
                        help="Path to DEAM annotations folder")
    parser.add_argument("-o", "--output", default="emotion_model.joblib",
                        help="Output model file (default: emotion_model.joblib)")
    parser.add_argument("--sr", type=int, default=22050,
                        help="Sample rate (default: 22050)")
    args = parser.parse_args()

    # 1. Load annotations
    annotations = load_deam_annotations(args.annotations_dir)

    # 2. Extract features
    X, y_v, y_a, feature_names = build_feature_matrix(
        args.audio_dir, annotations, sr=args.sr
    )

    if len(X) < 20:
        print(f"ERROR: Only {len(X)} samples extracted. Need at least 20.")
        print("Check that your audio_dir contains files matching DEAM song IDs.")
        sys.exit(1)

    print(f"\nFeature matrix: {X.shape}")
    print(f"Valence range:  [{y_v.min():.3f}, {y_v.max():.3f}]")
    print(f"Arousal range:  [{y_a.min():.3f}, {y_a.max():.3f}]")

    # 3. Train models
    scaler_v, svr_v, r2_v = train_svr(X, y_v, "Valence")
    scaler_a, svr_a, r2_a = train_svr(X, y_a, "Arousal")

    # 4. Save
    model_bundle = {
        "feature_names": feature_names,
        "scaler_valence": scaler_v,
        "svr_valence": svr_v,
        "scaler_arousal": scaler_a,
        "svr_arousal": svr_a,
        "metadata": {
            "n_samples": len(X),
            "r2_valence": float(r2_v),
            "r2_arousal": float(r2_a),
            "features": feature_names,
        }
    }

    joblib.dump(model_bundle, args.output)
    print(f"\nModel saved to: {args.output}")
    print(f"  Valence R²: {r2_v:.4f}")
    print(f"  Arousal R²: {r2_a:.4f}")
    print(f"\nTo use: copy {args.output} to the same folder as main.py")


if __name__ == "__main__":
    main()
