"""
Music Emotion Recognition & Recommendation System
===================================================
Architecture:
  1. Record fixed-length audio via microphone
  2. Extract audio features (librosa)
  3. Map features -> Russell's 2D Valence-Arousal space
  4. Find nearest match from labeled music list
  5. Display recommendation in Tkinter GUI

Dependencies:
  pip install numpy librosa sounddevice scikit-learn
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import json
import os
import sys

# ---------------------------------------------------------------------------
# Lazy imports (heavy libs) – imported inside functions to keep GUI snappy
# ---------------------------------------------------------------------------

def _import_heavy():
    """Import heavy libraries once, cache in module globals."""
    global np, librosa, sd, StandardScaler
    import numpy as np
    import librosa
    import sounddevice as sd
    from sklearn.preprocessing import StandardScaler


# ===========================================================================
#  Constants
# ===========================================================================
SAMPLE_RATE = 22050
RECORD_DURATION = 10  # seconds
MUSIC_LIST_PATH = os.path.join(os.path.dirname(__file__), "music_list.json")


# ===========================================================================
#  Audio Feature Extraction
# ===========================================================================
def extract_features(audio: "np.ndarray", sr: int) -> dict:
    """
    Extract emotionally-relevant audio features and return raw dict.
    Features chosen for Valence-Arousal mapping:
      - spectral_centroid   (brightness -> arousal)
      - rms_energy          (loudness  -> arousal)
      - tempo               (speed     -> arousal)
      - spectral_contrast   (harmonic richness -> valence)
      - chroma_mean         (key/mode info -> valence)
      - mfcc_mean           (timbre)
      - zero_crossing_rate  (noisiness -> arousal)
      - spectral_rolloff    (frequency distribution)
    """
    import numpy as np
    import librosa

    features = {}

    # Spectral centroid (mean)
    cent = librosa.feature.spectral_centroid(y=audio, sr=sr)
    features["spectral_centroid"] = float(np.mean(cent))

    # RMS energy
    rms = librosa.feature.rms(y=audio)
    features["rms_energy"] = float(np.mean(rms))

    # Tempo
    tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
    features["tempo"] = float(np.atleast_1d(tempo)[0])

    # Spectral contrast (mean across bands)
    contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
    features["spectral_contrast"] = float(np.mean(contrast))

    # Chroma (mean of 12 chroma bins)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    features["chroma_mean"] = float(np.mean(chroma))

    # MFCCs (first 13, take mean of each)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    for i in range(13):
        features[f"mfcc_{i}"] = float(np.mean(mfccs[i]))

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y=audio)
    features["zero_crossing_rate"] = float(np.mean(zcr))

    # Spectral rolloff
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
    features["spectral_rolloff"] = float(np.mean(rolloff))

    return features


# ===========================================================================
#  Valence-Arousal Mapping
# ===========================================================================
MODEL_PATH = os.path.join(os.path.dirname(__file__), "emotion_model.joblib")

# Cache the loaded model
_cached_model = None


def _load_trained_model():
    """Load trained SVR model from disk (cached after first call)."""
    global _cached_model
    if _cached_model is not None:
        return _cached_model
    if os.path.exists(MODEL_PATH):
        import joblib
        _cached_model = joblib.load(MODEL_PATH)
        print(f"[INFO] Loaded trained model: {MODEL_PATH}")
        meta = _cached_model.get("metadata", {})
        print(f"       R² valence={meta.get('r2_valence', '?'):.4f}  "
              f"arousal={meta.get('r2_arousal', '?'):.4f}  "
              f"n_samples={meta.get('n_samples', '?')}")
        return _cached_model
    return None


def _predict_with_model(features: dict) -> tuple:
    """Use the trained SVR model to predict V/A."""
    import numpy as np

    model = _load_trained_model()
    feat_names = model["feature_names"]
    feat_vec = np.array([[features[k] for k in feat_names]])

    # Predict valence
    X_v = model["scaler_valence"].transform(feat_vec)
    valence = float(model["svr_valence"].predict(X_v)[0])

    # Predict arousal
    X_a = model["scaler_arousal"].transform(feat_vec)
    arousal = float(model["svr_arousal"].predict(X_a)[0])

    valence = float(np.clip(valence, -1, 1))
    arousal = float(np.clip(arousal, -1, 1))
    return (valence, arousal)


def _heuristic_valence_arousal(features: dict) -> tuple:
    """
    Improved heuristic fallback (used when no trained model is available).

    Key improvements over v1:
      - Use z-score-like normalization with better empirical centers/spreads
      - More features contribute to both axes
      - tanh squashing for natural [-1, 1] spread (avoids clustering at origin)
    """
    import numpy as np

    # Helper: normalize then squash with tanh for better spread
    def norm(val, center, spread):
        return (val - center) / spread

    # --- Arousal components ---
    # Tempo: center ~110 BPM, spread ~50
    a_tempo = norm(features["tempo"], 110, 50)
    # RMS energy: center ~0.04, spread ~0.04
    a_energy = norm(features["rms_energy"], 0.04, 0.04)
    # Spectral centroid: center ~1800 Hz, spread ~1200
    a_centroid = norm(features["spectral_centroid"], 1800, 1200)
    # ZCR: center ~0.06, spread ~0.04
    a_zcr = norm(features["zero_crossing_rate"], 0.06, 0.04)
    # Spectral rolloff: center ~3500, spread ~2500
    a_rolloff = norm(features["spectral_rolloff"], 3500, 2500)
    # MFCC_0 (overall energy/loudness): center ~-250, spread ~100
    a_mfcc0 = norm(features["mfcc_0"], -250, 100)

    arousal_raw = (
        0.25 * a_tempo
        + 0.20 * a_energy
        + 0.18 * a_centroid
        + 0.12 * a_zcr
        + 0.10 * a_rolloff
        + 0.15 * a_mfcc0
    )
    # tanh squash: maps (-inf, inf) -> (-1, 1) with good spread around 0
    arousal = float(np.tanh(arousal_raw))

    # --- Valence components ---
    # Spectral contrast: higher = more harmonic clarity -> positive valence
    v_contrast = norm(features["spectral_contrast"], 20, 8)
    # Chroma mean: major keys tend higher
    v_chroma = norm(features["chroma_mean"], 0.35, 0.12)
    # MFCC_1: spectral slope, brighter timbre -> positive
    v_mfcc1 = norm(features["mfcc_1"], 50, 60)
    # MFCC_3: finer spectral shape
    v_mfcc3 = norm(features["mfcc_3"], 0, 20)
    # Higher tempo slightly correlates with positive valence too
    v_tempo = norm(features["tempo"], 110, 80)
    # Spectral centroid also has a small valence component
    v_centroid = norm(features["spectral_centroid"], 1800, 2000)

    valence_raw = (
        0.25 * v_contrast
        + 0.20 * v_chroma
        + 0.20 * v_mfcc1
        + 0.12 * v_mfcc3
        + 0.13 * v_tempo
        + 0.10 * v_centroid
    )
    valence = float(np.tanh(valence_raw))

    return (valence, arousal)


def features_to_valence_arousal(features: dict) -> tuple:
    """
    Map audio features to Russell's 2D Valence × Arousal space.
    Returns (valence, arousal) each in [-1, 1].

    Strategy:
      1. If a trained model (emotion_model.joblib) exists, use it.
      2. Otherwise, fall back to improved heuristic.
    """
    model = _load_trained_model()
    if model is not None:
        return _predict_with_model(features)
    else:
        return _heuristic_valence_arousal(features)


# ===========================================================================
#  Music List & Recommendation
# ===========================================================================
def load_music_list(path: str) -> list:
    """Load the labeled music list from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def recommend(valence: float, arousal: float, music_list: list) -> dict:
    """
    Find the song in music_list closest to (valence, arousal)
    using Euclidean distance.  Returns the best-match entry.
    """
    import numpy as np

    best = None
    best_dist = float("inf")
    for song in music_list:
        sv = song["valence"]
        sa = song["arousal"]
        dist = np.sqrt((valence - sv) ** 2 + (arousal - sa) ** 2)
        if dist < best_dist:
            best_dist = dist
            best = song
    return best


def get_quadrant_label(valence: float, arousal: float) -> str:
    """Human-readable quadrant in Russell's model."""
    if valence >= 0 and arousal >= 0:
        return "Happy / Excited  (Q1: +V +A)"
    elif valence < 0 and arousal >= 0:
        return "Angry / Tense  (Q2: −V +A)"
    elif valence < 0 and arousal < 0:
        return "Sad / Depressed  (Q3: −V −A)"
    else:
        return "Calm / Relaxed  (Q4: +V −A)"


# ===========================================================================
#  Tkinter GUI
# ===========================================================================
class MusicEmotionApp:
    # Color palette
    BG        = "#1a1a2e"
    BG_CARD   = "#16213e"
    ACCENT    = "#e94560"
    ACCENT2   = "#0f3460"
    TEXT      = "#eaeaea"
    TEXT_DIM  = "#8899aa"
    SUCCESS   = "#4ecca3"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Music Emotion Recognition & Recommendation")
        self.root.geometry("760x680")
        self.root.configure(bg=self.BG)
        self.root.resizable(False, False)

        self.is_recording = False
        self.is_playing = False
        self.audio_data = None

        self._build_ui()

    # -----------------------------------------------------------------------
    #  UI Construction
    # -----------------------------------------------------------------------
    def _build_ui(self):
        # --- Title ---
        title = tk.Label(
            self.root,
            text="♪  Music Emotion Recognizer",
            font=("Helvetica", 22, "bold"),
            bg=self.BG, fg=self.TEXT,
        )
        title.pack(pady=(24, 4))

        subtitle = tk.Label(
            self.root,
            text="Record → Recognize → Recommend",
            font=("Helvetica", 11),
            bg=self.BG, fg=self.TEXT_DIM,
        )
        subtitle.pack(pady=(0, 4))

        # Model status indicator
        model = _load_trained_model()
        if model is not None:
            meta = model.get("metadata", {})
            mode_text = (f"Model: Trained SVR  "
                         f"(R² V={meta.get('r2_valence', 0):.2f} "
                         f"A={meta.get('r2_arousal', 0):.2f})")
            mode_color = self.SUCCESS
        else:
            mode_text = "Model: Heuristic (place emotion_model.joblib here for trained model)"
            mode_color = "#f0c040"

        tk.Label(
            self.root, text=mode_text, font=("Helvetica", 9),
            bg=self.BG, fg=mode_color,
        ).pack(pady=(0, 12))

        # --- Record Section ---
        rec_frame = tk.Frame(self.root, bg=self.BG_CARD, bd=0, highlightthickness=1,
                             highlightbackground=self.ACCENT2)
        rec_frame.pack(padx=32, pady=8, fill="x")

        tk.Label(rec_frame, text="🎙  Recording", font=("Helvetica", 14, "bold"),
                 bg=self.BG_CARD, fg=self.TEXT).pack(anchor="w", padx=16, pady=(12, 4))

        btn_row = tk.Frame(rec_frame, bg=self.BG_CARD)
        btn_row.pack(fill="x", padx=16, pady=8)

        self.btn_start = tk.Button(
            btn_row, text=f"▶  Start Recording ({RECORD_DURATION}s)",
            font=("Helvetica", 12, "bold"),
            bg=self.ACCENT, fg="white", activebackground="#c73650",
            relief="flat", padx=16, pady=8,
            command=self._on_start,
        )
        self.btn_start.pack(side="left")

        self.btn_playback = tk.Button(
            btn_row, text="🔊  Playback",
            font=("Helvetica", 11, "bold"),
            bg=self.ACCENT2, fg="white", activebackground="#1a4a80",
            disabledforeground="#556677",
            relief="flat", padx=12, pady=8,
            command=self._on_playback,
            state="disabled",
        )
        self.btn_playback.pack(side="left", padx=(8, 0))

        self.btn_stop_playback = tk.Button(
            btn_row, text="⏹  Stop",
            font=("Helvetica", 11, "bold"),
            bg="#444", fg="white", activebackground="#666",
            disabledforeground="#556677",
            relief="flat", padx=12, pady=8,
            command=self._on_stop_playback,
            state="disabled",
        )
        self.btn_stop_playback.pack(side="left", padx=(4, 0))

        self.status_label = tk.Label(
            btn_row, text="Ready", font=("Helvetica", 11),
            bg=self.BG_CARD, fg=self.TEXT_DIM,
        )
        self.status_label.pack(side="left", padx=16)

        # Progress bar
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Custom.Horizontal.TProgressbar",
                        troughcolor=self.BG_CARD, background=self.ACCENT,
                        thickness=8)
        self.progress = ttk.Progressbar(
            rec_frame, style="Custom.Horizontal.TProgressbar",
            orient="horizontal", length=400, mode="determinate",
        )
        self.progress.pack(padx=16, pady=(0, 14), fill="x")

        # --- Result Section ---
        res_frame = tk.Frame(self.root, bg=self.BG_CARD, bd=0, highlightthickness=1,
                             highlightbackground=self.ACCENT2)
        res_frame.pack(padx=32, pady=12, fill="x")

        tk.Label(res_frame, text="📊  Emotion Analysis", font=("Helvetica", 14, "bold"),
                 bg=self.BG_CARD, fg=self.TEXT).pack(anchor="w", padx=16, pady=(12, 4))

        self.va_label = tk.Label(
            res_frame, text="Valence: —    Arousal: —",
            font=("Consolas", 13), bg=self.BG_CARD, fg=self.SUCCESS,
        )
        self.va_label.pack(anchor="w", padx=16, pady=4)

        self.quadrant_label = tk.Label(
            res_frame, text="Quadrant: —",
            font=("Helvetica", 12), bg=self.BG_CARD, fg=self.TEXT_DIM,
        )
        self.quadrant_label.pack(anchor="w", padx=16, pady=(0, 12))

        # --- VA scatter canvas (mini Russell circumplex) ---
        canvas_frame = tk.Frame(self.root, bg=self.BG)
        canvas_frame.pack(pady=4)

        self.canvas_size = 220
        self.canvas = tk.Canvas(
            canvas_frame, width=self.canvas_size, height=self.canvas_size,
            bg=self.BG_CARD, highlightthickness=1, highlightbackground=self.ACCENT2,
        )
        self.canvas.pack()
        self._draw_va_axes()

        # --- Recommendation Section ---
        rec2_frame = tk.Frame(self.root, bg=self.BG_CARD, bd=0, highlightthickness=1,
                              highlightbackground=self.ACCENT2)
        rec2_frame.pack(padx=32, pady=12, fill="x")

        tk.Label(rec2_frame, text="🎵  Recommendation", font=("Helvetica", 14, "bold"),
                 bg=self.BG_CARD, fg=self.TEXT).pack(anchor="w", padx=16, pady=(12, 4))

        self.rec_title_label = tk.Label(
            rec2_frame, text="Song: —",
            font=("Helvetica", 14, "bold"), bg=self.BG_CARD, fg=self.ACCENT,
        )
        self.rec_title_label.pack(anchor="w", padx=16, pady=2)

        self.rec_artist_label = tk.Label(
            rec2_frame, text="Artist: —",
            font=("Helvetica", 12), bg=self.BG_CARD, fg=self.TEXT,
        )
        self.rec_artist_label.pack(anchor="w", padx=16, pady=2)

        self.rec_va_label = tk.Label(
            rec2_frame, text="",
            font=("Consolas", 11), bg=self.BG_CARD, fg=self.TEXT_DIM,
        )
        self.rec_va_label.pack(anchor="w", padx=16, pady=(2, 12))

    # -----------------------------------------------------------------------
    #  VA 2D plot (mini circumplex)
    # -----------------------------------------------------------------------
    def _draw_va_axes(self):
        c = self.canvas
        s = self.canvas_size
        mid = s // 2
        # Axes
        c.create_line(0, mid, s, mid, fill="#334466", dash=(3, 3))
        c.create_line(mid, 0, mid, s, fill="#334466", dash=(3, 3))
        # Labels
        c.create_text(s - 8, mid - 10, text="V+", fill=self.TEXT_DIM, font=("Helvetica", 8))
        c.create_text(10, mid - 10, text="V−", fill=self.TEXT_DIM, font=("Helvetica", 8))
        c.create_text(mid + 12, 10, text="A+", fill=self.TEXT_DIM, font=("Helvetica", 8))
        c.create_text(mid + 12, s - 10, text="A−", fill=self.TEXT_DIM, font=("Helvetica", 8))
        # Quadrant labels
        c.create_text(s * 0.75, s * 0.25, text="Happy", fill="#4ecca3", font=("Helvetica", 8))
        c.create_text(s * 0.25, s * 0.25, text="Angry", fill="#e94560", font=("Helvetica", 8))
        c.create_text(s * 0.25, s * 0.75, text="Sad", fill="#6677aa", font=("Helvetica", 8))
        c.create_text(s * 0.75, s * 0.75, text="Calm", fill="#88bbdd", font=("Helvetica", 8))

    def _plot_point(self, valence: float, arousal: float, color: str, tag: str, r: int = 6):
        s = self.canvas_size
        mid = s // 2
        x = mid + valence * (mid - 10)
        y = mid - arousal * (mid - 10)  # y-axis inverted in canvas
        self.canvas.delete(tag)
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=color, outline="", tags=tag)

    # -----------------------------------------------------------------------
    #  Recording Logic
    # -----------------------------------------------------------------------
    def _on_start(self):
        if self.is_recording:
            return
        self.is_recording = True
        self.btn_start.config(state="disabled", bg="#555")
        self.btn_playback.config(state="disabled")
        self.btn_stop_playback.config(state="disabled")
        self.status_label.config(text="Recording...", fg=self.ACCENT)
        self.progress["value"] = 0

        # Run recording in background thread
        threading.Thread(target=self._record_thread, daemon=True).start()

    def _record_thread(self):
        _import_heavy()

        total_samples = SAMPLE_RATE * RECORD_DURATION
        self.audio_data = sd.rec(
            total_samples, samplerate=SAMPLE_RATE, channels=1, dtype="float32"
        )

        # Update progress bar from thread
        steps = 50
        interval = RECORD_DURATION / steps
        import time
        for i in range(steps):
            time.sleep(interval)
            self.root.after(0, self._update_progress, (i + 1) / steps * 100)

        sd.wait()  # block until recording finishes
        self.root.after(0, self._on_recording_done)

    def _update_progress(self, val):
        self.progress["value"] = val

    def _on_recording_done(self):
        self.status_label.config(text="Analyzing...", fg="#f0c040")
        self.progress["value"] = 100
        # Run analysis in background
        threading.Thread(target=self._analyze_thread, daemon=True).start()

    # -----------------------------------------------------------------------
    #  Analysis & Recommendation
    # -----------------------------------------------------------------------
    def _analyze_thread(self):
        import numpy as np

        audio = self.audio_data.flatten()

        # 1. Extract features
        features = extract_features(audio, SAMPLE_RATE)

        # 2. Map to Valence-Arousal
        valence, arousal = features_to_valence_arousal(features)

        # 3. Load music list & recommend
        if not os.path.exists(MUSIC_LIST_PATH):
            self.root.after(0, self._show_error,
                           f"Music list not found:\n{MUSIC_LIST_PATH}\n\n"
                           "Please create music_list.json first.")
            return

        music_list = load_music_list(MUSIC_LIST_PATH)
        best = recommend(valence, arousal, music_list)

        # 4. Update GUI on main thread
        self.root.after(0, self._display_results, valence, arousal, best)

    def _display_results(self, valence, arousal, song):
        quad = get_quadrant_label(valence, arousal)

        self.va_label.config(text=f"Valence: {valence:+.3f}    Arousal: {arousal:+.3f}")
        self.quadrant_label.config(text=f"Quadrant: {quad}")

        # Plot on circumplex
        self._plot_point(valence, arousal, self.ACCENT, "input_pt", r=7)

        if song:
            self.rec_title_label.config(text=f"Song: {song['title']}")
            self.rec_artist_label.config(text=f"Artist: {song['artist']}")
            self.rec_va_label.config(
                text=f"V={song['valence']:+.2f}  A={song['arousal']:+.2f}  "
                     f"| {get_quadrant_label(song['valence'], song['arousal'])}"
            )
            # Plot recommended song point
            self._plot_point(song["valence"], song["arousal"], self.SUCCESS, "rec_pt", r=5)

        self.status_label.config(text="Done ✓", fg=self.SUCCESS)
        self.btn_start.config(state="normal", bg=self.ACCENT)
        self.btn_playback.config(state="normal")
        self.is_recording = False

    # -----------------------------------------------------------------------
    #  Playback Logic
    # -----------------------------------------------------------------------
    def _on_playback(self):
        if self.audio_data is None or self.is_playing:
            return
        _import_heavy()
        self.is_playing = True
        self.btn_playback.config(state="disabled")
        self.btn_stop_playback.config(state="normal")
        self.btn_start.config(state="disabled", bg="#555")
        self.status_label.config(text="Playing back...", fg="#f0c040")
        threading.Thread(target=self._playback_thread, daemon=True).start()

    def _playback_thread(self):
        try:
            sd.play(self.audio_data, samplerate=SAMPLE_RATE)
            sd.wait()
        except Exception:
            pass
        self.root.after(0, self._on_playback_done)

    def _on_playback_done(self):
        self.is_playing = False
        self.btn_playback.config(state="normal")
        self.btn_stop_playback.config(state="disabled")
        self.btn_start.config(state="normal", bg=self.ACCENT)
        self.status_label.config(text="Done ✓", fg=self.SUCCESS)

    def _on_stop_playback(self):
        if not self.is_playing:
            return
        sd.stop()
        # _on_playback_done will be called when the playback thread finishes

    def _show_error(self, msg):
        self.status_label.config(text="Error", fg=self.ACCENT)
        self.btn_start.config(state="normal", bg=self.ACCENT)
        self.is_recording = False
        messagebox.showerror("Error", msg)


# ===========================================================================
#  Entry point
# ===========================================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = MusicEmotionApp(root)
    root.mainloop()
