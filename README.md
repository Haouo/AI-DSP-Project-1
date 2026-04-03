# Music Emotion Recognition & Recommendation System

基於 Russell's Circumplex Model (Valence × Arousal) 的音樂情緒辨識與推薦系統。

## Architecture

```
┌──────────┐    ┌──────────────┐    ┌─────────────────┐    ┌──────────────┐
│ 麥克風錄音 │───▶│ Feature 提取  │───▶│ V/A Mapping     │───▶│ 推薦最近鄰歌曲│
│ (10 sec) │    │ (librosa)    │    │ (heuristic/ML)  │    │ (Euclidean)  │
└──────────┘    └──────────────┘    └─────────────────┘    └──────────────┘
                      │
                      ▼
              spectral_centroid
              rms_energy
              tempo
              spectral_contrast
              chroma
              MFCCs (×13)
              zero_crossing_rate
              spectral_rolloff
```

## Russell's Circumplex Model

```
        Arousal (+)
            │
    Angry   │   Happy
    Tense   │   Excited
            │
 Valence(−)─┼───Valence(+)
            │
    Sad     │   Calm
    Depressed│  Relaxed
            │
        Arousal (−)
```

## Setup

```bash
pip install numpy librosa sounddevice scikit-learn
```

## Usage

### 1. Run the GUI

```bash
python main.py
```

按下 Start Recording，對著麥克風播放/唱一段音樂（10 秒），系統會自動：
- 提取 audio features
- 計算 Valence & Arousal
- 在 Russell's 2D 圖上標記位置
- 從 `music_list.json` 推薦最接近情緒的歌曲

### 2. 用你自己的音樂建立 music list

將音樂檔放在一個資料夾，命名格式建議 `Artist - Title.mp3`，然後：

```bash
python label_music.py /path/to/your/music -o music_list.json
```

這會自動為每首歌計算 Valence/Arousal 並輸出 JSON。

### 3. music_list.json 格式

```json
[
    {
        "title": "Happy",
        "artist": "Pharrell Williams",
        "valence": 0.85,
        "arousal": 0.70,
        "genre": "Pop"
    }
]
```

你也可以手動標注 valence/arousal，每個值範圍 [-1.0, +1.0]。

## 未來升級路線（For Jetson Xavier）

1. **Model Upgrade**: 把 heuristic mapping 換成在 DEAM/PMEmo dataset 上訓練的 regression model
2. **Inference Optimization**: 用 TensorRT 加速 inference on Jetson
3. **Real-time Pipeline**: 把 librosa feature extraction 換成 C++ 實作 (e.g., essentia)
4. **Larger Music DB**: 接 Spotify API 或本地大量 labeled dataset

## File Structure

```
music_emotion_system/
├── main.py            # GUI + 核心 pipeline
├── label_music.py     # 批次標記工具
├── music_list.json    # 預標記的歌曲清單 (範例)
└── README.md
```
