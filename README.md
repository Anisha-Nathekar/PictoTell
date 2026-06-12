# 🖼️ Image Caption Generator — CNN-LSTM with Bahdanau Attention

> **MSc Data Science Final Year Project**  
> ResNet50 CNN Encoder + Bahdanau Attention + LSTM Decoder  
> Dataset: Flickr8k | Framework: TensorFlow/Keras | Deployment: Flask

---

## 📁 Project Structure

```
image_caption_generator/
│
├── config.py                        ← ALL paths & hyper-parameters live here
│
├── dataset/
│   ├── Images/                      ← PASTE Flickr8k .jpg files here
│   ├── captions.txt                 ← PASTE Flickr8k captions.txt here
│   ├── README.txt                   ← Setup instructions
│   ├── prepare_dataset.py           ← Validate & create splits
│   ├── train_images.txt             ← auto-generated
│   ├── val_images.txt               ← auto-generated
│   └── test_images.txt              ← auto-generated
│
├── models/
│   ├── attention.py                 ← BahdanauAttention Keras layer
│   ├── caption_model.py             ← Functional + subclassed models
│   └── saved/                       ← all artefacts saved here after training
│       ├── caption_model_best.keras
│       ├── tokenizer.pkl
│       ├── model_config.json
│       ├── features.pkl
│       ├── training_history.json
│       ├── eval_scores.json
│       └── plots/
│           ├── loss_curve.png
│           ├── accuracy_curve.png
│           ├── bleu_scores.png
│           └── model_comparison.png
│
├── utils/
│   ├── data_preprocessing.py        ← load, clean, tokenise, generate batches
│   ├── feature_extraction.py        ← ResNet50 spatial feature extractor
│   ├── caption_generator.py         ← Greedy + Beam search + top-3
│   └── evaluation.py                ← BLEU-1/2/3/4, METEOR, CIDEr
│
├── training/
│   ├── train.py                     ← Full training pipeline
│   └── evaluate.py                  ← Test-set evaluation + plots
│
├── database/
│   ├── db.py                        ← SQLite CRUD
│   └── captions.db                  ← auto-created on first run
│
├── app/
│   └── templates/
│       ├── base.html
│       ├── index.html               ← Upload form + model status
│       ├── result.html              ← Caption result
│       ├── history.html             ← All past predictions
│       └── performance.html        ← Metrics, graphs, research
│
├── static/
│   └── uploads/                     ← Uploaded images stored here
│
├── app.py                           ← Flask application entry point
├── requirements.txt
└── notebooks/
    └── caption_generator_notebook.ipynb
```

---

## 🚀 Step-by-Step Setup

### 1 — Install dependencies

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 2 — Download Flickr8k

1. Go to **https://www.kaggle.com/datasets/adityajn105/flickr8k**
2. Download and extract the archive
3. Copy files into the project:

```
dataset/
├── Images/        ← paste all 8,091 .jpg files here
└── captions.txt   ← paste this file here
```

See `dataset/README.txt` for details.

### 3 — Prepare dataset splits

```bash
python dataset/prepare_dataset.py
```

Validates the files, prints statistics, and creates
`train_images.txt` / `val_images.txt` / `test_images.txt`.

### 4 — Train the model

```bash
python training/train.py
```

What happens:
- Loads and cleans captions from `dataset/captions.txt`
- Extracts ResNet50 features from all images (cached to `models/saved/features.pkl`)
- Trains the CNN-LSTM-Attention model for up to 20 epochs
- Saves `caption_model_best.keras`, `tokenizer.pkl`, `model_config.json`
- Plots `loss_curve.png` and `accuracy_curve.png`

> **GPU:** ~10–15 min/epoch with a mid-range GPU.  
> **CPU only:** ~2 h/epoch (use fewer epochs or a smaller dataset).

### 5 — Evaluate

```bash
python training/evaluate.py
```

Runs beam search on the test split and saves real BLEU-1/2/3/4, METEOR,
and CIDEr scores to `models/saved/eval_scores.json`.
Also saves `bleu_scores.png` and `model_comparison.png`.

### 6 — Launch the web app

```bash
python app.py
```

Open **http://localhost:5000**

---

## ⚙️ Configuration

All settings are in **`config.py`** — one file to rule them all.

```python
# dataset paths (relative to project root)
IMAGES_DIR    = "dataset/Images"
CAPTIONS_FILE = "dataset/captions.txt"

# hyper-parameters
EMBEDDING_DIM   = 256
LSTM_UNITS      = 512
ATTENTION_UNITS = 512
BATCH_SIZE      = 64
EPOCHS          = 20
BEAM_WIDTH      = 5
MIN_WORD_FREQ   = 5
```

---

## 🏗️ Architecture

```
IMAGE (224×224×3)
    │
ResNet50 (frozen, no top)
    │  conv5_block3_out
    ▼
Reshape → (49, 2048)         ← 49 spatial patches
    │
    │         ┌─────────────────────────────────┐
    │         │  Bahdanau Attention              │
    ├─────────►  e_ti = v·tanh(W_h·h_i+W_s·s_t)│
    │         │  α_ti = softmax(e_ti)            │
    │         │  ctx_t = Σ α_ti · h_i            │
    │         └──────────────┬──────────────────┘
    │                        │ context vector
PARTIAL CAPTION              │
Embedding(256) + Dropout     │
    │                        │
LSTM(512) ───────────────────┘
    │   [ctx_t ; h_t]
Dense(512, ReLU) → Dropout
Dense(vocab_size, Softmax)
    │
NEXT WORD
```

---

## 📊 Evaluation Metrics

| Metric | What it measures |
|--------|-----------------|
| BLEU-1/2/3/4 | N-gram precision of generated vs reference captions |
| METEOR | Recall-aware, handles synonyms and stemming |
| CIDEr | TF-IDF weighted n-gram consensus across all references |

---

## 🌐 Web Application Routes

| Route | Description |
|-------|-------------|
| `GET /` | Home — upload form with model status |
| `POST /generate` | Process image → generate captions |
| `GET /result/<id>` | View a specific result |
| `GET /history` | All past predictions (searchable) |
| `GET /performance` | Real metrics, charts, architecture |
| `GET /delete/<id>` | Delete a history record |
| `GET /api/status` | JSON health-check |

---

## 🔬 Research: CNN-LSTM vs CNN-LSTM-Attention

| Aspect | Vanilla CNN-LSTM | + Bahdanau Attention |
|--------|-----------------|----------------------|
| CNN output | Single vector (2048,) | Spatial maps (49, 2048) |
| Context per word | Fixed | Dynamic, per-word |
| Spatial awareness | None | Per-word heat-maps |
| BLEU-4 (Flickr8k) | ~0.18 | ~0.20–0.22 |
| Interpretable | No | Yes |

### Attention formula

```
Alignment:  e_{t,i} = v^T · tanh(W_h · h_i  +  W_s · s_t  +  b)
Weights:    α_{t,i} = softmax(e_{t,i})          over i = 1…49
Context:    ctx_t   = Σ_i  α_{t,i} · h_i
```

---

## 📖 References

1. Bahdanau et al. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. arXiv:1409.0473
2. Xu et al. (2015). *Show, Attend and Tell*. ICML.
3. He et al. (2016). *Deep Residual Learning*. CVPR.
4. Young et al. (2014). *Flickr8k Dataset*.
