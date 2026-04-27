# LLM_training

<img width="821" height="498" alt="image" src="https://github.com/user-attachments/assets/9ed8aef6-dc0e-442f-8cac-44dae54b87fb" />

# 🚀 GPT Text Generator (From Scratch)

A complete **Transformer-based Language Model** built from scratch using PyTorch, with a **desktop GUI** for real-time text generation.

---

# 🧠 What This Project Does

This project:

* Trains a **GPT-style language model**
* Learns patterns from text data
* Generates human-like text from a prompt
* Provides a **desktop interface** to interact with the model

---

# 🖥️ GUI Overview (What You’re Seeing)

## 🔹 1. Model Section (Top Left)

**Path Field**

* Shows the path of your trained model file (`.pt`)

**Browse Button**

* Select your trained model manually

**Load Model**

* Loads the model into memory

**Model Info (below button)**

```text
6.8M params | cpu
Layers: 2, d_model: 128, heads: 4
seq_len: 64, val_loss: 10.85, step: 50
```

**Meaning:**

* `6.8M params` → model size (smaller = faster, less accurate)
* `Layers` → number of transformer blocks
* `d_model` → embedding size
* `heads` → attention heads
* `val_loss` → validation loss (lower is better)

---

## 🔹 2. Prompt Section

```text
Once upon a time
```

* This is the **input text**
* The model will continue writing from this

👉 Example:

```text
Input:  Once upon a time
Output: Once upon a time there was a king...
```

---

## 🔹 3. Parameters Section (Control Behavior)

### 🎯 Max Tokens

* Max number of words/tokens to generate
* Example: `200`

---

### 🌡️ Temperature

* Controls randomness

| Value | Behavior          |
| ----- | ----------------- |
| 0.2   | Very predictable  |
| 0.7   | Balanced          |
| 1.2+  | Creative / random |

---

### 🔢 Top-K

* Limits choices to top K probable words

| Value | Effect       |
| ----- | ------------ |
| 0     | No limit     |
| 5     | Very strict  |
| 50    | More diverse |

---

### 📊 Top-P (Nucleus Sampling)

* Chooses words based on cumulative probability

| Value | Effect       |
| ----- | ------------ |
| 0.9   | Balanced     |
| 0.7   | Focused      |
| 1.0   | No filtering |

---

### ⚙️ Mode

* **Sample** → creative generation
* **Greedy** → always picks highest probability (boring but stable)

---

### 🎲 Seed

* Controls randomness
* Same seed = same output

---

### 🎛️ Preset

* Predefined parameter combinations (e.g., Balanced)

---

## 🔹 4. Generate / Stop Buttons

* **Generate** → starts text generation
* **Stop** → stops generation immediately

---

## 🔹 5. Output Area (Right Side)

This is where generated text appears:

```text
[Model loaded: latest.pt 6.8M params]
Once upon a time murderous Egyptian transformation...
```

### What’s happening:

* Model generates **one token at a time**
* Text appears in real-time (streaming)

---

# ⚠️ Why Output Looks Weird?

You might see:

```text
"murderous Egyptian transformationecided monries..."
```

### Reason:

* Model is **small (6.8M parameters)**
* Trained for **very few steps (step 50)**
* Not enough data/training

👉 Fix:

* Train longer (more steps)
* Use larger model (100M+ params)
* Better dataset

---

# 🏗️ Architecture Behind This

```text
Text Data
   ↓
Tokenizer (GPT-2 BPE)
   ↓
Transformer Model
   ↓
Next Token Prediction
   ↓
Generated Text
```

---

# ⚡ Features

* ✅ GPT-style Transformer (from scratch)
* ✅ GPU support (CUDA)
* ✅ Mixed precision training
* ✅ Real-time token streaming
* ✅ Temperature / Top-K / Top-P sampling
* ✅ Desktop GUI (Tkinter)

---

# 📦 Project Structure

```text
llm-project/
│
├── data/                # dataset
├── models/              # saved models
├── scripts/
│   ├── model.py         # GPT architecture
│   ├── train.py         # training loop
│   ├── generate.py      # inference
│   └── gui.py           # desktop UI
│
├── requirements.txt
└── README.md
```

---

# ▶️ How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train model
python scripts/train.py

# 3. Launch GUI
python scripts/gui.py
```

---

# 📈 Future Improvements

* Larger model (100M+ params)
* Better dataset (Wikipedia full)
* Chat-style memory
* Web UI (Streamlit/React)
* Fine-tuning

---
* 📊 **Architecture diagram for GitHub**
<img width="1650" height="3458" alt="mermaid-diagram" src="https://github.com/user-attachments/assets/26029101-6fb0-4f71-80f5-95a76d3347b4" />

