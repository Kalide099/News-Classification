# AG News Classification (BiLSTM + Streamlit)

This project trains a BiLSTM text classifier on the **AG News** dataset and provides a **Streamlit UI** to test the trained model.

## What’s included

- `train_model.py`: downloads AG News via Hugging Face `datasets`, tokenizes + pads text, trains a BiLSTM, evaluates with `classification_report`, saves artifacts.
- `app.py`: Streamlit UI that **loads the saved artifacts** and predicts a label for user input (no retraining).

## Prerequisites (important)

TensorFlow wheels are not available for all Python versions.

- Use **Python 3.11 (64-bit)** (recommended) or **3.10/3.12**.
- Do **not** use Python 3.14 for TensorFlow (installation will fail).

On Windows, you can check what Python launchers you have with:

```powershell
py -0p
```

## Setup (Windows PowerShell)

From the project folder:

```powershell
cd "c:\Users\Acer\Documents\Mtech files\Third_Sem_Paper_and_Projects\DeepLEXamProject"

# Create a venv using Python 3.11
py -3.11 -m venv .venv

# Upgrade pip
.\.venv\Scripts\python -m pip install --upgrade pip

# Install dependencies
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Train the model

This will download the dataset, train the model, evaluate it, and save artifacts to `artifacts/`.

```powershell
.\.venv\Scripts\python train_model.py
```

After training, you should see:

- Keras training progress per epoch
- `Test Accuracy: ...`
- a `classification_report` (precision / recall / f1-score)

Artifacts saved:

- `artifacts/model.keras`
- `artifacts/tokenizer.pkl`
- `artifacts/label_map.json`
- `artifacts/config.json`

## Run the Streamlit UI

The UI **requires** the artifacts created by training.

```powershell
.\.venv\Scripts\streamlit run app.py
```

If you see “Missing required artifacts…”, run training first:

```powershell
.\.venv\Scripts\python train_model.py
```

## Notes / Troubleshooting

- If dataset download is slow or fails, try again on a stable connection (Hugging Face will cache downloads).
- If you get a TensorFlow install error, verify you are using Python 3.10/3.11/3.12:

```powershell
.\.venv\Scripts\python --version
```
