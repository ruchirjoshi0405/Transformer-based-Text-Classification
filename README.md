# Transformer-based Text Classification

A transformer encoder for **three-class sentiment classification** (Negative, Positive, Neutral) of product reviews, with a Streamlit web app for trying it out interactively.

The model is a custom deep learning transformer built from scratch in this repo (`models/`), including the multi-head self-attention layers, rather than loaded from a pretrained checkpoint. It was trained on over **400,000 real-world review samples** and reaches **88% test accuracy** on sentiment classification. The `bert-base-uncased` tokenizer from Hugging Face is used to turn text into token IDs.

## Features

- Encoder-based transformer classifier trained on review text
- Three sentiment classes: **Negative**, **Positive**, **Neutral**
- Class-weighted cross-entropy loss to handle class imbalance
- Early stopping, with the best checkpoint (lowest validation loss) saved automatically
- Command-line prediction script
- Streamlit UI showing the predicted label, per-class confidence scores and a bar chart

## Project structure

```
.
├── models/             # Transformer model definition (build_transformer)
├── utils/              # Dataset utilities (AmazonReviewDataset)
├── config.py           # Paths, model hyperparameters, training settings
├── train.py            # Train and validate the model, save the best checkpoint
├── test.py             # Evaluation script
├── predict.py          # Run sentiment prediction on example sentences
├── frontend.py         # Streamlit web app
├── gpucheck.py         # Quick check that a GPU is available
├── datas.ipynb         # Data exploration / preparation notebook
├── test.ipynb          # Testing notebook
└── final project.pdf   # Project report
```

## Model and configuration

All settings live in `config.py`.

| Setting | Value |
| --- | --- |
| Tokenizer | `bert-base-uncased` |
| Source vocab size | 36,000 |
| Max sequence length | 256 |
| Model dimension (`D_MODEL`) | 256 |
| Encoder layers | 3 |
| Attention heads | 8 |
| Feed-forward size | 1024 |
| Dropout | 0.3 |
| Output classes | 3 |
| Batch size | 128 |
| Epochs | 10 (max) |
| Learning rate | 3e-4 (Adam) |
| Early stopping patience | 3 epochs |
| Loss | Weighted cross-entropy |

**How classification works:** the review is tokenized and passed through the transformer encoder. The output at the first token position (`[CLS]`) is passed through a projection layer to produce logits for the three classes.

**Label mapping:** `0 = Negative`, `1 = Positive`, `2 = Neutral`

## Getting started

### Prerequisites

- Python 3.8+
- A CUDA-capable GPU is recommended (`DEVICE = "cuda"` in `config.py`). Training falls back to CPU if CUDA is unavailable.

### Installation

```bash
git clone https://github.com/ruchirjoshi0405/Transformer-based-Text-Classification.git
cd Transformer-based-Text-Classification

pip install torch transformers streamlit pandas numpy nltk scikit-learn matplotlib seaborn jupyter
```

To confirm your GPU is detected:

```bash
python gpucheck.py
```

### Data

`config.py` expects CSV files at:

```
data/train_balanced.csv   # training data
data/test.csv             # validation / test data
```

The dataset consists of over 400,000 real-world review samples stored as CSV files. Preprocessing (cleaning and tokenization) and exploration are done in `datas.ipynb`. Place your data in a `data/` folder at the project root.

## Usage

### Train

```bash
python train.py
```

Each epoch prints the training loss, validation loss and validation accuracy. Whenever validation loss improves, the model is saved to `transformer_model.pth`. Training stops early if validation loss does not improve for 3 consecutive epochs.

### Evaluate

```bash
python test.py
```

### Predict from the command line

```bash
python predict.py
```

This loads `transformer_model.pth` and prints logits, class probabilities and the predicted sentiment for a few sample sentences. Edit the `test_reviews` list in `predict.py` to try your own text.

### Launch the web app

```bash
streamlit run frontend.py
```

Type a sentence, click **Analyze Sentiment**, and the app shows the predicted sentiment along with confidence scores for each class.

> The web app and `predict.py` both need a trained `transformer_model.pth` in the project root, so run `train.py` first.

## Results

The model achieves **88% test accuracy** on sentiment classification. See `final project.pdf` for the full write-up.

_Optional: add per-class precision/recall/F1 and a confusion matrix here._

## Tech stack

- Python, [PyTorch](https://pytorch.org/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers) (BERT tokenizer)
- NLTK, Scikit-learn, Pandas, NumPy
- Jupyter Notebook, Matplotlib, Seaborn
- [Streamlit](https://streamlit.io/) (web app)
- CSV datasets
