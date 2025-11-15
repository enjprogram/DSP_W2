# train_all.py with correct error for VAE
import os
import sys
import subprocess
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import pandas as pd
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import optuna
from utils import (
    pad_sequences_custom,
    DenseAutoencoder,
    #SeqAutoencoder,
    LSTMAutoencoder,
    BiLSTMAutoencoder,
    GRUAutoencoder,
    Seq2SeqAttention,
    Conv1DAutoencoder,
    VAEAutoencoder,
    save_pickle,
)

# # ===============================
# # Ensure Hugging Face `datasets` installed
# # ===============================
# try:
#     from datasets import load_dataset
# except ImportError:
#     print("Installing Hugging Face `datasets` library...")
#     subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets"])
#     from datasets import load_dataset

import torch
import torch.nn.functional as F


# ============================================================
# HELPER FUNCTION: computer restoration accurcay
# ============================================================
def compute_restoration_accuracy(output, target, *, is_seq=False, is_vae=False, is_conv1d=False):
    if is_vae:
        # VAE: cosine similarity
        return torch.nn.functional.cosine_similarity(
            output.flatten(1), target.flatten(1)
        ).mean().item()

    if is_seq:
        batch_size, seq_len = target.shape
        total_tokens = batch_size * seq_len

        # Remove singleton dimension if present
        if output.dim() == 3 and output.size(1) == 1:
            output = output.squeeze(1)  # now [B*L, vocab]

        # Case 1: flattened output [B*L, vocab]
        if output.dim() == 2 and output.size(0) == total_tokens:
            preds = output.argmax(dim=-1).view(batch_size, seq_len)

        # Case 2: [B, L, vocab]
        elif output.dim() == 3 and output.size(0) == batch_size and output.size(1) == seq_len:
            preds = output.argmax(dim=-1)

        else:
            raise RuntimeError(f"Unexpected output shape for sequence model: {output.shape}")

        correct = (preds == target).float().sum()
        return (correct / total_tokens).item()

    # Dense / Conv1D
    if is_conv1d:
        preds = torch.round(output)
        val_correct = (preds == target).float().sum()
        val_total = torch.numel(target)
        return (val_correct / val_total).item()
    
    # Dense AE: cosine similarity
    return torch.nn.functional.cosine_similarity(output, target).mean().item()



# def compute_restoration_accuracy(output, target, *, is_seq=False, is_vae=False, is_conv1d=False):
#     """
#     Compute restoration accuracy for:
#     - Sequence models (categorical)
#     - Dense / Conv1D autoencoders (continuous)
#     - VAE (continuous)

#     Returns float accuracy value.
#     """

#     # ============================================================
#     # 1. VAE OR CONTINUOUS MODELS → cosine similarity metric
#     # ============================================================
#     if is_vae or is_conv1d or not is_seq:
#         # flatten batch and feature dims except batch
#         out_flat = output.flatten(1)
#         tgt_flat = target.flatten(1)

#         return F.cosine_similarity(out_flat, tgt_flat).mean().item()


#     # ============================================================
#     # 2. SEQUENCE MODELS (categorical)
#     #     LSTM, GRU, BiLSTM, Seq2SeqAttention, Conv1D-Seq
#     # ============================================================
#     # Expected target shape: [B, L]
#     batch_size, seq_len = target.shape
#     total_tokens = batch_size * seq_len

#     # Case A: output shape [B, L, vocab]
#     if output.dim() == 3:
#         preds = output.argmax(dim=-1)

#     # Case B: output flattened [B*L, vocab]
#     elif output.dim() == 2 and output.size(0) == total_tokens:
#         preds = output.argmax(dim=-1).view(batch_size, seq_len)

#     # Unexpected shape
#     else:
#         raise RuntimeError(f"Unexpected output shape for sequence model: {output.shape}")

#     correct = (preds == target).float().sum()
#     acc = (correct / total_tokens).item()
#     return acc


# ===============================
# Paths
# ===============================
models_dir = "models"
logs_dir = "logs"
metrics_dir = "metrics"
data_dir = "data"
os.makedirs(models_dir, exist_ok=True)
os.makedirs(logs_dir, exist_ok=True)
os.makedirs(metrics_dir, exist_ok=True)
os.makedirs(data_dir, exist_ok=True)

# ===============================
# Hyperparameters
# ===============================
N_EPOCHS = 500
BATCH_SIZE = 32
EARLY_STOP_PATIENCE = 5
MIN_LOSS_EPSILON = 1e-5
GRAD_CLIP = 1.0
MAX_WORDS = 2000
MAX_LEN = 50

# ===============================
# Kaggle dataset download
# ===============================
try:
    import kaggle
except ImportError:
    print("Installing Kaggle API...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])

kaggle_dataset = "pratyushpuri/financial-news-market-events-dataset-2025"
print(f"Downloading {kaggle_dataset} from Kaggle...")
os.system(f"kaggle datasets download -d {kaggle_dataset} -p {data_dir} --unzip")

# Load dataset
csv_files = [f for f in os.listdir(data_dir) if f.endswith(".csv")]
if not csv_files:
    raise FileNotFoundError("No CSV file found after unzipping the Kaggle dataset.")
dataset_path = os.path.join(data_dir, csv_files[0])
df = pd.read_csv(dataset_path)
if "Headline" not in df.columns:
    raise KeyError(f"'Headline' column not found in {dataset_path}")
texts = df["Headline"].astype(str).tolist()

# ===============================
# Dense vectorization
# ===============================
from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer(max_features=512)
X_dense = vectorizer.fit_transform(texts).toarray()

import pickle

# ===== Save CountVectorizer =====
with open("models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
print("Saved CountVectorizer to models/vectorizer.pkl")

# ===============================
# Sequence tokenization
# ===============================
from tensorflow.keras.preprocessing.text import Tokenizer

tokenizer_seq = Tokenizer(num_words = MAX_WORDS, oov_token = "<OOV>")
tokenizer_seq.fit_on_texts(texts)

# ===== Save Keras Tokenizer =====
with open("models/tokenizer_seq.pkl", "wb") as f:
    pickle.dump(tokenizer_seq, f)
print("Saved Tokenizer to models/tokenizer_seq.pkl")

X_seq = tokenizer_seq.texts_to_sequences(texts)


# vocab_size for PyTorch CrossEntropyLoss
vocab_size = min(MAX_WORDS, len(tokenizer_seq.word_index) + 1)

# Handle OOV tokens safely
oov_index = tokenizer_seq.word_index[tokenizer_seq.oov_token]
if oov_index >= vocab_size:
    oov_index = vocab_size - 1

# Replace tokens >= vocab_size with OOV index
X_seq = [[token if 0 < token < vocab_size else oov_index for token in seq] for seq in X_seq]

# Pad sequences
X_seq = pad_sequences_custom(X_seq, max_len=MAX_LEN)

# ===============================
# Train/Validation Split
# ===============================
split_idx_dense = int(0.8 * len(X_dense))
X_tr_dense, X_vl_dense = X_dense[:split_idx_dense], X_dense[split_idx_dense:]

split_idx_seq = int(0.8 * len(X_seq))
X_tr_seq, X_vl_seq = X_seq[:split_idx_seq], X_seq[split_idx_seq:]

# Clip tokens to be safe
X_tr_seq = np.clip(X_tr_seq, 0, vocab_size - 1)
X_vl_seq = np.clip(X_vl_seq, 0, vocab_size - 1)

assert np.max(X_tr_seq) < vocab_size
assert np.max(X_vl_seq) < vocab_size

# ===============================
# Training function
# ===============================
def train_autoencoder(
    model,
    X_train,
    X_val,
    model_name="model",
    is_seq=False,
    is_vae=False,
    is_conv1d=False,
    lr=1e-3,
    n_epochs=N_EPOCHS,
    batch_size=BATCH_SIZE,
    writer=None,
    min_loss_epsilon=MIN_LOSS_EPSILON,
    early_stop_patience=EARLY_STOP_PATIENCE,
    grad_clip=GRAD_CLIP,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    # sequence models use CE, dense/conv/VAE use MSE
    criterion = nn.CrossEntropyLoss(ignore_index=0) if is_seq else nn.MSELoss()

    X_train_tensor = torch.tensor(
        X_train,
        dtype=torch.long if is_seq else torch.float32,
        device=device,
    )
    X_val_tensor = torch.tensor(
        X_val,
        dtype=torch.long if is_seq else torch.float32,
        device=device,
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(n_epochs):

        # ============================================================
        # TRAIN
        # ============================================================
        model.train()
        optimizer.zero_grad()

        if is_vae:
            output, mu, logvar = model(X_train_tensor)
            recon_loss = torch.nn.functional.mse_loss(output, X_train_tensor, reduction='sum')
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + kl_loss
        else:
            output = model(X_train_tensor)

            if is_seq:
                output_flat = output.reshape(-1, output.size(-1))
                target_flat = X_train_tensor.reshape(-1)
                loss = criterion(output_flat, target_flat)
            else:
                loss = criterion(output, X_train_tensor)

        # Accuracy (train)
        train_acc = compute_restoration_accuracy(
            output,
            X_train_tensor,
            is_seq=is_seq,
            is_vae=is_vae,
            is_conv1d=is_conv1d,
        )

        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # ============================================================
        # VALIDATION
        # ============================================================
        model.eval()
        with torch.no_grad():

            if is_vae:
                val_output, mu, logvar = model(X_val_tensor)
                recon_loss = torch.nn.functional.mse_loss(val_output, X_val_tensor, reduction='sum')
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                val_loss = recon_loss + kl_loss
            else:
                val_output = model(X_val_tensor)

                if is_seq:
                    val_output_flat = val_output.reshape(-1, val_output.size(-1))
                    val_target_flat = X_val_tensor.reshape(-1)
                    val_loss = criterion(val_output_flat, val_target_flat)
                else:
                    val_loss = criterion(val_output, X_val_tensor)

            # Accuracy (validation)
            val_acc = compute_restoration_accuracy(
                val_output,
                X_val_tensor,
                is_seq=is_seq,
                is_vae=is_vae,
                is_conv1d=is_conv1d,
            )

        # ============================================================
        # LOGGING & EARLY STOPPING
        # ============================================================
        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_loss.item())
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        scheduler.step(val_loss)

        if writer:
            writer.add_scalar(f"{model_name}/Train_Loss", loss.item(), epoch)
            writer.add_scalar(f"{model_name}/Val_Loss", val_loss.item(), epoch)
            writer.add_scalar(f"{model_name}/Train_Acc", train_acc, epoch)
            writer.add_scalar(f"{model_name}/Val_Acc", val_acc, epoch)

        if best_val_loss - val_loss > min_loss_epsilon:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            print(f"[{model_name}] Early stopping at epoch {epoch+1}")
            break

        print(
            f"[{model_name}] Epoch {epoch+1}/{n_epochs} | "
            f"Train Loss: {loss.item():.6f} | Val Loss: {val_loss.item():.6f} | "
            f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}"
        )

    return history

# def train_autoencoder(
#     model,
#     X_train,
#     X_val,
#     model_name="model",
#     is_seq=False,
#     is_vae=False,
#     is_conv1d = False,
#     lr=1e-3,
#     n_epochs=N_EPOCHS,
#     batch_size=BATCH_SIZE,
#     writer=None,
#     min_loss_epsilon=MIN_LOSS_EPSILON,
#     early_stop_patience=EARLY_STOP_PATIENCE,
#     grad_clip=GRAD_CLIP,
# ):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model.to(device)

#     optimizer = AdamW(model.parameters(), lr=lr)
#     scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

#     criterion = nn.CrossEntropyLoss(ignore_index=0) if is_seq else nn.MSELoss()

#     X_train_tensor = torch.tensor(X_train, dtype=torch.long if is_seq else torch.float32, device=device)
#     X_val_tensor = torch.tensor(X_val, dtype=torch.long if is_seq else torch.float32, device=device)

#     # Model name definition
#     is_vae = model_name.lower() == "vae"
#     is_seq = model_name.lower() in ["lstm", "bilstm", "gru", "seq2seqattention"]
#     is_conv1d = model_name.lower() == "conv1d"

#     # History definition
#     history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "model_type": model_name}
    
#     best_val_loss = float("inf")
#     patience_counter = 0

# for epoch in range(n_epochs):

#     # =============================
#     # TRAIN
#     # =============================
#     model.train()
#     optimizer.zero_grad()

#     if is_vae:
#         output, mu, logvar = model(X_train_tensor)
#         recon_loss = nn.functional.mse_loss(output, X_train_tensor, reduction='sum')
#         kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
#         loss = recon_loss + kl_loss

#     else:
#         output = model(X_train_tensor)

#         if is_seq:
#             output_flat = output.reshape(-1, output.size(-1))
#             target_flat = X_train_tensor.reshape(-1)
#             loss = criterion(output_flat, target_flat)
#         else:
#             loss = criterion(output, X_train_tensor)

#     # -------- Restoration Accuracy (TRAIN) using helper --------
#     train_acc = compute_restoration_accuracy(
#         output,
#         X_train_tensor,
#         is_seq=is_seq,
#         is_vae=is_vae,
#         is_conv1d=is_conv1d
#     )

#     # Backprop
#     loss.backward()
#     if grad_clip:
#         nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
#     optimizer.step()

#     # =============================
#     # VALIDATION
#     # =============================
#     model.eval()
#     with torch.no_grad():

#         if is_vae:
#             val_output, mu, logvar = model(X_val_tensor)
#             recon_loss = nn.functional.mse_loss(val_output, X_val_tensor, reduction='sum')
#             kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
#             val_loss = recon_loss + kl_loss

#         else:
#             val_output = model(X_val_tensor)

#             if is_seq:
#                 val_output_flat = val_output.reshape(-1, val_output.size(-1))
#                 val_target_flat = X_val_tensor.reshape(-1)
#                 val_loss = criterion(val_output_flat, val_target_flat)
#             else:
#                 val_loss = criterion(val_output, X_val_tensor)

#         # -------- Restoration Accuracy (VAL) using helper --------
#         val_acc = compute_restoration_accuracy(
#             val_output,
#             X_val_tensor,
#             is_seq=is_seq,
#             is_vae=is_vae,
#             is_conv1d=is_conv1d
#         )


#         # =============================
#         # LOGGING
#         # =============================
#         history["train_loss"].append(loss.item())
#         history["val_loss"].append(val_loss.item())
#         history["train_acc"].append(train_acc)
#         history["val_acc"].append(val_acc)

#         scheduler.step(val_loss)

#         if writer:
#             writer.add_scalar(f"{model_name}/Train_Loss", loss.item(), epoch)
#             writer.add_scalar(f"{model_name}/Val_Loss", val_loss.item(), epoch)
#             if is_seq:
#                 writer.add_scalar(f"{model_name}/Train_Acc", train_acc, epoch)
#                 writer.add_scalar(f"{model_name}/Val_Acc", val_acc, epoch)

#         if best_val_loss - val_loss > min_loss_epsilon:
#             best_val_loss = val_loss
#             patience_counter = 0
#         else:
#             patience_counter += 1

#         if patience_counter >= early_stop_patience:
#             print(f"[{model_name}] Early stopping at epoch {epoch+1}")
#             break

#         msg = f"[{model_name}] Epoch {epoch+1}/{n_epochs} | Train Loss: {loss.item():.6f} | Val Loss: {val_loss.item():.6f}"
#         if train_acc is not None:
#             msg += f" | Train Acc: {train_acc*100:.2f}%"
#         if val_acc is not None:
#             msg += f" | Val Acc: {val_acc*100:.2f}%"

#         print(msg)

#     return history


# def train_autoencoder(
#     model,
#     X_train,
#     X_val,
#     model_name="model",
#     is_seq=False,
#     is_vae=False,          # flag for VAE
#     lr=1e-3,
#     n_epochs=N_EPOCHS,
#     batch_size=BATCH_SIZE,
#     writer=None,
#     min_loss_epsilon=MIN_LOSS_EPSILON,
#     early_stop_patience=EARLY_STOP_PATIENCE,
#     grad_clip=GRAD_CLIP,
# ):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model.to(device)

#     optimizer = AdamW(model.parameters(), lr=lr)
#     scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

#     criterion = nn.CrossEntropyLoss(ignore_index=0) if is_seq else nn.MSELoss()

#     X_train_tensor = torch.tensor(X_train, dtype=torch.long if is_seq else torch.float32, device=device)
#     X_val_tensor = torch.tensor(X_val, dtype=torch.long if is_seq else torch.float32, device=device)

#     history = {"train_loss": [], "val_loss": []}
#     best_val_loss = float("inf")
#     patience_counter = 0

#     for epoch in range(n_epochs):
#         model.train()
#         optimizer.zero_grad()

#         if is_vae:
#             output, mu, logvar = model(X_train_tensor)
#             recon_loss = nn.functional.mse_loss(output, X_train_tensor, reduction='sum')
#             kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
#             loss = recon_loss + kl_loss
#         else:
#             output = model(X_train_tensor)
#             if is_seq:
#                 output_flat = output.reshape(-1, output.size(-1))
#                 target_flat = X_train_tensor.reshape(-1)
#                 loss = criterion(output_flat, target_flat)
#             else:
#                 loss = criterion(output, X_train_tensor)

#         loss.backward()
#         if grad_clip:
#             nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
#         optimizer.step()

#         # Validation
#         model.eval()
#         with torch.no_grad():
#             if is_vae:
#                 val_output, mu, logvar = model(X_val_tensor)
#                 recon_loss = nn.functional.mse_loss(val_output, X_val_tensor, reduction='sum')
#                 kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
#                 val_loss = recon_loss + kl_loss
#             else:
#                 val_output = model(X_val_tensor)
#                 if is_seq:
#                     val_output_flat = val_output.reshape(-1, val_output.size(-1))
#                     val_target_flat = X_val_tensor.reshape(-1)
#                     val_loss = criterion(val_output_flat, val_target_flat)
#                 else:
#                     val_loss = criterion(val_output, X_val_tensor)

#         history["train_loss"].append(loss.item())
#         history["val_loss"].append(val_loss.item())

#         scheduler.step(val_loss)

#         if writer:
#             writer.add_scalar(f"{model_name}/Train_Loss", loss.item(), epoch)
#             writer.add_scalar(f"{model_name}/Val_Loss", val_loss.item(), epoch)

#         if best_val_loss - val_loss > min_loss_epsilon:
#             best_val_loss = val_loss
#             patience_counter = 0
#         else:
#             patience_counter += 1

#         if patience_counter >= early_stop_patience:
#             print(f"[{model_name}] Early stopping at epoch {epoch+1}")
#             break

#         print(f"[{model_name}] Epoch {epoch+1}/{n_epochs} | Train Loss: {loss.item():.6f} | Val Loss: {val_loss.item():.6f}")

#     return history

# ===============================
# Optuna objective
# ===============================
def optuna_objective(trial, model_class, X_train, X_val, is_seq=False, vocab_size=None):
    latent_dim = trial.suggest_int("latent_dim", 32, 256)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    hidden_dim = trial.suggest_int("hidden_dim", 64, 256)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)

    kwargs = {"latent_dim": latent_dim}
    if is_seq:
        kwargs["hidden_dim"] = hidden_dim
        kwargs["vocab_size"] = vocab_size
        kwargs["dropout"] = dropout

    model = model_class(**kwargs)
    history = train_autoencoder(model, X_train, X_val, is_seq=is_seq)
    return min(history["val_loss"])



# Training and history

# ===============================
# TensorBoard Writer
# ===============================
writer = SummaryWriter(log_dir=logs_dir)

# Store history + model references
all_histories = {}

# ===============================
# Helper: Train + Save Model
# ===============================
def train_and_save(model, model_name, X_train, X_val, *,
                   is_seq=False, is_vae=False, is_conv1d=False):

    print(f"\n===== Training {model_name} =====")

    history = train_autoencoder(
        model,
        X_train,
        X_val,
        model_name=model_name,
        is_seq=is_seq,
        is_vae=is_vae,
        is_conv1d=is_conv1d,
        writer=writer
    )

    # Store for summary
    all_histories[model_name] = history

    # Save model weights
    model_path = os.path.join(models_dir, f"{model_name.lower()}_autoencoder.pt")
    torch.save(model.state_dict(), model_path)

    # Save history
    history_path = os.path.join(metrics_dir, f"{model_name.lower()}_history.pkl")
    save_pickle(history, history_path)

    print(f"Saved {model_name} model + history.")
    return history


# ===============================
# Dense Autoencoder (Non-Seq)
# ===============================
dense_model = DenseAutoencoder(input_dim=X_tr_dense.shape[1], latent_dim=128)
train_and_save(dense_model, "Dense", X_tr_dense, X_vl_dense, is_seq=False, is_vae=False)


# ===============================
# Sequence Models
# ===============================
seq_models = {
    "LSTM": LSTMAutoencoder,
    "BiLSTM": BiLSTMAutoencoder,
    "GRU": GRUAutoencoder,
    "Seq2SeqAttention": Seq2SeqAttention,
}

for name, cls in seq_models.items():
    model = cls(vocab_size=vocab_size, hidden_dim=128, latent_dim=64)
    train_and_save(model, name, X_tr_seq, X_vl_seq, is_seq=True)


# ===============================
# Conv1D Sequence Autoencoder
# ===============================
conv_model = Conv1DAutoencoder(vocab_size=vocab_size, latent_dim=64)
train_and_save(conv_model, "Conv1D", X_tr_seq, X_vl_seq, is_seq=True, is_conv1d=True)


# ===============================
# VAE Autoencoder (Dense)
# ===============================
vae_model = VAEAutoencoder(input_dim=X_tr_dense.shape[1], latent_dim=64)
train_and_save(vae_model, "VAE", X_tr_dense, X_vl_dense, is_seq=False, is_vae=True)


writer.close()
print("\nTraining complete. All models saved with metrics.")


# Models and metrics summary
import pandas as pd
from utils import load_pickle

print("\n==============================")
print("Model Metrics Summary")
print("==============================")

metric_files = [f for f in os.listdir(metrics_dir) if f.endswith("_history.pkl")]

summary_data = []

for f in metric_files:
    history = load_pickle(os.path.join(metrics_dir, f))

    model_name = f.replace("_history.pkl", "").capitalize()

    train_loss_min = min(history.get("train_loss", [])) if history.get("train_loss") else None
    val_loss_min = min(history.get("val_loss", [])) if history.get("val_loss") else None
    train_acc_mean = np.mean(history["train_acc"]) if "train_acc" in history and len(history["train_acc"]) else None
    val_acc_mean = np.mean(history["val_acc"]) if "val_acc" in history and len(history["val_acc"]) else None

    summary_data.append({
        "Model": model_name,
        "Best Train Loss": train_loss_min,
        "Best Val Loss": val_loss_min,
        "Avg Train Acc": train_acc_mean,
        "Avg Val Acc": val_acc_mean,
    })

summary_df = pd.DataFrame(summary_data).sort_values("Best Val Loss", ascending=True).round(6)

print(summary_df.to_string(index=False))

summary_path = os.path.join(metrics_dir, "summary_metrics.csv")
summary_df.to_csv(summary_path, index=False)
print(f"\nSaved model performance summary to {summary_path}")
