# utils.py
import os
import torch
import torch.nn as nn
import numpy as np
import pickle

# ==================================================
# Safe Base Directory Setup
# ==================================================
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

MODEL_DIR = os.path.join(BASE_DIR, "models")
METRIC_DIR = os.path.join(BASE_DIR, "metrics")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(METRIC_DIR, exist_ok=True)

# ==================================================
# Utility Functions
# ==================================================
def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"Saved: {path}")

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def reconstruct_dense(model, X):
    """Reconstruct dense (non-sequential) input using an autoencoder."""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32)
        recon = model(X_tensor)
    return recon.cpu().numpy()


def reconstruct_seq(model, X):
    """Reconstruct token sequences using a sequence autoencoder."""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.long)
        output = model(X_tensor)
        if output.ndim == 3:  # logits
            output = torch.argmax(output, dim=-1)
        return output.cpu().numpy()

def reconstruct(model, X, sample: bool = False):
    """
    Reconstruct input using Dense, Conv1D, or VAE autoencoder.
    """
    model.eval()
    with torch.no_grad():
        if not torch.is_tensor(X):
            X_tensor = torch.tensor(X, dtype=torch.float32 if X.ndim == 2 else torch.long)
        else:
            X_tensor = X
        
        # Dense Autoencoder
        if isinstance(model, DenseAutoencoder):
            recon = model(X_tensor.float())
            return recon.cpu().numpy()

        # Conv1D Autoencoder
        elif isinstance(model, Conv1DAutoencoder):
            logits = model(X_tensor.long())
            preds = torch.argmax(logits, dim=-1)
            return preds.cpu().numpy()

        # VAE Autoencoder
        elif isinstance(model, VAEAutoencoder):
            mu, logvar = model.encode(X_tensor.float())
            z = model.reparameterize(mu, logvar) if sample else mu
            recon = model.decode(z)
            return recon.cpu().numpy()

        else:
            raise ValueError(f"Unsupported model type: {type(model).__name__}")

# ==================================================
# Sequence Padding
# ==================================================
def pad_sequences_custom(sequences, max_len=None, padding='post', truncating='post', value=0):
    if not max_len:
        max_len = max(len(seq) for seq in sequences)
    padded = np.full((len(sequences), max_len), value)
    for i, seq in enumerate(sequences):
        if len(seq) > max_len:
            trunc = seq[-max_len:] if truncating=='pre' else seq[:max_len]
        else:
            trunc = seq
        if padding=='pre':
            padded[i, -len(trunc):] = trunc
        else:
            padded[i, :len(trunc)] = trunc
    return padded

# ==================================================
# Non-transformer Autoencoders
# ==================================================
class DenseAutoencoder(nn.Module):
    def __init__(self, input_dim=128, latent_dim=32, dropout=0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, latent_dim),
            nn.LeakyReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LeakyReLU(),
            nn.Linear(64, input_dim),
            nn.Sigmoid()
        )
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------
# 1. LSTM Autoencoder
# ----------------------------
class LSTMAutoencoder(nn.Module):
    def __init__(self, vocab_size, hidden_dim=128, latent_dim=64, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.encoder = nn.LSTM(hidden_dim, latent_dim, batch_first=True)
        self.decoder = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x):
        emb = self.embedding(x)
        _, (h, c) = self.encoder(emb)
        dec_input = h.repeat(1, emb.size(1), 1).permute(1, 0, 2)  # broadcast to seq_len
        dec_out, _ = self.decoder(dec_input)
        return self.output(dec_out)


# ----------------------------
# 2. BiLSTM Autoencoder
# ----------------------------
class BiLSTMAutoencoder(nn.Module):
    def __init__(self, vocab_size, hidden_dim=128, latent_dim=64, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.encoder = nn.LSTM(hidden_dim, latent_dim, batch_first=True, bidirectional=True)
        self.decoder = nn.LSTM(latent_dim * 2, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x):
        emb = self.embedding(x)
        _, (h, c) = self.encoder(emb)
        h_cat = torch.cat([h[-2], h[-1]], dim=-1).unsqueeze(0)  # combine directions
        dec_input = h_cat.repeat(emb.size(1), 1, 1).permute(1, 0, 2)
        dec_out, _ = self.decoder(dec_input)
        return self.output(dec_out)


# ----------------------------
# 3. GRU Autoencoder
# ----------------------------
class GRUAutoencoder(nn.Module):
    def __init__(self, vocab_size, hidden_dim=128, latent_dim=64, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.encoder = nn.GRU(hidden_dim, latent_dim, batch_first=True)
        self.decoder = nn.GRU(latent_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x):
        emb = self.embedding(x)
        _, h = self.encoder(emb)
        dec_input = h.repeat(1, emb.size(1), 1).permute(1, 0, 2)
        dec_out, _ = self.decoder(dec_input)
        return self.output(dec_out)


# ----------------------------
# 4. Seq2Seq with Bahdanau Attention
# ----------------------------
class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim, attn_dim):
        super().__init__()
        self.W1 = nn.Linear(hidden_dim, attn_dim)
        self.W2 = nn.Linear(hidden_dim, attn_dim)
        self.V = nn.Linear(attn_dim, 1)
    
    def forward(self, encoder_outputs, hidden):
        # encoder_outputs: (batch, seq_len, hidden_dim)
        # hidden: (batch, hidden_dim)
        seq_len = encoder_outputs.size(1)
        hidden = hidden.unsqueeze(1).repeat(1, seq_len, 1)
        score = torch.tanh(self.W1(encoder_outputs) + self.W2(hidden))
        attention_weights = F.softmax(self.V(score), dim=1)  # (batch, seq_len, 1)
        context = torch.sum(attention_weights * encoder_outputs, dim=1)  # (batch, hidden_dim)
        return context, attention_weights


class Seq2SeqAttention(nn.Module):
    def __init__(self, vocab_size, hidden_dim=128, latent_dim=64, attn_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.encoder = nn.LSTM(hidden_dim, latent_dim, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim + latent_dim, hidden_dim, batch_first=True)
        self.attn = BahdanauAttention(latent_dim, attn_dim)
        self.output = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x):
        emb = self.embedding(x)
        enc_out, (h, c) = self.encoder(emb)
        # Prepare decoder input with attention
        seq_len = x.size(1)
        dec_input_list = []
        for t in range(seq_len):
            context, _ = self.attn(enc_out, h[-1])
            dec_step_input = emb[:, t, :]  # current timestep embedding
            dec_input_list.append(torch.cat([dec_step_input, context], dim=-1).unsqueeze(1))
        dec_input = torch.cat(dec_input_list, dim=1)
        dec_out, _ = self.decoder(dec_input)
        return self.output(dec_out)



class Conv1DAutoencoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, latent_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv1d(embedding_dim, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.Conv1d(64, latent_dim, kernel_size=3, padding=1),
            nn.LeakyReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.ConvTranspose1d(64, embedding_dim, kernel_size=3, padding=1),
            nn.LeakyReLU()
        )
        
        # Map embeddings back to vocab logits
        self.output_layer = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        if x.ndim == 2:  # [B, L] token IDs
            x = self.embedding(x)  # [B, L, embedding_dim]
        x = x.permute(0, 2, 1)  # [B, embedding_dim, L] for Conv1d
        x_enc = self.encoder(x)
        x_dec = self.decoder(x_enc)
        x_dec = x_dec.permute(0, 2, 1)  # [B, L, embedding_dim]
        logits = self.output_layer(x_dec)  # [B, L, vocab_size]
        return logits

# with the corresponding VAE Loss
class VAEAutoencoder(nn.Module):
    def __init__(self, input_dim=128, latent_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc21 = nn.Linear(128, latent_dim)  # mean
        self.fc22 = nn.Linear(128, latent_dim)  # log-variance
        self.fc3 = nn.Linear(latent_dim, 128)
        self.fc4 = nn.Linear(128, input_dim)
        self.leaky = nn.LeakyReLU()

    def encode(self, x):
        h1 = self.leaky(self.fc1(x))
        mu = self.fc21(h1)
        logvar = self.fc22(h1)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h3 = self.leaky(self.fc3(z))
        return torch.sigmoid(self.fc4(h3))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar
