# predict_latent.py
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import umap
except ImportError:
    umap = None


# ===============================
# Load Model Helper
# ===============================
# predict_latent.py
import os
import torch
import pickle
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from utils import (
    DenseAutoencoder,
    Conv1DAutoencoder,
    VAEAutoencoder,
    LSTMAutoencoder,
    BiLSTMAutoencoder,
    GRUAutoencoder,
    Seq2SeqAttention,
    load_pickle
)

MODELS_DIR = "models" 

# Maximum sequence length for LSTM inputs
MAX_LEN = 100 

# ===============================
# Load Tokenizer and Vectorizer
# ===============================
def load_tokenizer_vectorizer(models_dir=MODELS_DIR):
    tokenizer_path = os.path.join(models_dir, "tokenizer_seq.pkl")
    vectorizer_path = os.path.join(models_dir, "vectorizer.pkl")

    tokenizer_seq = None
    vectorizer = None

    if os.path.exists(tokenizer_path):
        with open(tokenizer_path, "rb") as f:
            tokenizer_seq = pickle.load(f)
    else:
        print("Tokenizer not found. Sequence models will not work!")

    if os.path.exists(vectorizer_path):
        with open(vectorizer_path, "rb") as f:
            vectorizer = pickle.load(f)
    else:
        print("Vectorizer not found. Dense/VAE/Conv1D models will not work!")

    return tokenizer_seq, vectorizer


# ===============================
# Load Model + Assets
# ===============================
def load_model(model_type, input_dim=100, latent_dim=32, vocab_size=5000, checkpoint=None):
    """
    Load model, tokenizer, and vectorizer.
    Returns actual tokenizer/vectorizer if present, None otherwise.
    """
    model_type = model_type.lower().strip()

    # -------------------------
    # Model Construction
    # -------------------------
    if model_type == "dense":
        model = DenseAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "conv1d":
        model = Conv1DAutoencoder(vocab_size=vocab_size, latent_dim=latent_dim)
    elif model_type == "vae":
        model = VAEAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "lstm":
        model = LSTMAutoencoder(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "bilstm":
        model = BiLSTMAutoencoder(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "gru":
        model = GRUAutoencoder(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "seq2seqattention":
        model = Seq2SeqAttention(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.model_type = model_type
    model.latent_dim = latent_dim
    model.eval()

    # -------------------------
    # Load Checkpoint
    # -------------------------
    if checkpoint is None:
        checkpoint = os.path.join(MODELS_DIR, f"{model_type}_autoencoder.pt")

    if os.path.exists(checkpoint):
        try:
            ckpt = torch.load(checkpoint, map_location="cpu")
            model_state = model.state_dict()
            compatible = {k: v for k, v in ckpt.items() if k in model_state and model_state[k].shape == v.shape}
            model_state.update(compatible)
            model.load_state_dict(model_state)
        except Exception as e:
            print(f"Error loading checkpoint: {e}. Using random weights.")
    else:
        print(f"No checkpoint found at {checkpoint}. Using random weights.")

    return model


def load_model_and_assets(model_type, input_dim=100, latent_dim=32, vocab_size=5000, checkpoint=None):
    """
    Load model, tokenizer, and vectorizer.
    Returns actual tokenizer/vectorizer if present, None otherwise.
    """
    model_type = model_type.lower().strip()

    # -------------------------
    # Model Construction
    # -------------------------
    if model_type == "dense":
        model = DenseAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "conv1d":
        model = Conv1DAutoencoder(vocab_size=vocab_size, latent_dim=latent_dim)
    elif model_type == "vae":
        model = VAEAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "lstm":
        model = LSTMAutoencoder(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "bilstm":
        model = BiLSTMAutoencoder(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "gru":
        model = GRUAutoencoder(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "seq2seqattention":
        model = Seq2SeqAttention(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.model_type = model_type
    model.latent_dim = latent_dim
    model.eval()

    # -------------------------
    # Load Checkpoint
    # -------------------------
    if checkpoint is None:
        checkpoint = os.path.join(MODELS_DIR, f"{model_type}_autoencoder.pt")

    if os.path.exists(checkpoint):
        try:
            ckpt = torch.load(checkpoint, map_location="cpu")
            model_state = model.state_dict()
            compatible = {k: v for k, v in ckpt.items() if k in model_state and model_state[k].shape == v.shape}
            model_state.update(compatible)
            model.load_state_dict(model_state)
        except Exception as e:
            print(f"Error loading checkpoint: {e}. Using random weights.")
    else:
        print(f"No checkpoint found at {checkpoint}. Using random weights.")

    # -------------------------
    # Load Tokenizer / Vectorizer
    # -------------------------
    tokenizer_seq, vectorizer = load_tokenizer_vectorizer(MODELS_DIR)

    return model, tokenizer_seq, vectorizer


# ===============================
# Convert Tokens → Text
# ===============================
def tokens_to_text(token_ids, idx2word):
    if isinstance(token_ids[0], (list, np.ndarray, torch.Tensor)):
        # batch of sequences
        texts = []
        for seq in token_ids:
            words = [idx2word.get(int(t), "<UNK>") for t in seq]
            texts.append(" ".join(words))
        return texts
    else:
        return " ".join([idx2word.get(int(t), "<UNK>") for t in token_ids])


# # ===============================
# # Reconstruct Input
# # ===============================
# def get_latent_and_recon(model, X, tokenizer=None, device='cpu'):
#     """
#     Get latent vectors and reconstructed output from various autoencoder models, including Seq2SeqAttention.
#     """
#     model.eval()
#     model.to(device)

#     # Convert input to tensor
#     if isinstance(X, torch.Tensor):
#         X_tensor = X.to(device)
#     else:
#         X_tensor = torch.tensor(
#             X,
#             dtype=torch.float32 if len(X.shape) > 1 and not isinstance(model, (LSTMAutoencoder, BiLSTMAutoencoder, GRUAutoencoder, Seq2SeqAttention)) else torch.long,
#             device=device
#         )

#     latent = None
#     recon_ids = None

#     with torch.no_grad():
#         # --- VAE Autoencoder ---
#         if isinstance(model, VAEAutoencoder):
#             x_recon, mu, logvar = model(X_tensor)
#             latent = mu
#             recon_ids = (x_recon > 0.5).long()

#         # --- Dense Autoencoder ---
#         elif isinstance(model, DenseAutoencoder):
#             latent = model.encoder(X_tensor)
#             x_recon = model.decoder(latent)
#             recon_ids = x_recon

#         # --- Seq2SeqAttention ---
#         elif isinstance(model, Seq2SeqAttention):
#             emb = model.embedding(X_tensor)
#             enc_out, (h, c) = model.encoder(emb)
#             latent = h[-1]  # last hidden state of encoder
#             # Reconstruct text
#             x_recon = model(X_tensor)  # logits [B, L, vocab_size]
#             recon_ids = torch.argmax(x_recon, dim=-1)

#         # --- Other sequence models (LSTM, BiLSTM, GRU, Conv1D) ---
#         else:
#             x_recon = model(X_tensor)
#             if x_recon.ndim == 3:
#                 recon_ids = torch.argmax(x_recon, dim=-1)
#             # latent vector extraction
#             if hasattr(model, 'encoder'):
#                 try:
#                     emb = model.embedding(X_tensor)
#                     if isinstance(model.encoder, nn.LSTM):
#                         _, (h, _) = model.encoder(emb)
#                     elif isinstance(model.encoder, nn.GRU):
#                         _, h = model.encoder(emb)
#                     else:
#                         h = None
#                     if h is not None:
#                         if h.ndim == 3:  # (num_layers * num_directions, batch, hidden)
#                             latent = h[-1] if h.shape[0] == 1 else h.transpose(0,1).reshape(X_tensor.size(0), -1)
#                         else:
#                             latent = h
#                 except:
#                     latent = None

#     # Convert IDs to text if tokenizer is provided
#     recon_text = None
#     if tokenizer is not None and recon_ids is not None:
#         recon_text = []
#         for seq in recon_ids.cpu().numpy():
#             recon_text.append(tokenizer.decode(seq, skip_special_tokens=True))

#     return latent, recon_text

# import torch
# import torch.nn.functional as F
# import numpy as np


# ===============================
# Pad Sequences
# ===============================
def pad_sequences_custom(sequences, max_len=None, padding='post', truncating='post', value=0):
    if not sequences:
        return np.array([])

    if max_len is None:
        max_len = max(len(seq) for seq in sequences)

    padded = np.full((len(sequences), max_len), fill_value=value, dtype=np.int32)

    for i, seq in enumerate(sequences):
        if len(seq) > max_len:
            trunc = seq[-max_len:] if truncating == 'pre' else seq[:max_len]
        else:
            trunc = seq
        if padding == 'pre':
            padded[i, -len(trunc):] = trunc
        else:
            padded[i, :len(trunc)] = trunc

    return padded

def reconstruct(model, X_tensor, tokenizer_seq=None, vectorizer=None, device='cpu'):
    """
    Unified reconstruction function for all autoencoder types.
    Supports: Dense, Conv1D, VAE, LSTM, GRU, BiLSTM, Seq2SeqAttention.
    """

    model.eval()
    X_tensor = X_tensor.to(device)

    with torch.no_grad():

        # ----------------------------
        # 1) Dense Autoencoder
        # ----------------------------
        if isinstance(model, DenseAutoencoder):
            # X_tensor is already a float tensor of shape (1, n_features)
            first_layer = next((l for l in model.encoder if isinstance(l, torch.nn.Linear)), None)
            if first_layer is None:
                raise ValueError("Encoder has no Linear layer!")
            
            expected_features = first_layer.in_features
            current_features = X_tensor.shape[1]
        
            # Adjust X_tensor size
            if current_features > expected_features:
                X_tensor = X_tensor[:, :expected_features]
            elif current_features < expected_features:
                pad_width = expected_features - current_features
                X_tensor = torch.cat([X_tensor, torch.zeros((X_tensor.shape[0], pad_width), device=X_tensor.device)], dim=1)
        
            # Run model
            with torch.no_grad():
                latent = model.encoder(X_tensor)
                reconstructed_tensor = model.decoder(latent)
        
            # Convert back to numpy for vectorizer
            recon_np = reconstructed_tensor.cpu().numpy()
            # Clip negatives to 0, because CountVectorizer cannot have negatives
            recon_np = np.clip(recon_np, 0, None)
        
            # Map back to words
            reconstructed_text_list = vectorizer.inverse_transform(recon_np)
            # Join into single string
            reconstructed_text = " ".join(reconstructed_text_list[0])
        
            return latent.cpu(), reconstructed_text




        # ------------------------------------------------------------
        # 2) Conv1D Autoencoder
        # ------------------------------------------------------------

        # ------------------------------------------------------------
        # 2) Conv1D Autoencoder: working as itis already
        # ------------------------------------------------------------
        elif isinstance(model, Conv1DAutoencoder):
            # Ensure input has shape (batch, channels, seq_len)
            if X_tensor.dim() == 2:  # (batch, seq_len)
                X_tensor_conv = X_tensor.unsqueeze(1)  # (batch, 1, seq_len)
        
                # Get expected in_channels from first Conv1d layer
                if isinstance(model.encoder, nn.Sequential):
                    first_conv = next((layer for layer in model.encoder if isinstance(layer, nn.Conv1d)), None)
                    if first_conv is None:
                        raise ValueError("No Conv1d layer found in encoder Sequential")
                    in_channels = first_conv.in_channels
                else:
                    in_channels = model.encoder.conv1.in_channels
        
                # Repeat channels if needed
                if in_channels != 1:
                    X_tensor_conv = X_tensor_conv.repeat(1, in_channels, 1)
            else:
                X_tensor_conv = X_tensor
        
            # Encode
            latent = model.encoder(X_tensor_conv)
        
            # Decode
            recon = model.decoder(latent)
        
            # Flatten to (batch, features)
            recon_np = recon.view(recon.size(0), -1).cpu().detach().numpy()
        
            # Match vectorizer feature size
            if vectorizer is not None:
                expected_features = len(vectorizer.vocabulary_)
                current_features = recon_np.shape[1]
        
                if current_features > expected_features:
                    recon_np = recon_np[:, :expected_features]  # truncate
                elif current_features < expected_features:
                    pad_width = expected_features - current_features
                    recon_np = np.pad(recon_np, ((0,0),(0,pad_width)), 'constant')
        
                texts = vectorizer.inverse_transform(recon_np)
                reconstructed_texts = [" ".join(t) for t in texts]
            else:
                reconstructed_texts = recon_np.tolist()
        
            return latent.cpu().detach().numpy(), reconstructed_texts




        # ----------------------------
        # 3) VAE Autoencoder
        # ----------------------------
        elif isinstance(model, VAEAutoencoder):
            if vectorizer is None:
                st.error("Vectorizer not loaded for VAE model.")
                st.stop()
        
            # Vectorize input
            X = vectorizer.transform([user_text]).toarray()  # (1, n_features)
        
            # Match encoder input size
            # Replace 'fc1' with your actual first Linear layer name if different
            expected_features = model.fc1.in_features
            current_features = X.shape[1]
        
            if current_features > expected_features:
                X = X[:, :expected_features]        # truncate
            elif current_features < expected_features:
                pad_width = expected_features - current_features
                X = np.pad(X, ((0, 0), (0, pad_width)), 'constant')  # pad
        
            # Convert to tensor
            X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        
            # Encode and reconstruct
            mu, logvar = model.encode(X_tensor)
            recon, _, _ = model(X_tensor)
        
            latent_vec = mu.cpu().numpy()
            recon_np = recon.cpu().numpy()
        
            if vectorizer is not None:
                texts = vectorizer.inverse_transform(recon_np)
                reconstructed_text = [" ".join(t) for t in texts]
            else:
                reconstructed_text = recon_np.tolist()
        
            # Display results
            st.subheader("Latent Representation")
            st.json(latent_vec.tolist())
        
            st.subheader("Reconstructed Text")
            if isinstance(reconstructed_text, list):
                st.write(reconstructed_text[0])
            else:
                st.write(reconstructed_text)

        # ----------------------------
        # Seq2SeqAttention
        # ----------------------------

        elif isinstance(model, Seq2SeqAttention):
        
            with torch.no_grad():
                # Encode input
                emb = model.embedding(X_tensor)                      # (1, seq_len, 128)
                enc_out, (h, c) = model.encoder(emb)                 # (1, seq_len, 64)
                latent = h[-1]                                       # (1, 64)
        
            # Setup decoder
            max_len = X_tensor.size(1)
            generated_ids = []
        
            # Start token
            start_id = tokenizer_seq.word_index.get("<start>", 1)
            end_id   = tokenizer_seq.word_index.get("<end>", 2)
            current_token = torch.tensor([[start_id]], device=device)  # (1, 1)
        
            with torch.no_grad():
                hidden_state = None   # LSTM hidden tuple
        
                for t in range(max_len):
        
                    # Embed last predicted token
                    dec_emb = model.embedding(current_token)         # (1, 1, 128)
        
                    # Attention context
                    context, _ = model.attn(enc_out, latent)         # (1, 64)
        
                    # Decoder input = concat(embedding, context)
                    dec_input = torch.cat([dec_emb.squeeze(1), context], dim=-1)
                    dec_input = dec_input.unsqueeze(1)               # (1, 1, 192)
        
                    # Decode step
                    dec_out, hidden_state = model.decoder(dec_input, hidden_state)
                    logits = model.output(dec_out)                   # (1, 1, vocab)
        
                    # Pick top1 word
                    token_id = torch.argmax(logits, dim=-1).item()
                    generated_ids.append(token_id)
        
                    # Stop if <end>
                    if token_id == end_id:
                        break
        
                    # Next step uses predicted token
                    current_token = torch.tensor([[token_id]], device=device)
        
            # Convert predicted IDs → text
            if tokenizer_seq:
                text = tokenizer_seq.sequences_to_texts([generated_ids])[0]
            else:
                text = generated_ids
        
            return latent.cpu().numpy(), text



        # ----------------------------
        # 4) Sequence models (LSTM / GRU / BiLSTM)
        # ----------------------------
        elif hasattr(model, "encoder") and isinstance(model.encoder, (nn.LSTM, nn.GRU)) and not hasattr(model, "attention"):
        
            # Embed tokens
            embedded = model.embedding(X_tensor)  # [batch, seq_len, embedding_dim]
        
            # Run encoder
            output, hidden = model.encoder(embedded)
        
            # Handle LSTM hidden state
            if isinstance(model.encoder, nn.LSTM):
                h = hidden[0] if isinstance(hidden, tuple) else hidden  # take h_n
            else:
                h = hidden  # GRU hidden state
        
            # Handle bidirectional LSTM
            if isinstance(model.encoder, nn.LSTM) and model.encoder.bidirectional:
                # last layer forward + backward
                forward_hidden = h[-2]  # [batch, hidden_size]
                backward_hidden = h[-1]  # [batch, hidden_size]
                latent = torch.cat([forward_hidden, backward_hidden], dim=1)  # [batch, hidden_size*2]
            else:
                # single-layer or unidirectional
                latent = h[-1]  # [batch, hidden_size]
        
            # Repeat latent across sequence length
            seq_len = X_tensor.size(1)
            latent_seq = latent.unsqueeze(1).repeat(1, seq_len, 1)  # [batch, seq_len, latent_size]
        
            # Decode full sequence
            recon = model.decoder(latent_seq)
        
            # Some decoders return a tuple (logits, ...)
            if isinstance(recon, tuple):
                recon = recon[0]
        
            # Convert logits to token ids
            token_ids = torch.argmax(recon, dim=-1).cpu().numpy()  # [batch, seq_len]
        
            # Convert token ids to text
            reconstructed_texts = []
            for seq in token_ids:
                reconstructed_texts.append(tokenizer_seq.sequences_to_texts([seq.tolist()])[0])
        
            return latent.cpu().numpy(), reconstructed_texts



        # # ----------------------------
        # # 4) Sequence models (LSTM/GRU/BiLSTM): repeated words
        # # ----------------------------
        # elif hasattr(model, "encoder") and isinstance(model.encoder, (nn.LSTM, nn.GRU)):
        #     # Embed tokens
        #     embedded = model.embedding(X_tensor)  # [batch, seq_len, embedding_dim]
        
        #     # Run encoder
        #     encoder_output = model.encoder(embedded)
            
        #     # Handle LSTM output tuple (output, (h, c))
        #     if isinstance(encoder_output, tuple):
        #         if isinstance(encoder_output[1], tuple):  # LSTM
        #             h, c = encoder_output[1]
        #         else:  # GRU
        #             h = encoder_output[1]
        #         output = encoder_output[0]
        #     else:
        #         output = encoder_output
        #         h = None
        
        #     # Get latent vector
        #     if h is not None:
        #         if isinstance(model.encoder, nn.LSTM) and model.encoder.bidirectional:
        #             # BiLSTM: concatenate last layer forward/backward hidden states
        #             forward_h = h[-2]
        #             backward_h = h[-1]
        #             latent = torch.cat([forward_h, backward_h], dim=-1)  # [batch, hidden*2]
        
        #             # Project latent to decoder input size if needed
        #             if latent.size(-1) != model.decoder.input_size:
        #                 latent = model.decoder_input_proj(latent)
        #         else:
        #             # LSTM or GRU: take last layer hidden state
        #             latent = h[-1]  # [batch, hidden_size]
        #     else:
        #         # fallback: use last time step of encoder output
        #         latent = output[:, -1, :]  # [batch, hidden_size]
        
        #     # Repeat latent for sequence decoding
        #     seq_len = X_tensor.size(1)
        #     latent_repeated = latent.unsqueeze(1).repeat(1, seq_len, 1)  # [batch, seq_len, decoder_input_size]
        
        #     # Decode
        #     recon = model.decoder(latent_repeated)
        #     if isinstance(recon, tuple):
        #         recon = recon[0]  # some decoders return tuple
        
        #     # Convert to token IDs
        #     token_ids = torch.argmax(recon, dim=-1).cpu().numpy()  # [batch, seq_len]
        
        #     # Convert token IDs to text
        #     if tokenizer_seq is not None:
        #         reconstructed_texts = [
        #             tokenizer_seq.sequences_to_texts([t])[0] for t in token_ids
        #         ]
        #     else:
        #         reconstructed_texts = token_ids.tolist()
        
        #     return latent.cpu().numpy(), reconstructed_texts


        # # ----------------------------
        # # 4) Sequence models (LSTM/GRU/BiLSTM): single word output
        # # ----------------------------
        # elif hasattr(model, "encoder") and isinstance(model.encoder, (nn.LSTM, nn.GRU)):
        #     # Embed tokens
        #     embedded = model.embedding(X_tensor)  # [batch, seq_len, embedding_dim]
        
        #     # Run encoder
        #     output, hidden = model.encoder(embedded)
        
        #     # Handle LSTM hidden state tuple
        #     if isinstance(hidden, tuple):
        #         hidden = hidden[0]  # hidden = (h, c) -> take h
        
        #     # Detect BiLSTM (hidden has 2x layers)
        #     num_directions = 2 if isinstance(model.encoder, nn.LSTM) and model.encoder.bidirectional else 1
        #     if num_directions == 2:
        #         # BiLSTM: hidden shape = [num_layers*2, batch, hidden_size_per_direction]
        #         forward = hidden[-2, :, :]   # last layer forward
        #         backward = hidden[-1, :, :]  # last layer backward
        #         latent = torch.cat([forward, backward], dim=-1)  # [batch, hidden_size]
        #     else:
        #         # LSTM or GRU: take last layer hidden state
        #         latent = hidden[-1]  # [batch, hidden_size]
        
        #     # Decode using latent vector
        #     recon = model.decoder(latent)  # output logits [batch, seq_len, vocab_size] or [batch, vocab_size]
        
        #     # Ensure recon is a tensor, not a tuple
        #     if isinstance(recon, tuple):
        #         recon = recon[0]
        
        #     # Convert sequence/logits to token ids
        #     token_ids = torch.argmax(recon, dim=-1).cpu().numpy()  # [batch, seq_len] or [batch]
        
        #     # Convert to text using tokenizer_seq if available
        #     if tokenizer_seq is not None:
        #         # Ensure each element is a list of tokens
        #         reconstructed_texts = [
        #             tokenizer_seq.sequences_to_texts([t.tolist() if isinstance(t, np.ndarray) else [t]])[0]
        #             for t in token_ids
        #         ]
        #     else:
        #         reconstructed_texts = token_ids.tolist()
        
        #     return latent.cpu().numpy(), reconstructed_texts



        # ----------------------------
        # 6) Fallback (generic)
        # ----------------------------
        else:
            recon = model(X_tensor)
            return X_tensor.cpu().numpy(), recon.cpu().numpy().tolist()



# # almost working
# def reconstruct(model, X_tensor, tokenizer_seq=None, vectorizer=None, device='cpu'):
#     """
#     Reconstruct input using the autoencoder model.

#     Args:
#         model: The autoencoder model.
#         X_tensor: torch.Tensor, input data (vector or sequence).
#         tokenizer_seq: Tokenizer for sequence models (optional).
#         vectorizer: Vectorizer for dense/Conv/VAE models (optional).
#         device: 'cpu' or 'cuda'.

#     Returns:
#         latent: numpy array of latent representation
#         reconstructed_texts: list of reconstructed strings (or vector)
#     """
#     model.eval()
#     X_tensor = X_tensor.to(device)

#     with torch.no_grad():
#         # ----------------------
#         # Dense / Conv / VAE
#         # ----------------------
#         if hasattr(model, 'encoder') and not hasattr(model, 'embedding'):
#             # Dense / Conv1D
#             latent = model.encoder(X_tensor) if hasattr(model, 'encoder') else X_tensor
#             recon = model(X_tensor)
#             latent_np = latent.cpu().numpy()
#             recon_np = recon.cpu().numpy()

#             if vectorizer is not None:
#                 reconstructed_texts = [
#                     " ".join(vectorizer.inverse_transform(r.reshape(1, -1))[0]) 
#                     for r in recon_np
#                 ]
#             else:
#                 reconstructed_texts = recon_np.tolist()

#         elif hasattr(model, 'reparameterize'):
#             # VAE
#             mu, logvar = model.encode(X_tensor)
#             z = model.reparameterize(mu, logvar)
#             recon, _, _ = model(X_tensor)
#             latent_np = z.cpu().numpy()

#             # Convert numeric output to readable text using vectorizer if available
#             if vectorizer is not None:
#                 recon_np = recon.cpu().numpy()
#                 reconstructed_texts = [
#                     " ".join(vectorizer.inverse_transform(r.reshape(1, -1))[0]) 
#                     for r in recon_np
#                 ]
#             else:
#                 reconstructed_texts = recon.cpu().numpy().tolist()

#         # ----------------------
#         # Sequence models: LSTM/BiLSTM/GRU/Seq2Seq
#         # ----------------------
#         elif hasattr(model, 'embedding'):
#             recon = model(X_tensor)

#             # Get latent representation: last hidden state
#             if hasattr(model, 'encoder') and isinstance(model.encoder, (nn.LSTM, nn.GRU)):
#                 _, h = model.encoder(model.embedding(X_tensor))
#                 if isinstance(h, tuple):  # LSTM returns (h, c)
#                     h = h[0]
#                 latent_np = h[-1].cpu().numpy()
#             else:
#                 latent_np = model.embedding(X_tensor).cpu().numpy()

#             # Convert reconstructed sequence to text
#             if tokenizer_seq is not None:
#                 recon_ids = torch.argmax(recon, dim=-1).cpu().numpy()
#                 reconstructed_texts = [tokenizer_seq.sequences_to_texts([r])[0] for r in recon_ids]
#             else:
#                 reconstructed_texts = torch.argmax(recon, dim=-1).cpu().numpy().tolist()

#         else:
#             latent_np = X_tensor.cpu().numpy()
#             reconstructed_texts = X_tensor.cpu().numpy().tolist()

#     return latent_np, reconstructed_texts



#partiauuly working
# def reconstruct(model, X_tensor, tokenizer_seq=None, vectorizer=None, device='cpu'):
#     """
#     Reconstruct input using the autoencoder model.

#     Args:
#         model: The autoencoder model.
#         X_tensor: torch.Tensor, input data (vector or sequence).
#         tokenizer_seq: Tokenizer for sequence models (optional).
#         vectorizer: Vectorizer for dense/Conv/VAE models (optional).
#         device: 'cpu' or 'cuda'.

#     Returns:
#         latent: numpy array of latent representation
#         reconstructed_texts: list of reconstructed strings (or vector)
#     """
#     model.eval()
#     X_tensor = X_tensor.to(device)

#     with torch.no_grad():
#         # ----------------------
#         # Dense / Conv / VAE
#         # ----------------------
#         if isinstance(model, (DenseAutoencoder, Conv1DAutoencoder)):
#             latent = model.encoder(X_tensor) if hasattr(model, 'encoder') else X_tensor
#             recon = model(X_tensor)
#             latent_np = latent.cpu().numpy()
#             recon_np = recon.cpu().numpy()

#             # If vectorizer exists, inverse transform to text
#             if vectorizer is not None:
#                 reconstructed_texts = [vectorizer.inverse_transform(r.reshape(1, -1))[0] for r in recon_np]
#             else:
#                 reconstructed_texts = recon_np.tolist()

#         elif isinstance(model, VAEAutoencoder):
#             mu, logvar = model.encode(X_tensor)
#             z = model.reparameterize(mu, logvar)
#             recon, _, _ = model(X_tensor)
#             latent_np = z.cpu().numpy()
#             reconstructed_texts = recon.cpu().numpy().tolist()

#         # ----------------------
#         # Sequence models
#         # ----------------------
#         else:
#             # Forward pass
#             recon = model(X_tensor)

#             # Obtain latent representation: last hidden state
#             if hasattr(model, 'encoder'):
#                 if isinstance(model.encoder, (torch.nn.LSTM, torch.nn.GRU)):
#                     _, h = model.encoder(model.embedding(X_tensor))
#                     if isinstance(h, tuple):  # LSTM returns (h, c)
#                         h = h[0]
#                     latent_np = h[-1].cpu().numpy()
#                 else:
#                     latent_np = model.embedding(X_tensor).cpu().numpy()
#             else:
#                 latent_np = model.embedding(X_tensor).cpu().numpy()

#             # Convert reconstructed sequence to text
#             if tokenizer_seq is not None:
#                 recon_ids = torch.argmax(recon, dim=-1).cpu().numpy()
#                 reconstructed_texts = [tokenizer_seq.sequences_to_texts([r])[0] for r in recon_ids]
#             else:
#                 reconstructed_texts = torch.argmax(recon, dim=-1).cpu().numpy().tolist()

#     return latent_np, reconstructed_texts

# def reconstruct(model, X_input, tokenizer_seq=None, vectorizer=None):
#     """
#     Reconstruct input to latent vector and text.

#     Supports:
#     - DenseAutoencoder / VAEAutoencoder / Conv1DAutoencoder
#     - Sequence models (LSTM, BiLSTM, GRU, Seq2SeqAttention)

#     Automatically converts X_input to the correct PyTorch tensor type.
#     """

#     model.eval()
#     device = next(model.parameters()).device

#     # ------------------------
#     # Convert input to tensor
#     # ------------------------
#     if isinstance(model, (DenseAutoencoder, VAEAutoencoder, Conv1DAutoencoder)):
#         X_tensor = torch.tensor(X_input, dtype=torch.float32).to(device)
#     else:
#         # Sequence models require LongTensor for embedding layers
#         X_tensor = torch.tensor(X_input, dtype=torch.long).to(device)

#     with torch.no_grad():
#         output = model(X_tensor)

#         # ------------------------
#         # Dense/VAE/Conv1D models
#         # ------------------------
#         if isinstance(model, (DenseAutoencoder, VAEAutoencoder, Conv1DAutoencoder)):
#             latent = output.cpu().numpy()
#             reconstructed_texts = []

#             if vectorizer is not None:
#                 feature_names = vectorizer.get_feature_names_out()
#                 for i in range(output.shape[0]):
#                     if output.shape[1] == len(feature_names):
#                         # Top 50 features as "reconstructed text"
#                         top_idx = np.argsort(output[i].cpu().numpy())[::-1][:50]
#                         words = [feature_names[j] for j in top_idx]
#                         reconstructed_texts.append(" ".join(words))
#                     else:
#                         reconstructed_texts.append("<Cannot reconstruct exact text>")
#             else:
#                 reconstructed_texts = ["<Vectorizer not loaded>"] * output.shape[0]

#         # ------------------------
#         # Sequence models
#         # ------------------------
#         else:
#             latent = output.cpu().numpy()
#             reconstructed_texts = []

#             if tokenizer_seq is not None and hasattr(tokenizer_seq, "word_index"):
#                 idx2word = {v: k for k, v in tokenizer_seq.word_index.items()}

#                 output_tokens = output.cpu().numpy() if isinstance(output, torch.Tensor) else output

#                 # Ensure batch handling
#                 if output_tokens.ndim == 1:
#                     output_tokens = np.expand_dims(output_tokens, axis=0)

#                 for seq in output_tokens:
#                     text = tokens_to_text(seq, idx2word)
#                     reconstructed_texts.append(text)
#             else:
#                 reconstructed_texts = ["<Tokenizer not loaded or unfit>"] * X_tensor.shape[0]

#     return latent, reconstructed_texts





# def load_model(model_type, input_dim=100, latent_dim=32, vocab_size=5000, checkpoint=None):
#     """
#     Load a model of the specified type.
#     Automatically loads weights if checkpoint is provided.
#     If checkpoint layers mismatch, loads only compatible layers.
#     """
#     model_type = model_type.lower()
#     if model_type == "dense":
#         model = DenseAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
#     elif model_type == "conv1d":
#         model = Conv1DAutoencoder(vocab_size=vocab_size, latent_dim=latent_dim)
#     elif model_type == "vae":
#         model = VAEAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
#     # elif model_type in ["lstm", "bilstm", "gru", "seq2seqattention", "seqautoencoder"]:
#     #     model = SeqAutoencoder(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
#     elif model_type == "lstm":
#         model = LSTMAutoencoder(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)

#     elif model_type == "bilstm":
#         model = BiLSTMAutoencoder(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
    
#     elif model_type == "gru":
#         model = GRUAutoencoder(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)
    
#     elif model_type == "seq2seqattention":
#         model = Seq2SeqAttention(vocab_size=vocab_size, hidden_dim=input_dim, latent_dim=latent_dim)

#     else:
#         raise ValueError(f"Unknown model type: {model_type}")

#     if checkpoint is not None and os.path.exists(checkpoint):
#         try:
#             state_dict = torch.load(checkpoint, map_location="cpu")
#             model_state = model.state_dict()
            
#             # Filter out incompatible layers
#             compatible_state = {}
#             mismatched_layers = []
#             for k in state_dict:
#                 if k in model_state and state_dict[k].shape == model_state[k].shape:
#                     compatible_state[k] = state_dict[k]
#                 else:
#                     mismatched_layers.append(k)
            
#             model_state.update(compatible_state)
#             model.load_state_dict(model_state)
            
#             if mismatched_layers:
#                 print(f"Warning: checkpoint loaded with mismatched layers skipped: {mismatched_layers}")
#             else:
#                 print("Checkpoint fully loaded successfully.")
#         except Exception as e:
#             print(f"Error loading checkpoint: {e}. Initializing model with random weights.")
    
#     model.eval()
#     return model


# ===============================
# Reconstruction Helpers
# ===============================
# def reconstruct_dense(model, X):
#     """
#     Reconstruct input using Dense or Conv1D autoencoder.
#     """
#     model.eval()
#     with torch.no_grad():
#         X_tensor = torch.tensor(X, dtype=torch.float32)
#         recon = model.decoder(model.encoder(X_tensor))
#     return recon.numpy()

# import torch




# def reconstruct_nonseq(model, X, sample: bool = False):
#     """
#     Works for:
#     - DenseAutoencoder
#     - Conv1DAutoencoder
#     - VAEAutoencoder
#     Returns (reconstruction, latent)
#     """

#     model.eval()
#     X = torch.tensor(X, dtype=torch.float32)

#     with torch.no_grad():

#         # ---- CASE 1: VAE (encoder returns mu, logvar) ----
#         try:
#             mu, logvar = model.encoder(X)
#             z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu
#             recon = model.decoder(z)
#             return recon.cpu().numpy(), z.cpu().numpy()
#         except Exception:
#             pass

#         # ---- CASE 2: Standard autoencoder (encoder returns z) ----
#         try:
#             z = model.encoder(X)
#             recon = model.decoder(z)
#             return recon.cpu().numpy(), z.cpu().numpy()
#         except Exception:
#             pass

#         # ---- CASE 3: Models using encode()/decode() API ----
#         try:
#             z = model.encode(X)
#             recon = model.decode(z)
#             return recon.cpu().numpy(), z.cpu().numpy()
#         except Exception as e:
#             raise RuntimeError(f"Non-seq reconstruction failed: {e}")




# # -------------------------------
# # Sequential reconstruction
# # -------------------------------
# def reconstruct_seq(model, X_seq, tokenizer, max_len=50):
#     """
#     Works for:
#     - LSTM Autoencoder
#     - GRU Autoencoder
#     - Bidirectional LSTM
#     - Seq2Seq with attention
#     """

#     model.eval()
#     X = torch.tensor(X_seq, dtype=torch.long)

#     with torch.no_grad():

#         # ----- EMBEDDING -----
#         emb = model.embedding(X) if hasattr(model, "embedding") else X.float()
#         batch = X.size(0)

#         # ----- ENCODER -----
#         if isinstance(model.encoder, (torch.nn.LSTM, torch.nn.GRU)):
#             out = model.encoder(emb)
#             if isinstance(model.encoder, torch.nn.LSTM):
#                 _, (h, c) = out
#             else:
#                 _, h = out
#                 c = None
#             latent = h[-1]
#         else:
#             # fallback to model.encode()
#             latent = model.encode(X)

#         latent_np = latent.cpu().numpy()

#         # ---- NO DECODER ----
#         if not hasattr(model, "decoder"):
#             return latent_np, "<NO DECODER>"

#         # ----- DECODER -----
#         start = tokenizer.word_index.get("<START>", 1)
#         dec_input = torch.tensor([[start]] * batch)
#         generated = []

#         h_t = latent.unsqueeze(0)  # (1, batch, hidden)
#         c_t = torch.zeros_like(h_t) if c is None else c

#         for _ in range(max_len):
#             if isinstance(model.decoder, torch.nn.LSTM):
#                 out, (h_t, c_t) = model.decoder(dec_input, (h_t, c_t))
#             elif isinstance(model.decoder, torch.nn.GRU):
#                 out, h_t = model.decoder(dec_input, h_t)
#             else:
#                 out = model.decoder(dec_input, h_t)

#             next_token = torch.argmax(out[:, -1, :], dim=-1)
#             generated.append(next_token.item())
#             dec_input = next_token.unsqueeze(1)

#         text = " ".join(tokenizer.index_word.get(i, "<UNK>") for i in generated)

#         return latent_np, text



# # -------------------------------
# # Streamlit-safe compression
# # -------------------------------
# def compress_input_streamlit(model, user_text, tokenizer=None, vectorizer=None, max_len=50, top_k=10):

#     model.eval()

#     is_seq = hasattr(model, "embedding") or isinstance(
#         getattr(model, "encoder", None),
#         (torch.nn.LSTM, torch.nn.GRU)
#     )

#     try:
#         if is_seq:
#             seq = tokenizer.texts_to_sequences([user_text])
#             seq = pad_sequences(seq, maxlen=max_len)
#             latent, rec = reconstruct_seq(model, seq, tokenizer, max_len)
#         else:
#             bow = vectorizer.transform([user_text]).toarray()
#             recon, latent = reconstruct_nonseq(model, bow)

#             # top-k tokens from reconstruction vector
#             feature_names = vectorizer.get_feature_names_out()
#             top_idx = recon[0].argsort()[::-1][:top_k]
#             rec = " ".join(feature_names[i] for i in top_idx)

#         return latent, rec

#     except Exception as e:
#         print(f"[compress_input_streamlit] ERROR: {e}")
#         lat_dim = getattr(model, "latent_dim", 32)
#         return np.zeros((1, lat_dim)), "<ERROR>"



# def decoded_text_from_seq(tokenizer, seq_indices):
#     """Convert a sequence of token indices to text using a tokenizer."""
#     index_word = {v: k for k, v in tokenizer.word_index.items()}
#     # Add OOV token if missing
#     if tokenizer.oov_token:
#         index_word[tokenizer.word_index[tokenizer.oov_token]] = "<OOV>"
    
#     texts = []
#     for seq in seq_indices:
#         words = [index_word.get(idx, "<OOV>") for idx in seq if idx > 0]
#         texts.append(" ".join(words))
#     return texts

# ===============================
# Latent Visualization
# ===============================
def visualize_latent(latent, method="PCA", n_components=2):
    latent = np.array(latent)
    if method.lower() == "pca":
        reducer = PCA(n_components=n_components)
    elif method.lower() == "tsne":
        reducer = TSNE(n_components=n_components, init="random", random_state=42)
    elif method.lower() == "umap":
        if umap is None:
            raise ImportError("UMAP not installed. Run `pip install umap-learn`")
        reducer = umap.UMAP(n_components=n_components, random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")

    latent_reduced = reducer.fit_transform(latent)

    plt.figure(figsize=(6, 5))
    if n_components == 2:
        plt.scatter(latent_reduced[:, 0], latent_reduced[:, 1], alpha=0.7)
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
    elif n_components == 3:
        ax = plt.axes(projection="3d")
        ax.scatter(latent_reduced[:, 0], latent_reduced[:, 1], latent_reduced[:, 2], alpha=0.7)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.set_zlabel("Component 3")
    plt.title(f"Latent Space ({method})")
    plt.show()
