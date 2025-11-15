# app.py
import os
import streamlit as st
import torch
import numpy as np
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.preprocessing.text import Tokenizer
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
    load_pickle
)

import torch
import torch.nn as nn
import torch.nn.functional as F

# Maximum sequence length for LSTM inputs
MAX_LEN = 100 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# Streamlit Page
# ===============================
st.set_page_config(page_title="Interactive Text Autoencoder", layout="wide")
st.title("Interactive Text Compression & Metrics Visualization")

from predict_latent import (
    load_model, load_model_and_assets, visualize_latent, reconstruct, tokens_to_text, pad_sequences_custom
)
from plot_metrics import plot_all_metrics, plot_histogram, METRIC_DIR
from utils import load_pickle

# ===============================
# Paths
# ===============================
# original addresses:
# MODELS_DIR = "../notebook/models"
# METRIC_DIR = "../notebook/metrics"
# LOGS_DIR = "../notebook/logs"
# os.makedirs(LOGS_DIR, exist_ok=True)

# containerisation-compatible addresses
import os

try:
    # When running as a script
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
except NameError:
    # Fallback when running in notebook
    PROJECT_ROOT = os.path.abspath("..")  

# Correct absolute paths
MODELS_DIR = os.path.join(PROJECT_ROOT, "notebook", "models")
METRIC_DIR = os.path.join(PROJECT_ROOT, "notebook", "metrics")
LOGS_DIR = os.path.join(PROJECT_ROOT, "notebook", "logs")

# Ensure logs directory exists
os.makedirs(LOGS_DIR, exist_ok=True)


# ===============================
# TensorBoard Embedded in Streamlit
# ===============================
import subprocess

st.header("TensorBoard (Embedded)")
st.write("View training metrics in real-time inside the app.")

# TensorBoard port
tb_port = 6006
tb_url = f"http://localhost:{tb_port}/"

# Launch TensorBoard in background if not already running
# Make sure it uses the same LOGS_DIR as your SummaryWriter
try:
    # Check if already running
    import requests
    requests.get(tb_url, timeout=1)
except:
    # Start TB if not running
    subprocess.Popen(["tensorboard", "--logdir", LOGS_DIR, "--port", str(tb_port)])
    st.info("Launching TensorBoard, it may take a few seconds...")

# Embed TensorBoard in an iframe
st.markdown(f'<iframe src="{tb_url}" width="1000" height="800"></iframe>', unsafe_allow_html=True)


# # ===============================
# # Load vectorizer / tokenizer
# # ===============================
# from sklearn.feature_extraction.text import CountVectorizer

# vectorizer_path = os.path.join(MODELS_DIR, "vectorizer.pkl")
# tokenizer_path = os.path.join(MODELS_DIR, "tokenizer_seq.pkl")

# demo_text = "The stock price decreased."
# # Load trained CountVectorizer
# if os.path.exists(vectorizer_path):
#     vectorizer = load_pickle(vectorizer_path)
# else:
#     st.warning("Vectorizer not found. Using new instance.")
#     vectorizer = CountVectorizer(max_features=1000)
#     vectorizer.fit([demo_text])

# # Load tokenizer for sequential models
# if os.path.exists(tokenizer_path):
#     tokenizer_seq = load_pickle(tokenizer_path)
# else:
#     st.warning("Tokenizer not found. Using new instance.")
#     tokenizer_seq = Tokenizer(num_words=5000)

# ===============================
# Load vectorizer / tokenizer
# ===============================
from sklearn.feature_extraction.text import CountVectorizer

vectorizer_path = os.path.join(MODELS_DIR, "vectorizer.pkl")
tokenizer_path = os.path.join(MODELS_DIR, "tokenizer_seq.pkl")

demo_text = "The stock price decreased."

# Load trained CountVectorizer
if os.path.exists(vectorizer_path):
    vectorizer = load_pickle(vectorizer_path)
    input_dim = len(vectorizer.get_feature_names_out())
else:
    st.warning("Vectorizer not found. Using new instance.")
    input_dim = 128  # default Dense AE input_dim
    vectorizer = CountVectorizer(max_features=input_dim)
    vectorizer.fit([demo_text])

# Load tokenizer for sequential models
if os.path.exists(tokenizer_path):
    tokenizer_seq = load_pickle(tokenizer_path)
else:
    st.warning("Tokenizer not found. Using new instance.")
    tokenizer_seq = Tokenizer(num_words=5000)


# ===============================
# Load trained models
# ===============================
model_files = {
    "Dense": "dense_autoencoder.pt",
    "LSTM": "lstm_autoencoder.pt",
    "BiLSTM": "bilstm_autoencoder.pt",
    "GRU": "gru_autoencoder.pt",
    "Seq2SeqAttention": "seq2seqattention_autoencoder.pt",
    "Conv1D": "conv1d_autoencoder.pt",
    "VAE": "vae_autoencoder.pt",
}

models_dict = {}
for name, fname in model_files.items():
    path = os.path.join(MODELS_DIR, fname)
    if os.path.exists(path):
        models_dict[name] = load_model(model_type=name.lower(),
                                       checkpoint=path,
                                       input_dim=100,  # default for demo
                                       latent_dim=32,
                                       vocab_size=5000)
    else:
        st.warning(f"Checkpoint for {name} not found, using untrained model.")
        models_dict[name] = load_model(model_type=name.lower(),
                                       input_dim=100,
                                       latent_dim=32,
                                       vocab_size=5000)


# ===============================
# Sidebar for options
# ===============================
st.sidebar.title("Options")
model_choice = st.sidebar.selectbox("Select Autoencoder Model", list(models_dict.keys()))
history_files = [f for f in os.listdir(METRIC_DIR) if f.endswith(".pkl")]
selected_history = st.sidebar.selectbox("Select Training History File",
                                        history_files if history_files else ["None"])
st.sidebar.markdown("---")
st.sidebar.markdown("User Text Input")

# -----------------------------
# Sidebar: select model type
# -----------------------------
model_type = model_choice.lower()  # convert to lowercase to match keys in models_dict
model = models_dict[model_choice]  # select model

# Add demo sample button
if st.sidebar.button("Generate Example Demo Sample"):
    user_text = "The stock market closed higher today with tech leading the gains."
else:
    user_text = st.sidebar.text_area("Enter text to compress:", "The stock market closed higher today.")

# ===============================
# Compress & Reconstruct Section
# ===============================
st.header("Compress & Reconstruct Text")
st.info("This operation is read-only. Models and training data will not be modified.")

import torch
import streamlit as st
import numpy as np


import torch
from predict_latent import reconstruct, tokens_to_text

import streamlit as st
from predict_latent import reconstruct, load_model_and_assets, pad_sequences_custom


# Button: Run Compression

def prepare_input(user_text, model_type, vectorizer=None, tokenizer_seq=None, input_dim=100):
    """
    Prepare input tensor for different autoencoder types.
    Returns X_tensor ready for PyTorch model.
    """
    model_type = model_type.lower()

    # Dense / Conv1D / VAE -> vectorized input
    if model_type in ["dense", "conv1d", "vae"]:
        if vectorizer is not None:
            X_input = vectorizer.transform([user_text]).toarray()
        else:
            X_input = np.zeros((1, input_dim), dtype=np.float32)
        X_tensor = torch.tensor(X_input, dtype=torch.float32)  # Float for linear layers

    # Sequence models -> LSTM, BiLSTM, GRU, Seq2SeqAttention
    else:
        if tokenizer_seq is not None:
            seq = tokenizer_seq.texts_to_sequences([user_text])
            X_input = pad_sequences_custom(seq, max_len=input_dim)  # shape (1, seq_len)
        else:
            X_input = np.zeros((1, input_dim), dtype=np.int64)
        X_tensor = torch.tensor(X_input, dtype=torch.long)  # Long for embedding

        # Reshape for models that expect 3D input
        if model_type in ["lstm", "bilstm", "gru", "seq2seqattention"]:
            # shape: (batch, seq_len, vocab_size) for one-hot input
            X_tensor = torch.nn.functional.one_hot(X_tensor, num_classes=tokenizer_seq.num_words)
            X_tensor = X_tensor.float()  # convert to float if model expects embeddings as float

    return X_tensor
    
# -----------------------------
# Button: Run Compression
# -----------------------------
# ----------------------------
# 0. GET USER INPUT FROM SIDEBAR
# ----------------------------
user_text = st.sidebar.text_area("Enter text to compress", "")

if st.button("Run Compression"):

    if not user_text.strip():
        st.warning("Please enter some text.")
        st.stop()

    try:
        # ----------------------------
        # 1. LOAD MODEL FROM SELECTION
        # ----------------------------
        model = models_dict[model_choice]
        model.to(device)

        # ----------------------------
        # 2. PREPARE INPUT BASED ON MODEL TYPE
        # ----------------------------
        if isinstance(model, (DenseAutoencoder, Conv1DAutoencoder, VAEAutoencoder)):

            if vectorizer is None:
                st.error("Vectorizer not loaded for dense/conv/VAE models.")
                st.stop()

            # Vectorize input
            X = vectorizer.transform([user_text]).toarray()  # (1, n_features)

            # ----------------------------
            # VAE-specific adjustment
            # ----------------------------
            if isinstance(model, VAEAutoencoder):
                # Adjust input size to match model.fc1
                expected_features = model.fc1.in_features
                current_features = X.shape[1]

                if current_features > expected_features:
                    X = X[:, :expected_features]  # truncate extra features
                elif current_features < expected_features:
                    pad_width = expected_features - current_features
                    X = np.pad(X, ((0, 0), (0, pad_width)), 'constant')  # pad with zeros

            X_tensor = torch.tensor(X, dtype=torch.float32)
            tokenizer_for_model = None  # Not used for Dense/Conv/VAE

        else:
            # Sequence models (LSTM/GRU/Seq2Seq)
            if tokenizer_seq is None:
                st.error("Tokenizer not loaded for sequence models.")
                st.stop()

            seq = tokenizer_seq.texts_to_sequences([user_text])
            seq = pad_sequences_custom(seq, max_len=MAX_LEN, padding='post')
            X_tensor = torch.tensor(seq, dtype=torch.long)
            tokenizer_for_model = tokenizer_seq

        # ----------------------------
        # 3. MOVE TO DEVICE
        # ----------------------------
        X_tensor = X_tensor.to(device)

        # ----------------------------
        # 4. RECONSTRUCT
        # ----------------------------
        # For VAE, reconstruct directly without using model.encoder
        if isinstance(model, VAEAutoencoder):
            mu, logvar = model.encode(X_tensor)       # latent vector
            recon, _, _ = model(X_tensor)             # reconstruction

            latent = mu.detach().cpu().numpy()        # detach before converting to numpy
            recon_np = recon.detach().cpu().numpy()

            if vectorizer is not None:
                texts = vectorizer.inverse_transform(recon_np)
                reconstructed_text = [" ".join(t) for t in texts]
            else:
                reconstructed_text = recon_np.tolist()

        else:
            latent, reconstructed_text = reconstruct(
                model=model,
                X_tensor=X_tensor,
                tokenizer_seq=tokenizer_for_model,
                vectorizer=vectorizer,
                device=device
            )

        # ----------------------------
        # 5. DISPLAY RESULTS
        # ----------------------------
        st.subheader("Latent Representation")
        st.json(latent.tolist())

        st.subheader("Reconstructed Text")
        if isinstance(reconstructed_text, list):
            st.write(reconstructed_text[0])
        else:
            st.write(reconstructed_text)

        # ----------------------------
        # 6. COMPUTE COMPRESSION SAVINGS
        # ----------------------------
        def compute_bytes_and_percent(original, compressed):
            """Compute space saved in bytes and percent."""
            if isinstance(original, str):
                original_bytes = len(original.encode('utf-8'))
            elif isinstance(original, torch.Tensor):
                original_bytes = original.numel() * original.element_size()
            else:  # numpy array
                original_bytes = original.size * original.itemsize

            if isinstance(compressed, str):
                compressed_bytes = len(compressed.encode('utf-8'))
            elif isinstance(compressed, torch.Tensor):
                compressed_bytes = compressed.numel() * compressed.element_size()
            else:
                compressed_bytes = compressed.size * compressed.itemsize

            bytes_saved = original_bytes - compressed_bytes
            percent_saved = (bytes_saved / original_bytes) * 100 if original_bytes > 0 else 0
            return bytes_saved, percent_saved

        # Text-based compression
        if isinstance(reconstructed_text, list):
            recon_text_str = reconstructed_text[0]
        else:
            recon_text_str = reconstructed_text
        text_bytes_saved, text_percent_saved = compute_bytes_and_percent(user_text, recon_text_str)

        # Latent-based compression
        latent_tensor = torch.tensor(latent) if isinstance(latent, np.ndarray) else latent
        latent_bytes_saved, latent_percent_saved = compute_bytes_and_percent(X_tensor, latent_tensor)

        st.subheader("Compression Savings")
        st.write("**Text-based compression:**")
        st.write(f"Space saved: {text_bytes_saved} bytes")
        st.write(f"Percentage saved: {text_percent_saved:.2f}%")
        st.write("**Latent-based compression:**")
        st.write(f"Space saved: {latent_bytes_saved} bytes")
        st.write(f"Percentage saved: {latent_percent_saved:.2f}%")
        # # ----------------------------
        # # 6. COMPUTE SAVED SPACE: works correctly for bytes of text
        # # ----------------------------
        # def compute_saved_space(original, compressed):
        #     def get_size(obj):
        #         if isinstance(obj, str):
        #             return len(obj.encode('utf-8'))
        #         elif isinstance(obj, np.ndarray):
        #             return obj.nbytes
        #         elif isinstance(obj, torch.Tensor):
        #             return obj.numel() * obj.element_size()
        #         else:
        #             raise TypeError(f"Unsupported type: {type(obj)}")

        #     original_size = get_size(original)
        #     compressed_size = get_size(compressed)
        #     space_saved_bytes = original_size - compressed_size
        #     percentage_saved = (space_saved_bytes / original_size) * 100 if original_size != 0 else 0.0
        #     return space_saved_bytes, percentage_saved

        # # Compute saved space
        # orig = user_text
        # if isinstance(reconstructed_text, list):
        #     comp = reconstructed_text[0]
        # else:
        #     comp = reconstructed_text

        # saved_bytes, saved_percent = compute_saved_space(orig, comp)
        # st.subheader("Compression Savings")
        # st.write(f"**Space saved:** {saved_bytes} bytes")
        # st.write(f"**Percentage saved:** {saved_percent:.2f}%")

        # ----------------------------
        # 7. VISUALIZE COMPRESSION
        # ----------------------------
        import pandas as pd
        
        compression_df = pd.DataFrame({
            "Bytes Saved": [text_bytes_saved, latent_bytes_saved],
            "Percentage Saved": [text_percent_saved, latent_percent_saved]
        }, index=["Text-based", "Latent-based"])
        
        st.subheader("Compression Comparison")
        
        st.write("### Bytes Saved")
        st.bar_chart(compression_df["Bytes Saved"])
        
        st.write("### Percentage Saved")
        st.bar_chart(compression_df["Percentage Saved"])


        # ----------------------------
        # Exception
        # ----------------------------
    except Exception as e:
        st.error(f"An error occurred during reconstruction: {str(e)}")
        st.exception(e)


# #almost working
# if st.button("Run Compression"):

#     if not user_text.strip():
#         st.error("Please enter some input!")
#     else:
#         try:
#             # -------------------------
#             # Prepare input for model
#             # -------------------------
#             if model_type.lower() in ["dense", "conv1d", "vae"]:
#                 # Dense / VAE / Conv1D: vectorizer input
#                 if vectorizer is not None:
#                     X_input = vectorizer.transform([user_text]).toarray()
#                     input_dim = getattr(model, 'input_dim', X_input.shape[1])
#                     if X_input.shape[1] > input_dim:
#                         X_input = X_input[:, :input_dim]
#                     elif X_input.shape[1] < input_dim:
#                         pad = np.zeros((1, input_dim - X_input.shape[1]))
#                         X_input = np.concatenate([X_input, pad], axis=1)
#                 else:
#                     st.warning("Vectorizer missing. Using zeros as input.")
#                     input_dim = getattr(model, 'input_dim', 128)
#                     X_input = np.zeros((1, input_dim), dtype=np.float32)

#                 # Conv1D expects shape (batch, channels, seq_len)
#                 if model_type.lower() == "conv1d":
#                     X_input = np.expand_dims(X_input, axis=1)  # (batch, channels, seq_len)

#                 X_tensor = torch.tensor(X_input, dtype=torch.float32)

#             else:
#                 # Sequence models: LSTM/BiLSTM/GRU/Seq2SeqAttention
#                 if tokenizer_seq is not None:
#                     seq = tokenizer_seq.texts_to_sequences([user_text])
#                     max_len = max(50, max(len(s) for s in seq)) if seq else 50
#                     X_input = pad_sequences_custom(seq, max_len=max_len)
#                 else:
#                     st.warning("Tokenizer missing. Using zeros as input.")
#                     X_input = np.zeros((1, 50), dtype=np.int64)

#                 X_tensor = torch.tensor(X_input, dtype=torch.long)

#             # -------------------------
#             # Reconstruct / Get Latent
#             # -------------------------
#             latent, reconstructed_texts = reconstruct(
#                 model,
#                 X_tensor,
#                 tokenizer_seq=tokenizer_seq,
#                 vectorizer=vectorizer,
#                 device='cpu'
#             )

#             # -------------------------
#             # Display Results
#             # -------------------------
#             st.subheader("Latent Representation")
#             st.write(latent)

#             st.subheader("Reconstructed Text")
#             for i, text in enumerate(reconstructed_texts):
#                 st.write(f"{i+1}: {text}")

#         except Exception as e:
#             st.error(f"An error occurred during reconstruction: {e}")



# ===============================
# Latent Space Visualization
# ===============================
st.header("Latent Space Visualization")
method = st.selectbox("Select method:", ["PCA", "UMAP", "t-SNE"])
n_components = st.slider("Number of components", 2, 3, 2)

# Only show button if a latent vector exists
if 'latent' in locals() or 'latent' in globals():
    if st.button("Visualize Latent Space"):
        try:
            visualize_latent(latent, method=method, n_components=n_components)
        except Exception as e:
            st.error(f"Error visualizing latent space: {str(e)}")
else:
    st.info("Run 'Compress & Reconstruct' first to generate a latent vector.")


# ===============================
# Training Metrics Visualization
# ===============================
st.header("Training Metrics (Realtime)")
if selected_history != "None":
    history_path = os.path.join(METRIC_DIR, selected_history)
    st.write(f"Visualizing metrics from: `{selected_history}`")

    placeholder_line = st.empty()
    placeholder_hist = st.empty()


    for _ in range(5):
        history = load_pickle(history_path)
        with placeholder_line.container():
            st.subheader("Line Plots of Metrics")
            # Pass a label prefix with the model name
            plot_all_metrics(history, save_dir=METRIC_DIR, realtime=False)
            # After plotting, optionally add the model name to Streamlit display
            st.write(f"Autoencoder: **{model_choice}**")
        with placeholder_hist.container():
            st.subheader("Histograms of Metrics")
            for metric in history:
                plot_histogram(history[metric],
                               title=f"{model_choice} - {metric} Distribution",
                               bins=20)
        time.sleep(1)

else:
    st.write("No training history file selected.")

