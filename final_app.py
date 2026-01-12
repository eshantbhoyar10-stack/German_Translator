import streamlit as st
import torch
import torch.nn as nn
import spacy
from collections import Counter
import random
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Pro German Translator", page_icon="🇩🇪")
st.title("🇩🇪 Professional German-English AI 🇬🇧")
st.markdown("Loaded with a custom LSTM model trained on 30,000+ sentence pairs.")

# --- 1. SETUP & CONFIG ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FILENAME = "deu.txt"
MODEL_FILE = "german_model_big.pt"

@st.cache_resource
def load_tokenizer_and_vocab():
    # Load Spacy
    try:
        spacy_de = spacy.load('de_core_news_sm')
        spacy_en = spacy.load('en_core_web_sm')
    except:
        st.error("Missing Spacy models.")
        return None

    def tokenize_de(text):
        return [tok.text.lower() for tok in spacy_de.tokenizer(text)]

    def tokenize_en(text):
        return [tok.text.lower() for tok in spacy_en.tokenizer(text)]

    # Load Data to rebuild Vocab (Must match training exactly)
    if not os.path.exists(FILENAME):
        st.error(f"Could not find {FILENAME}. Please run train_big.py first to download it.")
        return None

    with open(FILENAME, encoding='utf-8') as f:
        lines = f.read().strip().split('\n')

    data = []
    MAX_SENTENCES = 30000 # Must match train_big.py
    for line in lines[:MAX_SENTENCES]:
        parts = line.split('\t')
        if len(parts) >= 2:
            data.append((parts[1], parts[0]))

    # Rebuild Vocab
    def build_vocab(dataset, tokenizer, index):
        counter = Counter()
        for item in dataset:
            tokens = tokenizer(item[index])
            counter.update(tokens)
        
        stoi = {'<unk>': 0, '<pad>': 1, '<bos>': 2, '<eos>': 3}
        itos = {0: '<unk>', 1: '<pad>', 2: '<bos>', 3: '<eos>'}
        idx = 4
        # Limit to 10000 to match training script
        for word, count in counter.most_common(10000):
            stoi[word] = idx
            itos[idx] = word
            idx += 1
        return stoi, itos

    stoi_de, itos_de = build_vocab(data, tokenize_de, 0)
    stoi_en, itos_en = build_vocab(data, tokenize_en, 1)

    return stoi_de, itos_de, stoi_en, itos_en, tokenize_de, tokenize_en

# Load Resources
res = load_tokenizer_and_vocab()
if res:
    stoi_de, itos_de, stoi_en, itos_en, tokenize_de, tokenize_en = res

# --- 2. MODEL ARCHITECTURE (Must match training script) ---
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hidden_dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.rnn(embedded)
        return hidden, cell

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hidden_dim, dropout):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hidden_dim, dropout=dropout)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
    def forward(self, input, hidden, cell):
        input = input.unsqueeze(0)
        embedded = self.dropout(self.embedding(input))
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        prediction = self.fc_out(output.squeeze(0))
        return prediction, hidden, cell

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        trg_len = trg.shape[0]
        batch_size = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        outputs = torch.zeros(trg_len, batch_size, trg_vocab_size).to(self.device)
        hidden, cell = self.encoder(src)
        input = trg[0,:]
        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[t] = output
            top1 = output.argmax(1) 
            input = trg[t] if random.random() < teacher_forcing_ratio else top1
        return outputs

# --- 3. LOAD WEIGHTS ---
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_FILE):
        return None
    
    INPUT_DIM = len(stoi_de)
    OUTPUT_DIM = len(stoi_en)
    enc = Encoder(INPUT_DIM, 256, 512, 0.5)
    dec = Decoder(OUTPUT_DIM, 256, 512, 0.5)
    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)
    
    # Load state dict
    try:
        model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
        model.eval()
        return model
    except RuntimeError:
        return None

model = load_model()

# --- 4. UI INTERFACE ---
if not model:
    st.error(f"Model file '{MODEL_FILE}' not found! Please run train_big.py for at least 1 epoch.")
else:
    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("German Input 🇩🇪")
        user_input = st.text_input("Type here:", "Ich gehe nach Hause")

    with col2:
        st.subheader("English Translation 🇬🇧")
        if st.button("Translate"):
            # Translation Logic
            tokens = tokenize_de(user_input)
            indices = [stoi_de['<bos>']] + [stoi_de.get(t, stoi_de['<unk>']) for t in tokens] + [stoi_de['<eos>']]
            src_tensor = torch.tensor(indices, dtype=torch.long, device=DEVICE).view(-1, 1)

            with torch.no_grad():
                hidden, cell = model.encoder(src_tensor)

            trg_indexes = [stoi_en['<bos>']]
            for i in range(50):
                trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(DEVICE)
                with torch.no_grad():
                    output, hidden, cell = model.decoder(trg_tensor, hidden, cell)
                pred_token = output.argmax(1).item()
                trg_indexes.append(pred_token)
                if pred_token == stoi_en['<eos>']: break

            trg_tokens = [itos_en[i] for i in trg_indexes]
            result = " ".join(trg_tokens[1:-1])
            
            st.success(f"**{result}**")