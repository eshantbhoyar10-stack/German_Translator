import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import spacy
from collections import Counter
import random

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI German Translator", page_icon="🇩🇪")

st.title("🇩🇪 German to English Translator 🇬🇧")
st.markdown("Based on a Seq2Seq LSTM Architecture built from scratch in PyTorch.")

# --- 1. MODEL ARCHITECTURE (Same as before) ---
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

# --- 2. SETUP & CACHING ---

@st.cache_resource
def load_resources():
    # Load Spacy
    try:
        spacy_de = spacy.load('de_core_news_sm')
        spacy_en = spacy.load('en_core_web_sm')
    except:
        # Fallback if download failed
        st.error("Spacy models not found. Please run: python -m spacy download de_core_news_sm")
        return None, None, None, None, None

    def tokenize_de(text):
        return [tok.text.lower() for tok in spacy_de.tokenizer(text)]

    def tokenize_en(text):
        return [tok.text.lower() for tok in spacy_en.tokenizer(text)]

    # Training Data
    data = [
        ("Guten Morgen", "Good morning"),
        ("Wie geht es dir", "How are you"),
        ("Ich liebe Programmieren", "I love programming"),
        ("Das ist ein Computer", "This is a computer"),
        ("Ich lerne Python", "I am learning Python"),
        ("Das Wetter ist gut", "The weather is good"),
        ("Hallo Welt", "Hello world"),
        ("Wo ist der Bahnhof", "Where is the station"),
        ("Ein Kaffee bitte", "A coffee please"),
        ("Auf Wiedersehen", "Goodbye")
    ]

    # Build Vocab
    def build_vocab(data, tokenizer, index):
        counter = Counter()
        for item in data:
            tokens = tokenizer(item[index])
            counter.update(tokens)
        stoi = {'<unk>': 0, '<pad>': 1, '<bos>': 2, '<eos>': 3}
        itos = {0: '<unk>', 1: '<pad>', 2: '<bos>', 3: '<eos>'}
        idx = 4
        for word, count in counter.most_common():
            if word not in stoi:
                stoi[word] = idx
                itos[idx] = word
                idx += 1
        return stoi, itos

    stoi_de, itos_de = build_vocab(data, tokenize_de, 0)
    stoi_en, itos_en = build_vocab(data, tokenize_en, 1)

    return stoi_de, itos_de, stoi_en, itos_en, data, tokenize_de, tokenize_en

# Load data once
stoi_de, itos_de, stoi_en, itos_en, data, tokenize_de, tokenize_en = load_resources()

# Device Config
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Helper to process input
def process_sentence(sentence, stoi, tokenizer):
    tokens = tokenizer(sentence)
    indices = [stoi['<bos>']] + [stoi.get(token, stoi['<unk>']) for token in tokens] + [stoi['<eos>']]
    return torch.tensor(indices, dtype=torch.long, device=device).view(-1, 1)

# --- 3. TRAIN MODEL (Cached) ---

@st.cache_resource
def get_trained_model():
    # Progress Bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    INPUT_DIM = len(stoi_de)
    OUTPUT_DIM = len(stoi_en)
    
    enc = Encoder(INPUT_DIM, 256, 512, 0.5)
    dec = Decoder(OUTPUT_DIM, 256, 512, 0.5)
    model = Seq2Seq(enc, dec, device).to(device)
    
    optimizer = optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss(ignore_index=stoi_en['<pad>'])

    model.train()
    
    epochs = 100
    for epoch in range(epochs): 
        for src_text, trg_text in data:
            src = process_sentence(src_text, stoi_de, tokenize_de)
            trg = process_sentence(trg_text, stoi_en, tokenize_en)
            
            optimizer.zero_grad()
            output = model(src, trg)
            
            output_dim = output.shape[-1]
            output = output[1:].view(-1, output_dim)
            trg = trg[1:].view(-1)
            
            loss = criterion(output, trg)
            loss.backward()
            optimizer.step()
        
        # Update progress bar
        if (epoch + 1) % 10 == 0:
            progress_bar.progress((epoch + 1) / epochs)
            status_text.text(f"Training Model... Epoch {epoch+1}/{epochs}")

    status_text.success("Model Trained Successfully!")
    return model

# Train or Load Model
model = get_trained_model()

# --- 4. UI INTERACTION ---

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("German Input 🇩🇪")
    user_input = st.text_input("Enter text:", "Wo ist der Bahnhof")

with col2:
    st.subheader("English Output 🇬🇧")
    
    if st.button("Translate"):
        model.eval()
        src = process_sentence(user_input, stoi_de, tokenize_de)
        
        with torch.no_grad():
            hidden, cell = model.encoder(src)

        trg_indexes = [stoi_en['<bos>']]
        
        for i in range(20):
            trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(device)
            with torch.no_grad():
                output, hidden, cell = model.decoder(trg_tensor, hidden, cell)
            
            pred_token = output.argmax(1).item()
            trg_indexes.append(pred_token)
            
            if pred_token == stoi_en['<eos>']:
                break
                
        trg_tokens = [itos_en[i] for i in trg_indexes]
        translation = " ".join(trg_tokens[1:-1])
        
        st.success(f"**{translation}**")

# Show Training Data
with st.expander("See Training Data (Cheat Sheet)"):
    st.write(data)