import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
import spacy
from collections import Counter
import random
import io
import zipfile
import urllib.request
import os

# --- 1. SETTINGS & CONFIG ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 32      # Process 32 sentences at once
MAX_VOCAB_SIZE = 10000 # Limit vocabulary to top 10k words to save memory
MAX_SENTENCES = 30000  # Only use first 30k sentences (increase this if you have a fast PC)

print(f"Using Device: {DEVICE}")

# --- 2. DOWNLOAD DATASET (Fixed with User-Agent) ---
URL = "https://www.manythings.org/anki/deu-eng.zip"
FILENAME = "deu.txt"

if not os.path.exists(FILENAME):
    print("Downloading dataset (5MB)...")
    # We add headers so the website thinks we are a Chrome browser
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
    req = urllib.request.Request(URL, headers=headers)
    
    try:
        resp = urllib.request.urlopen(req)
        zip_ref = zipfile.ZipFile(io.BytesIO(resp.read()))
        zip_ref.extractall()
        print("Download Complete!")
    except Exception as e:
        print(f"Automatic download failed: {e}")
        print("Please download manually (see instructions below).")

# --- 3. DATA PROCESSING ---
print("Loading Spacy Models...")
spacy_de = spacy.load('de_core_news_sm')
spacy_en = spacy.load('en_core_web_sm')

def tokenize_de(text):
    return [tok.text.lower() for tok in spacy_de.tokenizer(text)]

def tokenize_en(text):
    return [tok.text.lower() for tok in spacy_en.tokenizer(text)]

class TranslationDataset(Dataset):
    def __init__(self, filepath, max_sentences=None):
        self.data = []
        with open(filepath, encoding='utf-8') as f:
            lines = f.read().strip().split('\n')
        
        # Format: "English \t German \t Attribution"
        for line in lines[:max_sentences]:
            parts = line.split('\t')
            if len(parts) >= 2:
                en_text, de_text = parts[0], parts[1]
                self.data.append((de_text, en_text)) # Store as (German, English)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

print(f"Reading first {MAX_SENTENCES} sentences from {FILENAME}...")
dataset = TranslationDataset(FILENAME, max_sentences=MAX_SENTENCES)

# --- 4. BUILD VOCABULARY ---
print("Building Vocabulary (this takes a moment)...")
def build_vocab(dataset, tokenizer, index):
    counter = Counter()
    for item in dataset:
        tokens = tokenizer(item[index])
        counter.update(tokens)
    
    stoi = {'<unk>': 0, '<pad>': 1, '<bos>': 2, '<eos>': 3}
    itos = {0: '<unk>', 1: '<pad>', 2: '<bos>', 3: '<eos>'}
    
    idx = 4
    for word, count in counter.most_common(MAX_VOCAB_SIZE):
        stoi[word] = idx
        itos[idx] = word
        idx += 1
    return stoi, itos

stoi_de, itos_de = build_vocab(dataset, tokenize_de, 0) # German is index 0
stoi_en, itos_en = build_vocab(dataset, tokenize_en, 1) # English is index 1

print(f"German Vocab: {len(stoi_de)} | English Vocab: {len(stoi_en)}")

# --- 5. BATCHING & PADDING ---
def collate_fn(batch):
    src_batch, trg_batch = [], []
    for src_text, trg_text in batch:
        # Process German
        src_tokens = [stoi_de.get(t, stoi_de['<unk>']) for t in tokenize_de(src_text)]
        src_tensor = torch.tensor([stoi_de['<bos>']] + src_tokens + [stoi_de['<eos>']], dtype=torch.long)
        src_batch.append(src_tensor)
        
        # Process English
        trg_tokens = [stoi_en.get(t, stoi_en['<unk>']) for t in tokenize_en(trg_text)]
        trg_tensor = torch.tensor([stoi_en['<bos>']] + trg_tokens + [stoi_en['<eos>']], dtype=torch.long)
        trg_batch.append(trg_tensor)
    
    # Pad sequences so they are all the same length
    src_padded = pad_sequence(src_batch, padding_value=stoi_de['<pad>'])
    trg_padded = pad_sequence(trg_batch, padding_value=stoi_en['<pad>'])
    
    return src_padded.to(DEVICE), trg_padded.to(DEVICE)

dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn, shuffle=True)

# --- 6. MODEL ARCHITECTURE (Same as before) ---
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

# --- 7. TRAINING LOOP ---
INPUT_DIM = len(stoi_de)
OUTPUT_DIM = len(stoi_en)
enc = Encoder(INPUT_DIM, 256, 512, 0.5)
dec = Decoder(OUTPUT_DIM, 256, 512, 0.5)
model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)

optimizer = optim.Adam(model.parameters())
# Ignore padding index in loss calculation
criterion = nn.CrossEntropyLoss(ignore_index=stoi_en['<pad>'])

print("Starting Training (Press Ctrl+C to stop early)...")
NUM_EPOCHS = 10

for epoch in range(NUM_EPOCHS):
    model.train()
    epoch_loss = 0
    
    for i, (src, trg) in enumerate(dataloader):
        optimizer.zero_grad()
        output = model(src, trg)
        
        output_dim = output.shape[-1]
        output = output[1:].view(-1, output_dim)
        trg = trg[1:].view(-1)
        
        loss = criterion(output, trg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1) # Prevent exploding gradients
        optimizer.step()
        
        epoch_loss += loss.item()
        
        # Print progress every 100 batches
        if i % 100 == 0:
            print(f"Epoch {epoch+1} | Batch {i}/{len(dataloader)} | Loss: {loss.item():.4f}")
            
    print(f"--- Epoch {epoch+1} Complete | Avg Loss: {epoch_loss / len(dataloader):.4f} ---")
    
    # Save the model after every epoch
    torch.save(model.state_dict(), 'german_model_big.pt')
    print("Model Saved.")

# --- 8. TRANSLATOR TEST ---
def translate(sentence):
    model.eval()
    tokens = [tok.text.lower() for tok in spacy_de.tokenizer(sentence)]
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
    return " ".join(trg_tokens[1:-1])

print("\n--- TEST TRANSLATIONS ---")
print(f"Original: 'Guten Morgen' -> {translate('Guten Morgen')}")
print(f"Original: 'Ich gehe nach Hause' -> {translate('Ich gehe nach Hause')}")