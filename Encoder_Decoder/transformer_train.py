import math
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import spacy
import pickle

# =========================
# Thiết bị
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# =========================
# Hyperparameters Transformer
# =========================
D_MODEL = 384        # kích thước embedding / d_model
NHEAD = 8              # số head attention
NUM_ENCODER_LAYERS = 4
NUM_DECODER_LAYERS = 4
DIM_FF = 1536         # feedforward dim
DROPOUT = 0.1

MAX_VOCAB_SIZE = 10_000
BATCH_SIZE = 64
N_EPOCHS = 30
PATIENCE = 8           # early stopping
MIN_DELTA = 5e-4

# =========================
# Tokenizers & Special tokens (spaCy)
# =========================

spacy_en = spacy.load("en_core_web_sm")
spacy_fr = spacy.load("fr_core_news_sm")

def en_tokenizer(text: str):
    return [tok.text.lower() for tok in spacy_en.tokenizer(text)]

def fr_tokenizer(text: str):
    return [tok.text.lower() for tok in spacy_fr.tokenizer(text)]

unk_token = "<unk>"
pad_token = "<pad>"
sos_token = "<sos>"
eos_token = "<eos>"

SPECIAL_TOKENS = [unk_token, pad_token, sos_token, eos_token]


# =========================
# 1. Đọc song ngữ + vocab
# =========================

def read_parallel_corpus(src_path: str, trg_path: str):
    with open(src_path, encoding="utf8") as f_src, open(trg_path, encoding="utf8") as f_trg:
        for src_line, trg_line in zip(f_src, f_trg):
            src_line = src_line.strip()
            trg_line = trg_line.strip()
            if not src_line or not trg_line:
                continue
            yield src_line, trg_line


class SimpleVocab:
    """
    Vocab đơn giản thay thế torchtext.vocab.Vocab.
    """
    def __init__(self, tokens, specials):
        self.itos = specials + tokens
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.default_index = self.stoi[unk_token]

    def __call__(self, token_list):
        return [self.stoi.get(tok, self.default_index) for tok in token_list]

    def __getitem__(self, key):
        if isinstance(key, int):
            return self.itos[key]
        return self.stoi.get(key, self.default_index)

    def lookup_token(self, idx: int) -> str:
        return self.itos[idx]

    def set_default_index(self, idx: int):
        self.default_index = idx

    def __len__(self):
        return len(self.itos)


def build_vocabs(train_en, train_fr, max_size=10_000):
    def build_vocab_one(corpus_path_src, corpus_path_trg, lang):
        tokenizer = en_tokenizer if lang == "en" else fr_tokenizer
        freq = {}

        for src, trg in read_parallel_corpus(corpus_path_src, corpus_path_trg):
            text = src if lang == "en" else trg
            for tok in tokenizer(text):
                freq[tok] = freq.get(tok, 0) + 1

        sorted_tokens = sorted(freq.items(), key=lambda x: -x[1])
        sorted_tokens = [tok for tok, _ in sorted_tokens[: max_size - len(SPECIAL_TOKENS)]]

        vocab = SimpleVocab(sorted_tokens, SPECIAL_TOKENS)
        vocab.set_default_index(vocab.stoi[unk_token])
        return vocab

    en_vocabulary = build_vocab_one(train_en, train_fr, "en")
    fr_vocabulary = build_vocab_one(train_en, train_fr, "fr")

    return en_vocabulary, fr_vocabulary


# =========================
# 2. Dataset & Collate
# =========================

class TranslationDataset(Dataset):
    def __init__(self, src_path: str, trg_path: str, en_vocabulary, fr_vocabulary):
        self.pairs: List[Tuple[str, str]] = list(read_parallel_corpus(src_path, trg_path))
        self.en_vocabulary = en_vocabulary
        self.fr_vocabulary = fr_vocabulary

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, trg = self.pairs[idx]
        src_tokens = [sos_token] + en_tokenizer(src) + [eos_token]
        trg_tokens = [sos_token] + fr_tokenizer(trg) + [eos_token]

        src_ids = torch.tensor(self.en_vocabulary(src_tokens), dtype=torch.long)
        trg_ids = torch.tensor(self.fr_vocabulary(trg_tokens), dtype=torch.long)
        return src_ids, trg_ids


def collate_fn(batch, pad_idx_src: int, pad_idx_trg: int):
    src_seqs, trg_seqs = zip(*batch)

    src_lengths = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
    trg_lengths = torch.tensor([len(t) for t in trg_seqs], dtype=torch.long)

    sorted_indices = torch.argsort(src_lengths, descending=True)
    src_seqs = [src_seqs[i] for i in sorted_indices]
    trg_seqs = [trg_seqs[i] for i in sorted_indices]
    src_lengths = src_lengths[sorted_indices]
    trg_lengths = trg_lengths[sorted_indices]

    src_padded = pad_sequence(src_seqs, padding_value=pad_idx_src)  # (src_len, batch)
    trg_padded = pad_sequence(trg_seqs, padding_value=pad_idx_trg)  # (trg_len, batch)

    return src_padded.to(DEVICE), src_lengths.to(DEVICE), \
        trg_padded.to(DEVICE), trg_lengths.to(DEVICE)


# =========================
# 3. Positional Encoding
# =========================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        seq_len = x.size(0)
        x = x + self.pe[:seq_len]
        return self.dropout(x)


# =========================
# 4. Seq2Seq Transformer
# =========================

class Seq2SeqTransformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        trg_vocab_size: int,
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        pad_idx_src: int,
        pad_idx_trg: int,
    ):
        super().__init__()
        self.src_tok_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx_src)
        self.trg_tok_emb = nn.Embedding(trg_vocab_size, d_model, padding_idx=pad_idx_trg)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        self.pos_decoder = PositionalEncoding(d_model, dropout=dropout)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False,
        )
        self.generator = nn.Linear(d_model, trg_vocab_size)
        self.generator.weight = self.trg_tok_emb.weight

        self.d_model = d_model
        self.pad_idx_src = pad_idx_src
        self.pad_idx_trg = pad_idx_trg

    def _generate_square_subsequent_mask(self, sz: int) -> torch.Tensor:
        mask = torch.triu(torch.ones(sz, sz, device=DEVICE), 1)
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask

    def make_masks(self, src, trg_input):
        src_key_padding_mask = (src == self.pad_idx_src).transpose(0, 1)
        trg_key_padding_mask = (trg_input == self.pad_idx_trg).transpose(0, 1)
        tgt_mask = self._generate_square_subsequent_mask(trg_input.size(0))
        return tgt_mask, src_key_padding_mask, trg_key_padding_mask

    def encode(self, src):
        src_emb = self.src_tok_emb(src) * math.sqrt(self.d_model)
        src_emb = self.pos_encoder(src_emb)
        return src_emb

    def forward(self, src, trg_input):
        tgt_mask, src_key_padding_mask, trg_key_padding_mask = self.make_masks(src, trg_input)

        src_emb = self.encode(src)
        trg_emb = self.trg_tok_emb(trg_input) * math.sqrt(self.d_model)
        trg_emb = self.pos_decoder(trg_emb)

        output = self.transformer(
            src_emb,
            trg_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=trg_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )

        logits = self.generator(output)
        return logits

    def encode_full(self, src):
        src_key_padding_mask = (src == self.pad_idx_src).transpose(0, 1)
        src_emb = self.src_tok_emb(src) * math.sqrt(self.d_model)
        src_emb = self.pos_encoder(src_emb)
        memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
        return memory, src_key_padding_mask


# =========================
# 5. Train & Evaluate
# =========================

def train_one_epoch(model, dataloader, optimizer, criterion, pad_idx_trg: int):
    model.train()
    epoch_loss = 0.0

    for src, _, trg, _ in dataloader:
        src = src.to(DEVICE)
        trg = trg.to(DEVICE)

        trg_input = trg[:-1, :]
        trg_y = trg[1:, :]

        optimizer.zero_grad()
        logits = model(src, trg_input)

        output_dim = logits.shape[-1]
        logits = logits.view(-1, output_dim)
        trg_y = trg_y.reshape(-1)

        loss = criterion(logits, trg_y)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, criterion, pad_idx_trg: int):
    model.eval()
    epoch_loss = 0.0

    for src, _, trg, _ in dataloader:
        src = src.to(DEVICE)
        trg = trg.to(DEVICE)

        trg_input = trg[:-1, :]
        trg_y = trg[1:, :]

        logits = model(src, trg_input)
        output_dim = logits.shape[-1]
        logits = logits.view(-1, output_dim)
        trg_y = trg_y.reshape(-1)

        loss = criterion(logits, trg_y)
        epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


# =========================
# 6. Dịch câu - Greedy (tham khảo)
# =========================

@torch.no_grad()
def translate_sentence_greedy(
    sentence: str,
    model: Seq2SeqTransformer,
    en_vocabulary,
    fr_vocabulary,
    max_len: int = 50,
):
    model.eval()

    tokens = [sos_token] + en_tokenizer(sentence) + [eos_token]
    src_ids = torch.tensor(
        en_vocabulary(tokens),
        dtype=torch.long,
        device=DEVICE
    ).unsqueeze(1)  # (src_len, 1)

    memory, src_key_padding_mask = model.encode_full(src_ids)

    ys = torch.tensor([[fr_vocabulary[sos_token]]], dtype=torch.long, device=DEVICE)

    for _ in range(max_len):
        tgt_mask = model._generate_square_subsequent_mask(ys.size(0))
        trg_key_padding_mask = (ys == model.pad_idx_trg).transpose(0, 1)

        out = model.transformer.decoder(
            tgt=model.pos_decoder(model.trg_tok_emb(ys) * math.sqrt(model.d_model)),
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=trg_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        logits = model.generator(out[-1])
        next_token = logits.argmax(dim=-1).item()

        ys = torch.cat(
            [ys, torch.tensor([[next_token]], dtype=torch.long, device=DEVICE)], dim=0
        )

        if next_token == fr_vocabulary[eos_token]:
            break

    ids = ys.squeeze(1).tolist()[1:]  # bỏ <sos>
    tokens_trg = []
    for idx in ids:
        if idx == fr_vocabulary[eos_token]:
            break
        tokens_trg.append(fr_vocabulary.lookup_token(idx))

    return " ".join(tokens_trg)


# =========================
# 7. Dịch câu - BEAM SEARCH
# =========================

@torch.no_grad()
def translate_sentence_beam(
    sentence: str,
    model: Seq2SeqTransformer,
    en_vocabulary,
    fr_vocabulary,
    beam_size: int = 8,
    max_len: int = 70,
    alpha: float = 0.7,
):
    """
    Beam search cho Transformer, batch=1.
    """
    model.eval()

    tokens = [sos_token] + en_tokenizer(sentence) + [eos_token]
    src_ids = torch.tensor(
        en_vocabulary(tokens),
        dtype=torch.long,
        device=DEVICE
    ).unsqueeze(1)  # (src_len, 1)

    memory, src_key_padding_mask = model.encode_full(src_ids)

    start_id = fr_vocabulary[sos_token]
    end_id = fr_vocabulary[eos_token]

    # mỗi beam: (log_prob, [seq_ids])
    beams = [(0.0, [start_id])]
    completed = []

    for _ in range(max_len):
        new_beams = []

        for log_p, seq in beams:
            last_token = seq[-1]
            if last_token == end_id:
                completed.append((log_p, seq))
                continue

            ys = torch.tensor(seq, dtype=torch.long, device=DEVICE).unsqueeze(1)  # (t,1)
            tgt_mask = model._generate_square_subsequent_mask(ys.size(0))
            trg_key_padding_mask = (ys == model.pad_idx_trg).transpose(0, 1)

            out = model.transformer.decoder(
                tgt=model.pos_decoder(model.trg_tok_emb(ys) * math.sqrt(model.d_model)),
                memory=memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=trg_key_padding_mask,
                memory_key_padding_mask=src_key_padding_mask,
            )
            logits = model.generator(out[-1])  # (1, vocab)
            log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)  # (vocab,)

            topk_log_probs, topk_indices = torch.topk(log_probs, beam_size)

            for lp, idx in zip(topk_log_probs, topk_indices):
                new_seq = seq + [idx.item()]
                new_beams.append((log_p + lp.item(), new_seq))

        if not new_beams:
            break

        new_beams.sort(key=lambda x: x[0], reverse=True)
        beams = new_beams[:beam_size]

    if not completed:
        completed = beams

    def length_penalty(log_p, seq_len, alpha):
        return log_p / (((5 + seq_len) / (5 + 1)) ** alpha)

    # mỗi item: (log_p, seq)
    scored = []
    for log_p, seq in completed:
        # trừ 1 vì không tính <sos>
        lp = length_penalty(log_p, len(seq) - 1, alpha)
        scored.append((lp, seq))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_seq = scored[0][1]

    trimmed = []
    for idx in best_seq[1:]:
        if idx == end_id:
            break
        trimmed.append(idx)

    tokens_trg = [fr_vocabulary.lookup_token(i) for i in trimmed]
    return " ".join(tokens_trg)


# =========================
# 8. Main
# =========================

def main():
    train_en = "data/Train/train.en"
    train_fr = "data/Train/train.fr"
    valid_en = "data/Val/val.en"
    valid_fr = "data/Val/val.fr"

    print("Building vocab...")
    en_vocab, fr_vocab = build_vocabs(train_en, train_fr, max_size=MAX_VOCAB_SIZE)
    print(f"  Vocab EN size: {len(en_vocab)}")
    print(f"  Vocab FR size: {len(fr_vocab)}")

    pad_idx_src = en_vocab[pad_token]
    pad_idx_trg = fr_vocab[pad_token]

    train_dataset = TranslationDataset(train_en, train_fr, en_vocab, fr_vocab)
    valid_dataset = TranslationDataset(valid_en, valid_fr, en_vocab, fr_vocab)

    def collate(batch):
        return collate_fn(batch, pad_idx_src, pad_idx_trg)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
    )

    model = Seq2SeqTransformer(
        src_vocab_size=len(en_vocab),
        trg_vocab_size=len(fr_vocab),
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FF,
        dropout=DROPOUT,
        pad_idx_src=pad_idx_src,
        pad_idx_trg=pad_idx_trg,
    ).to(DEVICE)

    # Có thể thêm label_smoothing=0.1 để cải thiện
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx_trg,label_smoothing=0.05)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_valid_loss = float("inf")
    epochs_no_improve = 0

    train_losses = []
    valid_losses = []

    for epoch in range(1, N_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, pad_idx_trg)
        valid_loss = evaluate(model, valid_loader, criterion, pad_idx_trg)
        scheduler.step(valid_loss)

        train_losses.append(train_loss)
        valid_losses.append(valid_loss)

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.3f} | Train PPL: {math.exp(train_loss):.2f} | "
            f"Val Loss: {valid_loss:.3f} | Val PPL: {math.exp(valid_loss):.2f}"
        )

        if best_valid_loss - valid_loss > MIN_DELTA:
            best_valid_loss = valid_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), "transformer_seq2seq.pt")
            print("  => Saved best Transformer model (transformer_seq2seq.pt)")
        else:
            epochs_no_improve += 1
            print(f"  => Không cải thiện {epochs_no_improve}/{PATIENCE} epoch")

            if epochs_no_improve >= PATIENCE:
                print("Early stopping, dừng training.")
                break
        
        with open("loss_transformer.pkl", "wb") as f:
            pickle.dump(
                {
                    "train_losses": train_losses,
                    "valid_losses": valid_losses,
                },
                f,
            )

    print("Done training!")

    # Dịch thử bằng beam search
    test_sentence = "This is a small test sentence."
    print("Source:", test_sentence)
    print("Translation (beam):", translate_sentence_beam(test_sentence, model, en_vocab, fr_vocab, beam_size=8, max_len=70, alpha=0.7))


if __name__ == "__main__":
    main()
