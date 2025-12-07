import math
import random
from typing import List, Tuple
import os
import pickle 
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

# from torchtext.data.utils import get_tokenizer
# from torchtext.vocab import build_vocab_from_iterator

import spacy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Hyperparameters toàn cục
# =========================
HID_DIM = 768      # giống giá trị bạn đang dùng khi train
N_LAYERS = 3
ENC_EMB_DIM = 256
DEC_EMB_DIM = 256
DROPOUT = 0.3

# Nếu muốn bật/tắt attention cho cả train/inference/eval
USE_ATTENTION = True

# =========================
# 1. Tokenizer & Vocab
# =========================

# spaCy tokenizer
# spaCy tokenizer (không dùng torchtext)
spacy_en = spacy.load("en_core_web_sm")
spacy_fr = spacy.load("fr_core_news_sm")

def en_tokenizer(text: str):
    return [tok.text for tok in spacy_en.tokenizer(text)]

def fr_tokenizer(text: str):
    return [tok.text for tok in spacy_fr.tokenizer(text)]


# Các token đặc biệt
unk_token = "<unk>"
pad_token = "<pad>"
sos_token = "<sos>"
eos_token = "<eos>"

SPECIAL_TOKENS = [unk_token, pad_token, sos_token, eos_token]


def read_parallel_corpus(src_path: str, trg_path: str):
    with open(src_path, encoding="utf8") as f_src, open(trg_path, encoding="utf8") as f_trg:
        for src_line, trg_line in zip(f_src, f_trg):
            src_line = src_line.strip()
            trg_line = trg_line.strip()
            if not src_line or not trg_line:
                continue
            yield src_line, trg_line


def yield_tokens(corpus_path_src: str, corpus_path_trg: str, lang: str):
    """Dùng để build vocab."""
    tokenizer = en_tokenizer if lang == "en" else fr_tokenizer
    for src, trg in read_parallel_corpus(corpus_path_src, corpus_path_trg):
        text = src if lang == "en" else trg
        yield tokenizer(text)

class SimpleVocab:
    def __init__(self, tokens, specials):
        # specials trước
        self.itos = specials + tokens
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        # default index cho UNK
        self.default_index = self.stoi[unk_token]

    def __call__(self, token_list):
        # chuyển list token -> list id
        return [self.stoi.get(tok, self.default_index) for tok in token_list]

    def __getitem__(self, key):
        # cho phép dùng vocab[...] như torchtext.Vocab
        # - nếu key là str -> trả về id
        # - nếu key là int -> trả về token
        if isinstance(key, int):
            return self.itos[key]
        return self.stoi.get(key, self.default_index)

    def lookup_token(self, idx):
        return self.itos[idx]

    def set_default_index(self, idx):
        self.default_index = idx

    def __len__(self):
        return len(self.itos)

def build_vocabs(train_en, train_fr, max_size=10000):
    def build_vocab_one(corpus_path_src, corpus_path_trg, lang):
        tokenizer = en_tokenizer if lang == "en" else fr_tokenizer
        freq = {}

        for src, trg in read_parallel_corpus(corpus_path_src, corpus_path_trg):
            text = src if lang == "en" else trg
            for tok in tokenizer(text):
                freq[tok] = freq.get(tok, 0) + 1

        # Lấy top tokens
        sorted_tokens = sorted(freq.items(), key=lambda x: -x[1])
        sorted_tokens = [tok for tok, _ in sorted_tokens[: max_size - len(SPECIAL_TOKENS)]]

        # Tạo vocab đơn giản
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
    """
    batch: list[(src_tensor, trg_tensor)]
    Trả về:
        src_padded, src_lengths, trg_padded, trg_lengths
        và đã được sắp xếp theo src_lengths giảm dần.
    """
    src_seqs, trg_seqs = zip(*batch)

    src_lengths = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
    trg_lengths = torch.tensor([len(t) for t in trg_seqs], dtype=torch.long)

    # Sắp xếp theo độ dài giảm dần để dùng pack_padded_sequence với enforce_sorted=True
    sorted_indices = torch.argsort(src_lengths, descending=True)
    src_seqs = [src_seqs[i] for i in sorted_indices]
    trg_seqs = [trg_seqs[i] for i in sorted_indices]
    src_lengths = src_lengths[sorted_indices]
    trg_lengths = trg_lengths[sorted_indices]

    src_padded = pad_sequence(src_seqs, padding_value=pad_idx_src)
    trg_padded = pad_sequence(trg_seqs, padding_value=pad_idx_trg)

    # shape hiện tại: (max_len, batch)
    return src_padded.to(DEVICE), src_lengths.to(DEVICE), \
        trg_padded.to(DEVICE), trg_lengths.to(DEVICE)


# =========================
# 3. Encoder & Decoder
# =========================

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, n_layers, dropout, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
        )

    def forward(self, src, src_lengths):
        """
        src: (src_len, batch)
        src_lengths: (batch,)
        """
        embedded = self.embedding(src)  # (src_len, batch, emb_dim)
        packed = pack_padded_sequence(embedded, src_lengths.cpu(), enforce_sorted=True)
        outputs, (hidden, cell) = self.lstm(packed)
        outputs, _ = pad_packed_sequence(outputs)  # (src_len, batch, hidden_dim)
        # hidden, cell shape: (n_layers, batch, hidden_dim)
        return outputs, (hidden, cell)


class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hidden_dim, n_layers, dropout, pad_idx):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, cell):
        """
        input: (batch,)  – token id tại thời điểm t
        hidden, cell: (n_layers, batch, hidden_dim)
        """
        input = input.unsqueeze(0)          # (1, batch)
        embedded = self.dropout(self.embedding(input))  # (1, batch, emb_dim)

        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        # output: (1, batch, hidden_dim)
        prediction = self.fc_out(output.squeeze(0))  # (batch, output_dim)
        return prediction, hidden, cell
class AttnDecoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hidden_dim, n_layers, dropout, pad_idx):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        # Luong: concat(output, context) -> hidden -> vocab
        self.attn_combine = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

        self.use_attention = True  # để beam search/translate biết decoder này có attention

    def forward(self, input, hidden, cell, encoder_outputs):
        """
        input: (batch,)
        hidden, cell: (n_layers, batch, hidden_dim)
        encoder_outputs: (src_len, batch, hidden_dim)
        """
        input = input.unsqueeze(0)  # (1, batch)
        embedded = self.dropout(self.embedding(input))  # (1, batch, emb_dim)

        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        # output: (1, batch, hidden_dim)

        # ----- Luong dot attention -----
        # encoder_outputs: (src_len, batch, hidden)
        # output: (1, batch, hidden)
        enc = encoder_outputs.permute(1, 0, 2)        # (batch, src_len, hidden)
        dec = output.permute(1, 2, 0)                 # (batch, hidden, 1)

        # score = enc * dec  (dot product)
        attn_scores = torch.bmm(enc, dec).squeeze(2)  # (batch, src_len)
        attn_weights = torch.softmax(attn_scores, dim=1)  # (batch, src_len)

        # context = sum(alpha * h_s)
        context = torch.bmm(attn_weights.unsqueeze(1), enc)  # (batch, 1, hidden)
        context = context.squeeze(1)                         # (batch, hidden)

        output = output.squeeze(0)                           # (batch, hidden)

        # concat + linear + tanh
        concat = torch.cat((output, context), dim=1)         # (batch, 2*hidden)
        energy = torch.tanh(self.attn_combine(concat))       # (batch, hidden)

        prediction = self.fc_out(energy)                     # (batch, output_dim)
        return prediction, hidden, cell, attn_weights


# =========================
# 4. Seq2Seq Wrapper
# =========================

class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, pad_idx_trg: int):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pad_idx_trg = pad_idx_trg

    def forward(self, src, src_lengths, trg, teacher_forcing_ratio=0.5):
        """
        src: (src_len, batch)
        trg: (trg_len, batch)
        """
        batch_size = src.shape[1]
        trg_len = trg.shape[0]
        trg_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(trg_len, batch_size, trg_vocab_size, device=DEVICE)

        encoder_outputs, (hidden, cell) = self.encoder(src, src_lengths)

        # token đầu vào của decoder: <sos> của target
        input = trg[0, :]   # (batch,)

        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[t] = output

            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)  # (batch,)

            input = trg[t] if teacher_force else top1

        return outputs
class Seq2SeqAttn(nn.Module):
    def __init__(self, encoder: Encoder, decoder: AttnDecoder, pad_idx_trg: int):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pad_idx_trg = pad_idx_trg

    def forward(self, src, src_lengths, trg, teacher_forcing_ratio=0.5):
        """
        src: (src_len, batch)
        trg: (trg_len, batch)
        """
        batch_size = src.shape[1]
        trg_len = trg.shape[0]
        trg_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(trg_len, batch_size, trg_vocab_size, device=DEVICE)

        encoder_outputs, (hidden, cell) = self.encoder(src, src_lengths)

        input = trg[0, :]  # <sos>

        for t in range(1, trg_len):
            output, hidden, cell, _ = self.decoder(input, hidden, cell, encoder_outputs)
            outputs[t] = output

            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)  # (batch,)

            input = trg[t] if teacher_force else top1

        return outputs


# =========================
# 5. Train & Evaluate
# =========================

def train_one_epoch(model, dataloader, optimizer, criterion, clip=1.0):
    model.train()
    epoch_loss = 0

    for src, src_lengths, trg, _ in dataloader:
        optimizer.zero_grad()

        output = model(src, src_lengths, trg, teacher_forcing_ratio=0.5)
        # output: (trg_len, batch, vocab_size)
        output_dim = output.shape[-1]

        # Bỏ token đầu tiên (<sos>) để tính loss
        output = output[1:].view(-1, output_dim)   # ((trg_len-1)*batch, vocab_size)
        trg = trg[1:].reshape(-1)                  # ((trg_len-1)*batch,)

        loss = criterion(output, trg)
        loss.backward()

        # Gradient clipping để tránh exploding gradient
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

        optimizer.step()
        epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, criterion):
    model.eval()
    epoch_loss = 0

    for src, src_lengths, trg, _ in dataloader:
        output = model(src, src_lengths, trg, teacher_forcing_ratio=0.0)
        output_dim = output.shape[-1]

        output = output[1:].view(-1, output_dim)
        trg = trg[1:].reshape(-1)

        loss = criterion(output, trg)
        epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


# =========================
# 6. Hàm dịch câu (Inference)
# =========================

def translate_sentence(
    sentence: str,
    model,
    en_vocabulary,
    fr_vocabulary,
    max_len: int = 50,
):
    model.eval()

    # Tokenize câu nguồn
    tokens = [sos_token] + en_tokenizer(sentence) + [eos_token]
    src_ids = torch.tensor(
        en_vocabulary(tokens),
        dtype=torch.long,
        device=DEVICE
    ).unsqueeze(1)  # (src_len, 1)
    src_length = torch.tensor([len(tokens)], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        # encoder_outputs: (src_len, 1, hidden)
        encoder_outputs, (hidden, cell) = model.encoder(src_ids, src_length)

    # Bắt đầu từ <sos> bên phía target
    trg_indices = [fr_vocabulary[sos_token]]
    cur_token = torch.tensor([fr_vocabulary[sos_token]], dtype=torch.long, device=DEVICE)

    for _ in range(max_len):
        with torch.no_grad():
            dec = model.decoder

            # Nếu decoder có attention (AttnDecoder) thì forward 4 tham số
            if getattr(dec, "use_attention", False):
                output, hidden, cell, _ = dec(cur_token, hidden, cell, encoder_outputs)
            else:
                # Decoder thường (không attention)
                output, hidden, cell = dec(cur_token, hidden, cell)

            # Greedy decoding: chọn token có xác suất cao nhất
            top1 = output.argmax(1).item()

        if top1 == fr_vocabulary[eos_token]:
            break

        trg_indices.append(top1)
        cur_token = torch.tensor([top1], dtype=torch.long, device=DEVICE)

    # Bỏ <sos>
    trg_tokens = [fr_vocabulary.lookup_token(idx) for idx in trg_indices[1:]]
    return " ".join(trg_tokens)

# Thêm Beam Search
def translate_sentence_beam(
    sentence: str,
    model,
    en_vocabulary,
    fr_vocabulary,
    beam_size: int = 5,
    max_len: int = 50,
):
    """
    Beam search cho cả mô hình có hoặc không có attention.
    """
    model.eval()

    tokens = [sos_token] + en_tokenizer(sentence) + [eos_token]
    src_ids = torch.tensor(en_vocabulary(tokens), dtype=torch.long, device=DEVICE).unsqueeze(1)
    src_length = torch.tensor([len(tokens)], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        encoder_outputs, (hidden, cell) = model.encoder(src_ids, src_length)

    # Each beam: (log_prob, seq, hidden, cell)
    start_id = fr_vocabulary[sos_token]
    end_id = fr_vocabulary[eos_token]

    beams = [(0.0, [start_id], hidden, cell)]
    completed = []

    def decode_step(input_token, hidden, cell):
        # Hỗ trợ cả decoder thường và decoder có attention
        dec = model.decoder
        if getattr(dec, "use_attention", False):
            output, hidden_new, cell_new, _ = dec(input_token, hidden, cell, encoder_outputs)
        else:
            output, hidden_new, cell_new = dec(input_token, hidden, cell)
        return output, hidden_new, cell_new

    with torch.no_grad():
        for _ in range(max_len):
            new_beams = []

            for log_prob, seq, h, c in beams:
                last_token = seq[-1]
                if last_token == end_id:
                    completed.append((log_prob, seq))
                    continue

                input_token = torch.tensor([last_token], dtype=torch.long, device=DEVICE)
                output, h_new, c_new = decode_step(input_token, h, c)  # output: (batch=1, vocab)

                log_probs = torch.log_softmax(output, dim=1).squeeze(0)  # (vocab,)
                topk_log_probs, topk_indices = torch.topk(log_probs, beam_size)

                for lp, idx in zip(topk_log_probs, topk_indices):
                    new_seq = seq + [idx.item()]
                    new_beams.append((log_prob + lp.item(), new_seq, h_new, c_new))

            if not new_beams:
                break

            # Giữ lại top beam_size
            new_beams.sort(key=lambda x: x[0], reverse=True)
            beams = new_beams[:beam_size]

        if not completed:
            completed = beams

        # chọn câu có log_prob cao nhất
        completed.sort(key=lambda x: x[0], reverse=True)
        best_seq = completed[0][1]

    # bỏ <sos> và dừng ở <eos> nếu có
    trimmed = []
    for idx in best_seq[1:]:
        if idx == end_id:
            break
        trimmed.append(idx)

    trg_tokens = [fr_vocabulary.lookup_token(idx) for idx in trimmed]
    return " ".join(trg_tokens)


# Hàm để xuất thông tin train lên console khi chạy file này
def save_checkpoint(model, optimizer, epoch, best_valid_loss, path="checkpoint1.pt"):
    """
    Lưu checkpoint:
      - trạng thái model
      - trạng thái optimizer
      - epoch hiện tại
      - best_valid_loss (để tiếp tục train nếu muốn)
    """
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_valid_loss": best_valid_loss,
    }
    torch.save(state, path)
    print(f"  => Đã lưu checkpoint vào {path}")


# =========================
# 7. Main
# =========================
def main():
    train_en = "data/Train/train.en"
    train_fr = "data/Train/train.fr"
    valid_en = "data/Val/val.en"
    valid_fr = "data/Val/val.fr"

    # 1) Build vocab
    print("Building vocab...")
    en_vocab, fr_vocab = build_vocabs(train_en, train_fr, max_size=10_000)

    pad_idx_src = en_vocab[pad_token]
    pad_idx_trg = fr_vocab[pad_token]

    # 2) Dataset & DataLoader
    train_dataset = TranslationDataset(train_en, train_fr, en_vocab, fr_vocab)
    valid_dataset = TranslationDataset(valid_en, valid_fr, en_vocab, fr_vocab)

    def collate(batch):
        return collate_fn(batch, pad_idx_src, pad_idx_trg)

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,   # shuffle trước, collate sẽ sort lại theo length
        collate_fn=collate,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=64,
        shuffle=False,
        collate_fn=collate,
    )

    # 3) Model
    INPUT_DIM = len(en_vocab)
    OUTPUT_DIM = len(fr_vocab)

    enc = Encoder(INPUT_DIM, ENC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, pad_idx_src)
    if USE_ATTENTION:
        dec = AttnDecoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, pad_idx_trg)
        model = Seq2SeqAttn(enc, dec, pad_idx_trg).to(DEVICE)
    else:
        dec = Decoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, pad_idx_trg)
        model = Seq2Seq(enc, dec, pad_idx_trg).to(DEVICE)

    # 4) Training setup
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx_trg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    N_EPOCHS = 15
    PATIENCE = 3          # early stopping nếu không cải thiện sau 3 epoch
    best_valid_loss = float("inf")
    epochs_no_improve = 0

    start_epoch = 1
    history = {"train": [], "val": []}
    # Nếu muốn tiếp tục train từ checkpoint thì bỏ comment 4 dòng dưới:
    # model, optimizer, start_epoch, best_valid_loss = load_checkpoint(
    #     model, optimizer, path="checkpoint.pt", map_location=DEVICE
    # )

    for epoch in range(start_epoch, N_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        valid_loss = evaluate(model, valid_loader, criterion)
        scheduler.step(valid_loss)

        # cập nhật history
        history["train"].append(train_loss)
        history["val"].append(valid_loss)

        # lưu ra file để plot sau
        with open("loss_history_attn.pkl", "wb") as f:
            pickle.dump(history, f)

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.3f} | Train PPL: {math.exp(train_loss):.2f} | "
            f"Val Loss: {valid_loss:.3f} | Val PPL: {math.exp(valid_loss):.2f}"
        )


        # ----- EARLY STOPPING + CHECKPOINT -----
        if valid_loss < best_valid_loss - 1e-4:
            # có cải thiện
            best_valid_loss = valid_loss
            epochs_no_improve = 0

            # lưu best model riêng (chỉ state_dict)
            torch.save(model.state_dict(), "best_seq2seq_attn.pt")
            print("  => Saved best model (best_seq2seq_attn.pt)")

            # lưu checkpoint đầy đủ (model + optimizer + epoch + best_valid_loss)
            save_checkpoint(model, optimizer, epoch, best_valid_loss, path="checkpoint.pt")
        else:
            epochs_no_improve += 1
            print(f"  => Không cải thiện {epochs_no_improve}/{PATIENCE} epoch")

            if epochs_no_improve >= PATIENCE:
                print("Early stopping được kích hoạt, dừng training.")
                break

    print("Done training!")
if __name__ == "__main__":
    main()
