import math
import random
import os
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import spacy
from nltk.translate.bleu_score import corpus_bleu

# =========================
# Cấu hình & seed
# =========================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PAD = "<pad>"
UNK = "<unk>"
SOS = "<sos>"
EOS = "<eos>"

EMB_DIM = 512
HID_DIM = 512
N_LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 64
MAX_VOCAB = 10000
MIN_FREQ = 2
N_EPOCHS = 15
TEACHER_FORCING = 0.5
CLIP = 1.0
LR = 1e-3
PATIENCE = 3
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================
# Vocab (giống src/vocab.py)
# =========================

from collections import Counter


def build_vocab(tokenized_texts: List[List[str]],
                max_vocab: int = MAX_VOCAB,
                min_freq: int = MIN_FREQ):
    """
    tokenized_texts: list[list[str]]
    return: (stoi, itos)
    """
    counter = Counter()
    for sent in tokenized_texts:
        counter.update(sent)

    words = [w for w, f in counter.items() if f >= min_freq]
    words = sorted(words, key=counter.get, reverse=True)[: max_vocab - 4]

    itos = [PAD, UNK, SOS, EOS] + words
    stoi = {w: i for i, w in enumerate(itos)}
    return stoi, itos


# =========================
# Tiền xử lý & dataset
# =========================


def load_parallel(src_path: str, trg_path: str) -> List[Tuple[str, str]]:
    """Đọc 2 file song song, strip + lower giống src/dataset.py."""
    with open(src_path, encoding="utf-8") as f_src, open(
        trg_path, encoding="utf-8"
    ) as f_trg:
        src_lines = [l.strip().lower() for l in f_src]
        trg_lines = [l.strip().lower() for l in f_trg]
    pairs = [(s, t) for s, t in zip(src_lines, trg_lines) if s and t]
    return pairs


def get_tokenizers():
    """Dùng spacy giống bộ code tách file."""
    spacy_en = spacy.load("en_core_web_sm")
    spacy_fr = spacy.load("fr_core_news_sm")

    def tok_en(text: str) -> List[str]:
        return [tok.text for tok in spacy_en.tokenizer(text)]

    def tok_fr(text: str) -> List[str]:
        return [tok.text for tok in spacy_fr.tokenizer(text)]

    return tok_en, tok_fr


def numericalize(tokens: List[str], stoi):
    """Convert list token -> list id, chèn SOS/EOS, dùng UNK nếu không có."""
    ids = [stoi.get(SOS)]
    for t in tokens:
        ids.append(stoi.get(t, stoi.get(UNK)))
    ids.append(stoi.get(EOS))
    return torch.tensor(ids, dtype=torch.long)


class NMTDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], src_stoi, trg_stoi, tok_en, tok_fr):
        self.data = []
        for src, trg in pairs:
            src_ids = numericalize(tok_en(src), src_stoi)
            trg_ids = numericalize(tok_fr(trg), trg_stoi)
            self.data.append((src_ids, trg_ids))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch, src_pad_idx: int, trg_pad_idx: int):
    """
    batch: list of (src_ids, trg_ids)
    Trả về:
      src: [batch, src_len]
      src_lens: [batch]
      trg: [batch, trg_len]
      trg_lens: [batch]
    """
    batch.sort(key=lambda x: len(x[0]), reverse=True)
    src_seqs, trg_seqs = zip(*batch)

    src_lens = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
    trg_lens = torch.tensor([len(s) for s in trg_seqs], dtype=torch.long)

    src_padded = pad_sequence(src_seqs, batch_first=True, padding_value=src_pad_idx)
    trg_padded = pad_sequence(trg_seqs, batch_first=True, padding_value=trg_pad_idx)

    return src_padded, src_lens, trg_padded, trg_lens


def build_dataloaders(
    train_pairs,
    valid_pairs,
    tok_en,
    tok_fr,
    batch_size: int = BATCH_SIZE,
):
    # build vocab từ train (giống code tách file)
    src_tokenized = [tok_en(s) for s, _ in train_pairs]
    trg_tokenized = [tok_fr(t) for _, t in train_pairs]

    src_stoi, src_itos = build_vocab(src_tokenized)
    trg_stoi, trg_itos = build_vocab(trg_tokenized)

    train_dataset = NMTDataset(train_pairs, src_stoi, trg_stoi, tok_en, tok_fr)
    valid_dataset = NMTDataset(valid_pairs, src_stoi, trg_stoi, tok_en, tok_fr)

    src_pad_idx = src_stoi[PAD]
    trg_pad_idx = trg_stoi[PAD]

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, src_pad_idx, trg_pad_idx),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, src_pad_idx, trg_pad_idx),
    )

    return train_loader, valid_loader, src_stoi, src_itos, trg_stoi, trg_itos


# =========================
# Model (giống src/model.py, batch_first=True)
# =========================


class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_idx):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            emb_dim,
            hid_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, src, src_lens):
        # src: [batch, src_len]
        embedded = self.emb(src)
        # pack để LSTM nhanh hơn, nhưng vì đã sort theo length nên ok
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lens.cpu(), batch_first=True, enforce_sorted=True
        )
        outputs, (hidden, cell) = self.lstm(packed)
        # outputs unpack chỉ cần nếu attention, ở đây ta không dùng
        return hidden, cell


class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_idx):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            emb_dim,
            hid_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.fc_out = nn.Linear(hid_dim, vocab_size)

    def forward(self, input_tok, hidden, cell):
        # input_tok: [batch]
        input_tok = input_tok.unsqueeze(1)  # [batch, 1]
        embedded = self.emb(input_tok)      # [batch, 1, emb_dim]
        outputs, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        # outputs: [batch, 1, hid_dim]
        logits = self.fc_out(outputs.squeeze(1))  # [batch, vocab]
        return logits, hidden, cell


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, src_lens, trg, teacher_forcing_ratio=0.5):
        # src: [batch, src_len]
        # trg: [batch, trg_len]
        batch_size, trg_len = trg.shape
        trg_vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size, device=self.device)

        hidden, cell = self.encoder(src, src_lens)
        input_tok = trg[:, 0]  # <sos>

        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(input_tok, hidden, cell)
            outputs[:, t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input_tok = trg[:, t] if teacher_force else top1

        return outputs


# =========================
# Train / eval loop
# =========================


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    clip: float,
    teacher_forcing: float,
):
    model.train()
    epoch_loss = 0.0

    for src, src_lens, trg, _ in loader:
        src = src.to(DEVICE)
        src_lens = src_lens.to(DEVICE)
        trg = trg.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(src, src_lens, trg, teacher_forcing_ratio=teacher_forcing)
        # outputs: [batch, trg_len, vocab]
        # Bỏ timestep 0 (<sos>) khi tính loss
        output_dim = outputs.shape[-1]
        outputs = outputs[:, 1:].reshape(-1, output_dim)
        trg_gold = trg[:, 1:].reshape(-1)

        loss = criterion(outputs, trg_gold)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    epoch_loss = 0.0

    for src, src_lens, trg, _ in loader:
        src = src.to(DEVICE)
        src_lens = src_lens.to(DEVICE)
        trg = trg.to(DEVICE)

        outputs = model(src, src_lens, trg, teacher_forcing_ratio=0.0)
        output_dim = outputs.shape[-1]
        outputs = outputs[:, 1:].reshape(-1, output_dim)
        trg_gold = trg[:, 1:].reshape(-1)

        loss = criterion(outputs, trg_gold)
        epoch_loss += loss.item()

    return epoch_loss / len(loader)


# =========================
# BLEU trên dev/test (corpus BLEU)
# =========================


def ids_to_tokens(ids: List[int], itos: List[str]):
    tokens = []
    for i in ids:
        tok = itos[i]
        if tok in {PAD, SOS, EOS}:
            if tok == EOS:
                break
            continue
        tokens.append(tok)
    return tokens


@torch.no_grad()
def translate_batch(model, src, src_lens, max_len, trg_stoi, trg_itos):
    model.eval()
    batch_size = src.size(0)
    src = src.to(DEVICE)
    src_lens = src_lens.to(DEVICE)

    hidden, cell = model.encoder(src, src_lens)
    input_tok = torch.full(
        (batch_size,),
        trg_stoi[SOS],
        dtype=torch.long,
        device=DEVICE,
    )

    outputs = [[] for _ in range(batch_size)]

    for _ in range(max_len):
        logits, hidden, cell = model.decoder(input_tok, hidden, cell)
        top1 = logits.argmax(1)
        input_tok = top1
        for i in range(batch_size):
            outputs[i].append(top1[i].item())

    # convert ids -> tokens, dừng ở EOS
    sentences = [ids_to_tokens(seq, trg_itos) for seq in outputs]
    return sentences


@torch.no_grad()
def compute_corpus_bleu(model, loader, trg_itos, trg_stoi):
    model.eval()
    references = []
    hypotheses = []

    for src, src_lens, trg, trg_lens in loader:
        # trg: [batch, trg_len]
        # Bỏ <sos> khi làm ref
        for i in range(trg.size(0)):
            ref_ids = trg[i].tolist()
            ref_tokens = ids_to_tokens(ref_ids[1:], trg_itos)
            references.append([ref_tokens])  # corpus_bleu: list[list[list[str]]]

        # dịch
        max_len = trg.size(1)  # giới hạn độ dài giống ref
        hyps = translate_batch(model, src, src_lens, max_len, trg_stoi, trg_itos)
        for hyp in hyps:
            hypotheses.append(hyp)

    bleu = corpus_bleu(references, hypotheses)
    return bleu * 100.0


# =========================
# Main
# =========================


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--train_prefix", type=str, default="Train/train")
    parser.add_argument("--valid_prefix", type=str, default="Val/val")
    parser.add_argument("--src_lang", type=str, default="en")
    parser.add_argument("--trg_lang", type=str, default="fr")
    parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    args = parser.parse_args()

    set_seed(SEED)

    train_src = os.path.join(args.data_dir, f"{args.train_prefix}.{args.src_lang}")
    train_trg = os.path.join(args.data_dir, f"{args.train_prefix}.{args.trg_lang}")
    valid_src = os.path.join(args.data_dir, f"{args.valid_prefix}.{args.src_lang}")
    valid_trg = os.path.join(args.data_dir, f"{args.valid_prefix}.{args.trg_lang}")

    print("Loading data...")
    train_pairs = load_parallel(train_src, train_trg)
    valid_pairs = load_parallel(valid_src, valid_trg)

    print(f"#train pairs = {len(train_pairs)}")
    print(f"#valid pairs = {len(valid_pairs)}")

    tok_en, tok_fr = get_tokenizers()

    (
        train_loader,
        valid_loader,
        src_stoi,
        src_itos,
        trg_stoi,
        trg_itos,
    ) = build_dataloaders(train_pairs, valid_pairs, tok_en, tok_fr, args.batch_size)

    src_vocab_size = len(src_itos)
    trg_vocab_size = len(trg_itos)

    print(f"src vocab size = {src_vocab_size}")
    print(f"trg vocab size = {trg_vocab_size}")

    encoder = Encoder(
        vocab_size=src_vocab_size,
        emb_dim=EMB_DIM,
        hid_dim=HID_DIM,
        num_layers=N_LAYERS,
        dropout=DROPOUT,
        pad_idx=src_stoi[PAD],
    )
    decoder = Decoder(
        vocab_size=trg_vocab_size,
        emb_dim=EMB_DIM,
        hid_dim=HID_DIM,
        num_layers=N_LAYERS,
        dropout=DROPOUT,
        pad_idx=trg_stoi[PAD],
    )
    model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=trg_stoi[PAD])

    best_valid_loss = math.inf
    no_improve = 0
    # --- Khởi tạo list lưu history ---
    train_history = []
    valid_history = []
    for epoch in range(1, args.epochs + 1):
        # 1. Train & Validate
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, CLIP, TEACHER_FORCING)
        valid_loss = evaluate(model, valid_loader, criterion)
        
        # 2. Cập nhật History (Để vẽ biểu đồ)
        train_history.append(train_loss)
        valid_history.append(valid_loss)

        # 3. In thông tin
        print(f"Epoch {epoch:02d} | train loss: {train_loss:.3f} | valid loss: {valid_loss:.3f}")

        # ==========================================
        # 4. LƯU CHECKPOINT LAST (Lưu mọi epoch)
        # ==========================================
        # File này chứa history đầy đủ nhất -> Dùng để vẽ biểu đồ loss
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": { "EMB_DIM": EMB_DIM, "HID_DIM": HID_DIM, "N_LAYERS": N_LAYERS, "DROPOUT": DROPOUT },
            "src_stoi": src_stoi, "src_itos": src_itos,
            "trg_stoi": trg_stoi, "trg_itos": trg_itos,
            "loss_history": { "train": train_history, "valid": valid_history } # <--- History FULL
        }, "checkpoint_no_attn.pt")

        # 5. LƯU BEST MODEL (Chỉ lưu khi tốt hơn)
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            no_improve = 0
            torch.save({
                "model_state": model.state_dict(),
                "config": { "EMB_DIM": EMB_DIM, "HID_DIM": HID_DIM, "N_LAYERS": N_LAYERS, "DROPOUT": DROPOUT },
                "src_stoi": src_stoi, "src_itos": src_itos,
                "trg_stoi": trg_stoi, "trg_itos": trg_itos,
                "loss_history": { "train": train_history, "valid": valid_history }
            }, "best_nmt_no_attn.pt") # <--- Tên file đúng yêu cầu đề bài
            print(f"  -> Đã lưu best_nmt_no_attn.pt (Valid Loss: {valid_loss:.3f})")
        else:
            no_improve += 1
            print(f"  -> Loss không giảm ({no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print("Early stopping triggered.")
                break
    print("Done.")


if __name__ == "__main__":
    main()
