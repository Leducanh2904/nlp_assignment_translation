import math
import random
import os
import pickle
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import sentencepiece as spm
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
MIN_FREQ = 2  # không còn dùng trực tiếp trong bản train có attention này
N_EPOCHS = 15
TEACHER_FORCING = 0.5
CLIP = 1.0
LR = 1e-3
PATIENCE = 3
BEAM_SIZE = 5
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================
# BPE (SentencePiece)
# =========================


def train_or_load_spm(
    input_path: str,
    model_prefix: str,
    vocab_size: int = MAX_VOCAB,
) -> spm.SentencePieceProcessor:
    """
    Train hoặc load SentencePiece BPE cho 1 phía (src hoặc trg).
    Sử dụng PAD/UNK/SOS/EOS giống như mã bên (train_nmt_no_attn.py).
    """
    model_file = model_prefix + ".model"
    if not os.path.exists(model_file):
        os.makedirs(os.path.dirname(model_prefix), exist_ok=True)
        spm.SentencePieceTrainer.Train(
            input=input_path,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece=PAD,
            unk_piece=UNK,
            bos_piece=SOS,
            eos_piece=EOS,
        )
    sp = spm.SentencePieceProcessor()
    sp.load(model_file)
    return sp


def build_vocab_from_sp(sp: spm.SentencePieceProcessor):
    """
    Tạo (stoi, itos) từ SentencePiece để dùng y hệt như vocab cũ.
    """
    itos = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    stoi = {w: i for i, w in enumerate(itos)}
    return stoi, itos


# =========================
# Tiền xử lý & dataset
# =========================


def load_parallel(src_path: str, trg_path: str) -> List[Tuple[str, str]]:
    """Đọc 2 file song song, strip + lower giống file gốc."""
    with open(src_path, encoding="utf-8") as f_src, open(
        trg_path, encoding="utf-8"
    ) as f_trg:
        src_lines = [l.strip().lower() for l in f_src]
        trg_lines = [l.strip().lower() for l in f_trg]
    pairs = [(s, t) for s, t in zip(src_lines, trg_lines) if s and t]
    return pairs


def numericalize_bpe(text: str, sp: spm.SentencePieceProcessor) -> torch.Tensor:
    """
    Encode câu thành id BPE, chèn BOS/SOS và EOS.
    """
    ids = [sp.bos_id()]
    ids += sp.encode(text, out_type=int)
    ids.append(sp.eos_id())
    return torch.tensor(ids, dtype=torch.long)


class NMTDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        sp_src: spm.SentencePieceProcessor,
        sp_trg: spm.SentencePieceProcessor,
    ):
        self.data = []
        for src, trg in pairs:
            src_ids = numericalize_bpe(src, sp_src)
            trg_ids = numericalize_bpe(trg, sp_trg)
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
    sp_src: spm.SentencePieceProcessor,
    sp_trg: spm.SentencePieceProcessor,
    batch_size: int = BATCH_SIZE,
):
    src_pad_idx = sp_src.pad_id()
    trg_pad_idx = sp_trg.pad_id()

    train_dataset = NMTDataset(train_pairs, sp_src, sp_trg)
    valid_dataset = NMTDataset(valid_pairs, sp_src, sp_trg)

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

    return train_loader, valid_loader, src_pad_idx, trg_pad_idx


# =========================
# Model + Attention (dựa trên encoder gốc)
# =========================


class Encoder(nn.Module):
    """
    Encoder giữ nguyên kiến trúc LSTM như file gốc,
    nhưng trả thêm encoder_outputs để dùng cho attention.
    """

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
        self.pad_idx = pad_idx

    def forward(self, src, src_lens):
        # src: [batch, src_len]
        embedded = self.emb(src)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lens.cpu(), batch_first=True, enforce_sorted=True
        )
        packed_outputs, (hidden, cell) = self.lstm(packed)
        encoder_outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_outputs, batch_first=True, padding_value=self.pad_idx
        )  # [batch, src_len, hid_dim]

        return encoder_outputs, hidden, cell


class LuongAttention(nn.Module):
    """
    Luong attention (dot-product).
    """

    def __init__(self, hid_dim):
        super().__init__()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, decoder_hidden, encoder_outputs, mask):
        """
        decoder_hidden: [batch, hid_dim] (timestep hiện tại)
        encoder_outputs: [batch, src_len, hid_dim]
        mask: [batch, src_len] -> 1 với token thật, 0 với pad
        """
        # energy: [batch, src_len]
        energy = torch.bmm(encoder_outputs, decoder_hidden.unsqueeze(2)).squeeze(2)
        energy = energy.masked_fill(mask == 0, float("-inf"))
        attn_weights = self.softmax(energy)  # [batch, src_len]

        # context: [batch, hid_dim]
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, attn_weights


class Decoder(nn.Module):
    """
    Decoder LSTM + Luong attention.
    """

    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_idx, attention):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            emb_dim,
            hid_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.attention = attention
        self.fc_out = nn.Linear(hid_dim * 2, vocab_size)

    def forward(self, input_tok, hidden, cell, encoder_outputs, mask):
        """
        input_tok: [batch]
        hidden, cell: [n_layers, batch, hid_dim]
        encoder_outputs: [batch, src_len, hid_dim]
        mask: [batch, src_len]
        """
        input_tok = input_tok.unsqueeze(1)  # [batch, 1]
        embedded = self.emb(input_tok)      # [batch, 1, emb_dim]

        outputs, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        dec_hidden = outputs.squeeze(1)  # [batch, hid_dim]

        context, attn_weights = self.attention(dec_hidden, encoder_outputs, mask)
        concat = torch.cat([dec_hidden, context], dim=1)  # [batch, 2*hid_dim]
        logits = self.fc_out(concat)  # [batch, vocab_size]

        return logits, hidden, cell, attn_weights


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device, src_pad_idx, trg_pad_idx):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx

    def make_src_mask(self, src):
        # src: [batch, src_len]
        return (src != self.src_pad_idx).to(src.device)

    def forward(self, src, src_lens, trg, teacher_forcing_ratio=0.5):
        # src: [batch, src_len]
        # trg: [batch, trg_len]
        batch_size, trg_len = trg.shape
        trg_vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size, device=self.device)

        encoder_outputs, hidden, cell = self.encoder(src, src_lens)
        mask = self.make_src_mask(src)

        input_tok = trg[:, 0]  # <sos>

        for t in range(1, trg_len):
            logits, hidden, cell, _ = self.decoder(
                input_tok,
                hidden,
                cell,
                encoder_outputs,
                mask,
            )
            outputs[:, t] = logits
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = logits.argmax(1)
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
# BLEU + Beam search decoding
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
def beam_search_decode(
    model,
    src_seq,
    src_len,
    trg_stoi,
    max_len,
    beam_size: int = BEAM_SIZE,
):
    """
    Beam search cho 1 câu nguồn.
    src_seq: [1, src_len]
    src_len: [1]
    """
    model.eval()

    src_seq = src_seq.to(DEVICE)
    src_len = src_len.to(DEVICE)

    encoder_outputs, hidden, cell = model.encoder(src_seq, src_len)
    mask = model.make_src_mask(src_seq)
    if mask.shape[1] > encoder_outputs.shape[1]:
        mask = mask[:, :encoder_outputs.shape[1]]
    sos_id = trg_stoi[SOS]
    eos_id = trg_stoi[EOS]

    # mỗi phần tử beam: (log_prob, token_ids, hidden, cell)
    beams = [(0.0, [sos_id], hidden, cell)]
    completed = []

    for step in range(1, max_len + 1):
        new_beams = []
        for log_prob, token_ids, h, c in beams:
            last_tok = token_ids[-1]
            if last_tok == eos_id:
                completed.append((log_prob, token_ids))
                continue

            input_tok = torch.tensor([last_tok], dtype=torch.long, device=DEVICE)
            logits, h_new, c_new, _ = model.decoder(
                input_tok, h, c, encoder_outputs, mask
            )
            log_probs = torch.log_softmax(logits, dim=1)  # [1, vocab]
            topk_log_probs, topk_indices = torch.topk(
                log_probs, beam_size, dim=1
            )  # [1, beam_size]

            for k in range(beam_size):
                tok_id = topk_indices[0, k].item()
                tok_lp = topk_log_probs[0, k].item()
                new_beams.append(
                    (log_prob + tok_lp, token_ids + [tok_id], h_new, c_new)
                )

        if not new_beams:
            break

        # giữ lại beam_size beam tốt nhất (chuẩn hoá chiều dài)
        new_beams.sort(key=lambda x: x[0] / len(x[1]), reverse=True)
        beams = new_beams[:beam_size]

    completed.extend([(lp, toks) for lp, toks, _, _ in beams])
    # chọn câu tốt nhất (log_prob / length)
    best = max(completed, key=lambda x: x[0] / len(x[1]))
    # bỏ SOS
    return best[1][1:]


@torch.no_grad()
def translate_batch(model, src, src_lens, max_len, trg_stoi, trg_itos, beam_size=BEAM_SIZE):
    model.eval()
    src = src.to(DEVICE)
    src_lens = src_lens.to(DEVICE)

    sentences = []

    batch_size = src.size(0)
    for i in range(batch_size):
        src_seq = src[i].unsqueeze(0)        # [1, src_len]
        src_len_i = src_lens[i].unsqueeze(0)   # [1]
        pred_ids = beam_search_decode(
            model,
            src_seq,
            src_len_i,
            trg_stoi,
            max_len,
            beam_size=beam_size,
        )
        sentences.append(ids_to_tokens(pred_ids, trg_itos))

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

        # dịch với beam search
        max_len = trg.size(1)  # giới hạn độ dài giống ref
        hyps = translate_batch(
            model, src, src_lens, max_len, trg_stoi, trg_itos, beam_size=BEAM_SIZE
        )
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
    parser.add_argument(
        "--bpe_vocab_size",
        type=int,
        default=MAX_VOCAB,
        help="Kích thước vocab BPE cho cả src và trg",
    )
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

    # Train / load BPE models
    src_model_prefix = os.path.join(args.data_dir, f"spm_{args.src_lang}")
    trg_model_prefix = os.path.join(args.data_dir, f"spm_{args.trg_lang}")

    print("Training / loading BPE (SentencePiece) ...")
    sp_src = train_or_load_spm(train_src, src_model_prefix, vocab_size=args.bpe_vocab_size)
    sp_trg = train_or_load_spm(train_trg, trg_model_prefix, vocab_size=args.bpe_vocab_size)

    src_stoi, src_itos = build_vocab_from_sp(sp_src)
    trg_stoi, trg_itos = build_vocab_from_sp(sp_trg)

    (
        train_loader,
        valid_loader,
        src_pad_idx,
        trg_pad_idx,
    ) = build_dataloaders(train_pairs, valid_pairs, sp_src, sp_trg, args.batch_size)

    src_vocab_size = len(src_itos)
    trg_vocab_size = len(trg_itos)

    print(f"src vocab size (BPE) = {src_vocab_size}")
    print(f"trg vocab size (BPE) = {trg_vocab_size}")

    encoder = Encoder(
        vocab_size=src_vocab_size,
        emb_dim=EMB_DIM,
        hid_dim=HID_DIM,
        num_layers=N_LAYERS,
        dropout=DROPOUT,
        pad_idx=src_pad_idx,
    )
    attention = LuongAttention(HID_DIM)
    decoder = Decoder(
        vocab_size=trg_vocab_size,
        emb_dim=EMB_DIM,
        hid_dim=HID_DIM,
        num_layers=N_LAYERS,
        dropout=DROPOUT,
        pad_idx=trg_pad_idx,
        attention=attention,
    )
    model = Seq2Seq(encoder, decoder, DEVICE, src_pad_idx, trg_pad_idx).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=trg_pad_idx)

    best_valid_loss = math.inf
    no_improve = 0
    train_history = []
    valid_history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            CLIP,
            TEACHER_FORCING,
        )
        valid_loss = evaluate(model, valid_loader, criterion)

        train_history.append(train_loss)
        valid_history.append(valid_loss)

        print(
            f"Epoch {epoch:02d} | "
            f"train loss = {train_loss:.3f} | "
            f"train ppl = {math.exp(train_loss):.2f} | "
            f"valid loss = {valid_loss:.3f} | "
            f"valid ppl = {math.exp(valid_loss):.2f}"
        )

        # lưu checkpoint cuối cùng (last)
        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "src_stoi": src_stoi,
            "src_itos": src_itos,
            "trg_stoi": trg_stoi,
            "trg_itos": trg_itos,
            "src_spm_model": src_model_prefix + ".model",
            "trg_spm_model": trg_model_prefix + ".model",
            "config": {
                "EMB_DIM": EMB_DIM,
                "HID_DIM": HID_DIM,
                "N_LAYERS": N_LAYERS,
                "DROPOUT": DROPOUT,
                "ATTENTION": "Luong",
                "BEAM_SIZE": BEAM_SIZE,
                "BPE_VOCAB_SIZE": args.bpe_vocab_size,
            },
        }
        torch.save(checkpoint, "checkpoint_attn.pt")

        # lưu loss history để vẽ biểu đồ
        loss_history = {
            "epoch": list(range(1, len(train_history) + 1)),
            "train_loss": train_history,
            "valid_loss": valid_history,
        }
        with open("loss_history.pkl", "wb") as f:
            pickle.dump(loss_history, f)

        # lưu best model theo valid loss
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            no_improve = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "src_stoi": src_stoi,
                    "src_itos": src_itos,
                    "trg_stoi": trg_stoi,
                    "trg_itos": trg_itos,
                    "src_spm_model": src_model_prefix + ".model",
                    "trg_spm_model": trg_model_prefix + ".model",
                    "config": {
                        "EMB_DIM": EMB_DIM,
                        "HID_DIM": HID_DIM,
                        "N_LAYERS": N_LAYERS,
                        "DROPOUT": DROPOUT,
                        "ATTENTION": "Luong",
                        "BEAM_SIZE": BEAM_SIZE,
                        "BPE_VOCAB_SIZE": args.bpe_vocab_size,
                    },
                },
                "best_nmt_attn.pt",
            )
            print("  -> saved best_nmt_attn.pt")
        else:
            no_improve += 1
            print(f"  (no improvement for {no_improve} epoch(s))")
            if no_improve >= PATIENCE:
                print("Early stopping triggered.")
                break

    print("Done.")


if __name__ == "__main__":
    main()
