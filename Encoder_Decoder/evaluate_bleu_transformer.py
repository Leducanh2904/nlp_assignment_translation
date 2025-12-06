import torch
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Import từ file transformer bạn đã dùng để train
from transformer_train import (
    Seq2SeqTransformer,
    build_vocabs,
    pad_token,
    DEVICE,
    D_MODEL,
    NHEAD,
    NUM_ENCODER_LAYERS,
    NUM_DECODER_LAYERS,
    DIM_FF,
    DROPOUT,
    translate_sentence_beam,
)

# ========================
# 1) Chuẩn bị NLTK
# ========================

nltk.download("punkt", quiet=True)
smooth = SmoothingFunction().method1

# ========================
# 2) Build vocab giống lúc train Transformer
# ========================

TRAIN_EN = "data/Train/train.en"
TRAIN_FR = "data/Train/train.fr"

print("Building vocabs for Transformer...")
en_vocab, fr_vocab = build_vocabs(TRAIN_EN, TRAIN_FR, max_size=10_000)
print(f"  Vocab EN size: {len(en_vocab)}")
print(f"  Vocab FR size: {len(fr_vocab)}\n")

INPUT_DIM = len(en_vocab)
OUTPUT_DIM = len(fr_vocab)

pad_idx_src = en_vocab[pad_token]
pad_idx_trg = fr_vocab[pad_token]

# ========================
# 3) Xây model Transformer + load checkpoint
# ========================

def build_transformer_model(checkpoint_path="transformer_seq2seq.pt"):
    model = Seq2SeqTransformer(
        src_vocab_size=INPUT_DIM,
        trg_vocab_size=OUTPUT_DIM,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FF,
        dropout=DROPOUT,
        pad_idx_src=pad_idx_src,
        pad_idx_trg=pad_idx_trg,
    ).to(DEVICE)

    state = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded checkpoint from {checkpoint_path}\n")
    return model

# ========================
# 4) Load test set
# ========================

EN_TEST_PATH = "test/test_2016_flickr.en"
FR_TEST_PATH = "test/test_2016_flickr.fr"

test_pairs = []
with open(EN_TEST_PATH, encoding="utf8") as f_en, open(FR_TEST_PATH, encoding="utf8") as f_fr:
    for en_line, fr_line in zip(f_en, f_fr):
        en_sent = en_line.strip()
        fr_sent = fr_line.strip()
        if not en_sent or not fr_sent:
            continue
        test_pairs.append((en_sent, fr_sent))

print(f"Loaded {len(test_pairs)} test sentences.\n")

# ========================
# 5) Hàm tính BLEU cho Transformer (beam search)
# ========================

def compute_bleu_transformer(model, name: str, beam_size: int = 5, max_len: int = 50):
    total_bleu = 0.0
    count = 0

    for en_sent, fr_sent in test_pairs:
        # Dịch bằng beam search
        pred = translate_sentence_beam(
            en_sent,
            model,
            en_vocab,
            fr_vocab,
            beam_size=beam_size,
            max_len=max_len,
        )

        reference = [fr_sent.lower().split()]
        candidate = pred.lower().split()

        bleu = sentence_bleu(
            reference,
            candidate,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smooth,
        )
        total_bleu += bleu
        count += 1

    avg_bleu = total_bleu / max(count, 1)
    print(f"{name} - số câu test: {count}, BLEU = {avg_bleu:.4f}")
    return avg_bleu

# ========================
# 6) Main
# ========================

if __name__ == "__main__":
    print("Using device:", DEVICE)
    model = build_transformer_model("transformer_seq2seq.pt")
    compute_bleu_transformer(model, "Transformer", beam_size=5, max_len=50)
