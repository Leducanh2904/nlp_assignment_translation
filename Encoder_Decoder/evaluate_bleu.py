import torch
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from train_nmt import (
    build_vocabs, Encoder, Decoder, AttnDecoder, Seq2Seq, Seq2SeqAttn,
    translate_sentence, DEVICE, pad_token
)

nltk.download("punkt")
smooth = SmoothingFunction().method1

# ========================
# 1) Load vocab
# ========================

en_vocab, fr_vocab = build_vocabs("data/Train/train.en", "data/Train/train.fr")

INPUT_DIM = len(en_vocab)
OUTPUT_DIM = len(fr_vocab)

# Phải giống cấu hình lúc train !!!
ENC_EMB_DIM = 256
DEC_EMB_DIM = 256
HID_DIM = 768   # nếu bạn train với 512 thì sửa lại cho đúng
N_LAYERS = 3
DROPOUT = 0.3

# ========================
# 2) Hàm build 2 model
# ========================

def build_noattn_model():
    enc = Encoder(INPUT_DIM, ENC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, en_vocab[pad_token])
    dec = Decoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, fr_vocab[pad_token])
    model = Seq2Seq(enc, dec, fr_vocab[pad_token]).to(DEVICE)
    model.load_state_dict(torch.load("best_seq2seq.pt", map_location=DEVICE))
    model.eval()
    return model

def build_attn_model():
    enc = Encoder(INPUT_DIM, ENC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, en_vocab[pad_token])
    dec = AttnDecoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, fr_vocab[pad_token])
    model = Seq2SeqAttn(enc, dec, fr_vocab[pad_token]).to(DEVICE)
    model.load_state_dict(torch.load("best_seq2seq_attn.pt", map_location=DEVICE))
    model.eval()
    return model

# ========================
# 3) Load test set (1 file)
# ========================

en_test_path = "test/test_2016_flickr.en"
fr_test_path = "test/test_2016_flickr.fr"

test_pairs = []
with open(en_test_path, encoding="utf8") as f_en, open(fr_test_path, encoding="utf8") as f_fr:
    for en_line, fr_line in zip(f_en, f_fr):
        test_pairs.append((en_line.strip(), fr_line.strip()))

print(f"Loaded {len(test_pairs)} test sentences.\n")

# ========================
# 4) Hàm tính BLEU cho 1 model
# ========================

def compute_bleu(model, name: str):
    total_bleu = 0.0
    count = 0

    for en_sent, fr_sent in test_pairs:
        pred = translate_sentence(en_sent, model, en_vocab, fr_vocab)

        reference = [fr_sent.split()]
        candidate = pred.split()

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
# 5) So sánh 2 mô hình
# ========================

noattn_model = build_noattn_model()
attn_model = build_attn_model()

bleu_noattn = compute_bleu(noattn_model, "Seq2Seq (không attention)")
bleu_attn   = compute_bleu(attn_model,   "Seq2Seq + Luong attention")


