import torch
import nltk
from train_nmt import (
    build_vocabs, Encoder, Decoder, AttnDecoder,
    Seq2Seq, Seq2SeqAttn, translate_sentence,
    DEVICE, pad_token,
    en_tokenizer, fr_tokenizer
)

# tải punkt nếu chưa có (nếu đã tải rồi câu này sẽ rất nhanh)
nltk.download("punkt")

# ---------------------------------------------------------------------------
# 1. Load vocab + models
# ---------------------------------------------------------------------------

TRAIN_EN = "data/Train/train.en"
TRAIN_FR = "data/Train/train.fr"

BEST_NOATTN_PATH = "best_seq2seq.pt"
BEST_ATTN_PATH   = "best_seq2seq_attn.pt"

MAX_VOCAB_SIZE = 10_000
ENC_EMB_DIM = 256
DEC_EMB_DIM = 256
HID_DIM = 768
N_LAYERS = 3
DROPOUT = 0.3


def load_vocab_and_models():
    # vocab
    en_vocab, fr_vocab = build_vocabs(TRAIN_EN, TRAIN_FR, max_size=MAX_VOCAB_SIZE)

    input_dim = len(en_vocab)
    output_dim = len(fr_vocab)

    pad_idx_src = en_vocab[pad_token]
    pad_idx_trg = fr_vocab[pad_token]

    # model không attention
    enc_no = Encoder(input_dim, ENC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, pad_idx_src)
    dec_no = Decoder(output_dim, DEC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, pad_idx_trg)
    noattn_model = Seq2Seq(enc_no, dec_no, pad_idx_trg).to(DEVICE)
    noattn_model.load_state_dict(torch.load(BEST_NOATTN_PATH, map_location=DEVICE))
    noattn_model.eval()

    # model có attention
    enc_att = Encoder(input_dim, ENC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, pad_idx_src)
    dec_att = AttnDecoder(output_dim, DEC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, pad_idx_trg)
    attn_model = Seq2SeqAttn(enc_att, dec_att, pad_idx_trg).to(DEVICE)
    attn_model.load_state_dict(torch.load(BEST_ATTN_PATH, map_location=DEVICE))
    attn_model.eval()

    return en_vocab, fr_vocab, noattn_model, attn_model


# ---------------------------------------------------------------------------
# 2. Load test data
# ---------------------------------------------------------------------------

TEST_EN = "test/test_2016_flickr.en"
TEST_FR = "test/test_2016_flickr.fr"


def load_test_pairs():
    pairs = []
    with open(TEST_EN, encoding="utf8") as f_en, open(TEST_FR, encoding="utf8") as f_fr:
        for en_line, fr_line in zip(f_en, f_fr):
            src = en_line.strip()
            trg = fr_line.strip()
            if src and trg:
                pairs.append((src, trg))
    return pairs


# ---------------------------------------------------------------------------
# 3. Phân tích lỗi
# ---------------------------------------------------------------------------

UNK_TOKEN = "<unk>"
MAX_EXAMPLES = 5
LONG_SRC_THRESHOLD = 20     # định nghĩa "câu dài" (token)
SHORT_RATIO = 0.85           # nếu len(pred) < 0.6 * len(ref) => nghi thiếu từ


def has_unk(sent: str) -> bool:
    return UNK_TOKEN in sent.split()


def analyze_errors(test_pairs, en_vocab, fr_vocab, noattn_model, attn_model):
    stats = {
        "noattn": {"unk_sent": 0, "total_len_pred": 0, "total_len_ref": 0},
        "attn":   {"unk_sent": 0, "total_len_pred": 0, "total_len_ref": 0},
    }

    examples_unk = []        # ví dụ câu có <unk>
    examples_long = []       # ví dụ câu dài
    examples_short_pred = [] # ví dụ câu dịch ngắn hơn nhiều so với ref

    for idx, (src, ref) in enumerate(test_pairs):
        # dịch bằng 2 mô hình
        pred_no  = translate_sentence(src, noattn_model, en_vocab, fr_vocab)
        pred_att = translate_sentence(src, attn_model,   en_vocab, fr_vocab)

        ref_tokens  = ref.split()
        no_tokens   = pred_no.split()
        attn_tokens = pred_att.split()

        # cập nhật thống kê độ dài
        stats["noattn"]["total_len_ref"]  += len(ref_tokens)
        stats["noattn"]["total_len_pred"] += len(no_tokens)
        stats["attn"]["total_len_ref"]    += len(ref_tokens)
        stats["attn"]["total_len_pred"]   += len(attn_tokens)

        # 1) Lỗi từ hiếm -> <unk>
        if has_unk(pred_no):
            stats["noattn"]["unk_sent"] += 1
            if len(examples_unk) < MAX_EXAMPLES:
                examples_unk.append(("noattn", src, ref, pred_no))
        if has_unk(pred_att):
            stats["attn"]["unk_sent"] += 1
            if len(examples_unk) < MAX_EXAMPLES:
                examples_unk.append(("attn", src, ref, pred_att))

        # 2) Câu dài -> dễ mất thông tin (chủ yếu ở mô hình không attention)
        src_len = len(en_tokenizer(src))
        if src_len >= LONG_SRC_THRESHOLD and len(examples_long) < MAX_EXAMPLES:
            examples_long.append((src, ref, pred_no, pred_att, src_len))

        # 3) Dịch ngắn bất thường -> nghi thiếu từ / sai ngữ pháp
        if len(no_tokens) < SHORT_RATIO * len(ref_tokens) and len(examples_short_pred) < MAX_EXAMPLES:
            examples_short_pred.append(("noattn", src, ref, pred_no))
        if len(attn_tokens) < SHORT_RATIO * len(ref_tokens) and len(examples_short_pred) < MAX_EXAMPLES:
            examples_short_pred.append(("attn", src, ref, pred_att))

    return stats, examples_unk, examples_long, examples_short_pred


# ---------------------------------------------------------------------------
# 4. In thống kê + ví dụ lỗi
# ---------------------------------------------------------------------------

def print_example_block(title):
    print("=" * 80)
    print(title)
    print("=" * 80 + "\n")


def print_stats(stats, n_test):
    print("==== THỐNG KÊ CHUNG ====\n")
    for name in ["noattn", "attn"]:
        unk_rate = stats[name]["unk_sent"] / n_test
        avg_len_ref  = stats[name]["total_len_ref"]  / n_test
        avg_len_pred = stats[name]["total_len_pred"] / n_test
        print(f"Model: {name}")
        print(f"  - Tỉ lệ câu có <unk>: {unk_rate*100:.2f}%")
        print(f"  - Độ dài trung bình (ref) : {avg_len_ref:.2f} từ")
        print(f"  - Độ dài trung bình (pred): {avg_len_pred:.2f} từ\n")


def print_examples(examples_unk, examples_long, examples_short_pred):
    # 1) Từ hiếm (OOV) -> <unk>
    print_example_block("1) LỖI TỪ HIỂM (OOV) -> <unk>")

    if not examples_unk:
        print("Không tìm thấy câu nào có <unk> trong bản dịch.\n")
    else:
        for model_name, src, ref, pred in examples_unk:
            print(f"[Model: {model_name}]")
            print("  SRC:", src)
            print("  REF:", ref)
            print("  PRED:", pred)
            print()

    # 2) Câu dài -> mất thông tin (context vector cố định)
    print_example_block("2) CÂU DÀI -> MẤT THÔNG TIN (SEQ2SEQ KHÔNG ATTENTION)")

    if not examples_long:
        print("Không tìm thấy ví dụ câu dài theo ngưỡng đặt ra.\n")
    else:
        for src, ref, pred_no, pred_att, src_len in examples_long:
            print(f"(Độ dài câu nguồn: {src_len} token)")
            print("  SRC :", src)
            print("  REF :", ref)
            print("  NO-ATTN :", pred_no)
            print("  ATTENTION:", pred_att)
            print()

    # 3) Dịch sai ngữ pháp / thiếu từ (pred quá ngắn so với ref)
    print_example_block("3) DỊCH SAI NGỮ PHÁP / THIẾU TỪ (BẢN DỊCH NGẮN HƠN NHIỀU SO VỚI REF)")

    if not examples_short_pred:
        print("Không tìm thấy câu nào quá ngắn theo ngưỡng đặt ra.\n")
    else:
        for model_name, src, ref, pred in examples_short_pred:
            print(f"[Model: {model_name}]")
            print("  SRC:", src)
            print("  REF:", ref)
            print("  PRED:", pred)
            print()


# ---------------------------------------------------------------------------
# 5. main()
# ---------------------------------------------------------------------------

def main():
    print("Using device:", DEVICE)

    # 1) load vocab + models
    en_vocab, fr_vocab, noattn_model, attn_model = load_vocab_and_models()
    print("Vocab EN:", len(en_vocab), "| Vocab FR:", len(fr_vocab))

    # 2) load test
    test_pairs = load_test_pairs()
    print(f"\nLoaded {len(test_pairs)} test sentences.\n")

    # 3) phân tích lỗi
    stats, examples_unk, examples_long, examples_short_pred = analyze_errors(
        test_pairs, en_vocab, fr_vocab, noattn_model, attn_model
    )

    # 4) in kết quả
    print_stats(stats, len(test_pairs))
    print_examples(examples_unk, examples_long, examples_short_pred)


if __name__ == "__main__":
    main()
