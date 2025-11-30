import torch
from train_nmt import (
    build_vocabs, Encoder, Decoder, AttnDecoder, Seq2Seq, Seq2SeqAttn,
    translate_sentence, translate_sentence_beam,
    DEVICE, pad_token, USE_ATTENTION
)

# 1) build vocab
en_vocab, fr_vocab = build_vocabs("data/Train/train.en", "data/Train/train.fr")

# 2) build model đúng với USE_ATTENTION & HYPERPARAM bạn chọn
INPUT_DIM = len(en_vocab)
OUTPUT_DIM = len(fr_vocab)
ENC_EMB_DIM = 256
DEC_EMB_DIM = 256
HID_DIM = 768
N_LAYERS = 3
DROPOUT = 0.3

enc = Encoder(INPUT_DIM, ENC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, en_vocab[pad_token])

if USE_ATTENTION:
    dec = AttnDecoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, fr_vocab[pad_token])
    model = Seq2SeqAttn(enc, dec, fr_vocab[pad_token]).to(DEVICE)
else:
    dec = Decoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, fr_vocab[pad_token])
    model = Seq2Seq(enc, dec, fr_vocab[pad_token]).to(DEVICE)

# 3) load trọng số tương ứng (ví dụ bạn lưu best_seq2seq_attn.pt)
model.load_state_dict(torch.load("best_seq2seq.pt", map_location=DEVICE))

sentence = "A group of men are loading cotton onto a truck"

print("Greedy:", translate_sentence(sentence, model, en_vocab, fr_vocab))
print("Beam 5:", translate_sentence_beam(sentence, model, en_vocab, fr_vocab, beam_size=5))
