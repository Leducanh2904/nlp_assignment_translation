import os
import argparse
import torch
from torch.utils.data import DataLoader

from train_nmt_no_attn import (
    DEVICE,
    PAD,
    load_parallel,
    get_tokenizers,
    NMTDataset,
    collate_fn,
    Encoder,
    Decoder,
    Seq2Seq,
    compute_corpus_bleu,
)


def load_model_and_vocab(ckpt_path: str):
    """
    Load lại model + vocab từ checkpoint đã lưu trong train_nmt_no_attn.py
    """
    ckpt = torch.load(ckpt_path, map_location=DEVICE)

    src_stoi = ckpt["src_stoi"]
    src_itos = ckpt["src_itos"]
    trg_stoi = ckpt["trg_stoi"]
    trg_itos = ckpt["trg_itos"]
    config = ckpt.get("config", {})

    emb_dim = config.get("EMB_DIM")
    hid_dim = config.get("HID_DIM")
    n_layers = config.get("N_LAYERS")
    dropout = config.get("DROPOUT")

    # Khởi tạo lại kiến trúc giống lúc train
    encoder = Encoder(
        vocab_size=len(src_itos),
        emb_dim=emb_dim,
        hid_dim=hid_dim,
        num_layers=n_layers,
        dropout=dropout,
        pad_idx=src_stoi[PAD],
    )
    decoder = Decoder(
        vocab_size=len(trg_itos),
        emb_dim=emb_dim,
        hid_dim=hid_dim,
        num_layers=n_layers,
        dropout=dropout,
        pad_idx=trg_stoi[PAD],
    )
    model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, src_stoi, src_itos, trg_stoi, trg_itos


def build_eval_loader(
    pairs,
    src_stoi,
    trg_stoi,
    tok_en,
    tok_fr,
    batch_size: int,
):
    """
    Tạo DataLoader cho tập eval/test dùng vocab đã lưu.
    """
    dataset = NMTDataset(pairs, src_stoi, trg_stoi, tok_en, tok_fr)
    src_pad_idx = src_stoi[PAD]
    trg_pad_idx = trg_stoi[PAD]

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, src_pad_idx, trg_pad_idx),
    )
    return loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--eval_prefix", type=str, default="test/test_2016_flickr") # có thể thay đổi file test ở đây
    parser.add_argument("--src_lang", type=str, default="en")
    parser.add_argument("--trg_lang", type=str, default="fr")
    parser.add_argument("--ckpt", type=str, default="best_nmt_no_attn.pt") #load model tốt nhất
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size khi tính BLEU") #tùy chỉnh batch size
    args = parser.parse_args()

    # Đường dẫn file eval
    src_path = os.path.join(args.data_dir, f"{args.eval_prefix}.{args.src_lang}")
    trg_path = os.path.join(args.data_dir, f"{args.eval_prefix}.{args.trg_lang}")

    print("==== TÍNH BLEU ====")
    print(f"Eval src: {src_path}")
    print(f"Eval trg: {trg_path}")
    print(f"Checkpoint: {args.ckpt}")

    # Đọc dữ liệu song ngữ
    pairs = load_parallel(src_path, trg_path)
    print(f"#eval pairs = {len(pairs)}")

    # Tokenizer giống lúc train
    tok_en, tok_fr = get_tokenizers()

    # Load model + vocab
    model, src_stoi, src_itos, trg_stoi, trg_itos = load_model_and_vocab(args.ckpt)

    # Tạo DataLoader cho eval
    eval_loader = build_eval_loader(
        pairs,
        src_stoi,
        trg_stoi,
        tok_en,
        tok_fr,
        args.batch_size,
    )

    # Tính corpus BLEU
    bleu = compute_corpus_bleu(model, eval_loader, trg_itos, trg_stoi)
    print(f"\nCorpus BLEU = {bleu:.2f}")


if __name__ == "__main__":
    main()
