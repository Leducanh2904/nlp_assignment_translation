import os
import argparse
import torch
import sentencepiece as spm
from torch.utils.data import DataLoader

# Import các thành phần từ file train_nmt_attn
from train_nmt_attn import (
    DEVICE,
    load_parallel,
    NMTDataset,
    collate_fn,
    Encoder,
    Decoder,
    Seq2Seq,
    LuongAttention,
    compute_corpus_bleu
)

def load_model_and_spm(ckpt_path: str, data_dir: str):
    """
    Load model, config và 2 file model SentencePiece (BPE)
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: {ckpt_path}")

    print(f"Đang load model từ: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=DEVICE)

    config = ckpt.get("config", {})
    
    # Load thông số model
    emb_dim = config.get("EMB_DIM", 512)
    hid_dim = config.get("HID_DIM", 512)
    n_layers = config.get("N_LAYERS", 2)
    dropout = config.get("DROPOUT", 0.3)
    
    # Load SentencePiece Models
    # Tìm file .model trong cùng thư mục data
    # (Vì đường dẫn lưu trong checkpoint có thể khác máy hiện tại)
    src_spm_filename = "spm_en.model" # Tên mặc định lúc train
    trg_spm_filename = "spm_fr.model"
    
    src_spm_path = os.path.join(data_dir, src_spm_filename)
    trg_spm_path = os.path.join(data_dir, trg_spm_filename)

    if not os.path.exists(src_spm_path) or not os.path.exists(trg_spm_path):
        # Fallback: Thử lấy đường dẫn gốc từ checkpoint nếu không tìm thấy trong data_dir
        print(f"Không tìm thấy BPE model trong {data_dir}, thử dùng đường dẫn gốc...")
        src_spm_path = ckpt.get("src_spm_model", "spm_en.model")
        trg_spm_path = ckpt.get("trg_spm_model", "spm_fr.model")

    if not os.path.exists(src_spm_path) or not os.path.exists(trg_spm_path):
         raise FileNotFoundError(f"Thiếu file BPE model. Hãy đảm bảo spm_en.model và spm_fr.model nằm trong {data_dir}")

    print(f"Loading BPE models:\n - Src: {src_spm_path}\n - Trg: {trg_spm_path}")
    sp_src = spm.SentencePieceProcessor()
    sp_src.load(src_spm_path)
    
    sp_trg = spm.SentencePieceProcessor()
    sp_trg.load(trg_spm_path)

    # Lấy vocab size thực tế từ BPE
    src_vocab_size = sp_src.get_piece_size()
    trg_vocab_size = sp_trg.get_piece_size()
    
    src_pad_idx = sp_src.pad_id()
    trg_pad_idx = sp_trg.pad_id()

    # Khởi tạo kiến trúc Model (Có Attention)
    encoder = Encoder(src_vocab_size, emb_dim, hid_dim, n_layers, dropout, src_pad_idx)
    attention = LuongAttention(hid_dim)
    decoder = Decoder(trg_vocab_size, emb_dim, hid_dim, n_layers, dropout, trg_pad_idx, attention)
    
    model = Seq2Seq(encoder, decoder, DEVICE, src_pad_idx, trg_pad_idx).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    # Tạo mapping stoi, itos để dùng cho hàm tính BLEU
    src_itos = [sp_src.id_to_piece(i) for i in range(src_vocab_size)]
    trg_itos = [sp_trg.id_to_piece(i) for i in range(trg_vocab_size)]
    src_stoi = {w: i for i, w in enumerate(src_itos)}
    trg_stoi = {w: i for i, w in enumerate(trg_itos)}

    return model, sp_src, sp_trg, src_stoi, src_itos, trg_stoi, trg_itos

def main():
    parser = argparse.ArgumentParser()
    
    # --- CẤU HÌNH MẶC ĐỊNH ---
    parser.add_argument("--data_dir", type=str, default="data", help="Thư mục chứa data và file BPE model")
    
    # SỬA LẠI: Bỏ prefix 'data/' để tránh lỗi lặp đường dẫn
    parser.add_argument("--eval_prefix", type=str, default="test/test_2016_flickr") 
    parser.add_argument("--src_lang", type=str, default="en")
    parser.add_argument("--trg_lang", type=str, default="fr")
    
    # Load file checkpoint BPE + Attention
    parser.add_argument("--ckpt", type=str, default="best_nmt_attn.pt")
    
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--beam_size", type=int, default=5) # Beam size mặc định = 5
    
    args = parser.parse_args()

    # Đường dẫn file eval
    src_path = os.path.join(args.data_dir, f"{args.eval_prefix}.{args.src_lang}")
    trg_path = os.path.join(args.data_dir, f"{args.eval_prefix}.{args.trg_lang}")

    print("==== ĐÁNH GIÁ MODEL ATTENTION + BPE (BEAM SEARCH) ====")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Data Src: {src_path}")
    print(f"Data Trg: {trg_path}")

    # 1. Đọc dữ liệu text
    if not os.path.exists(src_path) or not os.path.exists(trg_path):
        print(f"LỖI: Không tìm thấy file dữ liệu tại {src_path}. Kiểm tra lại --eval_prefix")
        return

    pairs = load_parallel(src_path, trg_path)
    print(f"#Eval pairs: {len(pairs)}")

    # 2. Load Model & Tokenizers
    try:
        model, sp_src, sp_trg, src_stoi, src_itos, trg_stoi, trg_itos = load_model_and_spm(args.ckpt, args.data_dir)
    except Exception as e:
        print(f"Lỗi load model: {e}")
        return

    # 3. Tính BLEU Score
    # Build dataset dùng sp_src, sp_trg vừa load
    dataset = NMTDataset(pairs, sp_src, sp_trg)
    loader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        collate_fn=lambda b: collate_fn(b, sp_src.pad_id(), sp_trg.pad_id())
    )

    print(f"\nĐang tính toán BLEU với Beam Size = {args.beam_size}...")
    print("(Quá trình này có thể mất thời gian hơn do dùng Beam Search...)")
    
    # Dùng hàm có sẵn trong train_nmt_attn để tính
    # Lưu ý: Hàm này tính BLEU dựa trên các token đã decode bởi Beam Search
    bleu = compute_corpus_bleu(model, loader, trg_itos, trg_stoi)
    print(f"\n>> Corpus BLEU Score: {bleu:.2f}")

if __name__ == "__main__":
    main()