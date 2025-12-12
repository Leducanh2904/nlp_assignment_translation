import torch
import spacy
import os
import random
import sentencepiece as spm

# --- Import các thành phần của Model cũ ---
# Lưu ý: File train_nmt_no_attn.py phải nằm cùng thư mục
from train_nmt_no_attn import (
    Encoder as EncoderNoAttn,
    Decoder as DecoderNoAttn,
    Seq2Seq as Seq2SeqNoAttn,
    load_parallel,
    get_tokenizers
)

# --- Import các thành phần của Model mới ---
# Lưu ý: File train_nmt_attn.py phải nằm cùng thư mục
from train_nmt_attn import (
    Encoder as EncoderAttn,
    Decoder as DecoderAttn,
    Seq2Seq as Seq2SeqAttn,
    LuongAttention,
    beam_search_decode
)

# Cấu hình thiết bị
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. HÀM LOAD MODEL CŨ (NO ATTENTION)
# ==========================================
def load_model_no_attn(checkpoint_path="best_nmt_no_attn.pt"):
    print(f"Loading Model 1 (No Attention) from {checkpoint_path}...")
    if not os.path.exists(checkpoint_path):
        print(f"Lỗi: Không tìm thấy file {checkpoint_path}")
        return None, None, None, None, None

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    config = checkpoint["config"]
    src_stoi = checkpoint["src_stoi"]
    trg_stoi = checkpoint["trg_stoi"]
    trg_itos = checkpoint["trg_itos"]

    encoder = EncoderNoAttn(len(src_stoi), config["EMB_DIM"], config["HID_DIM"], 
                            config["N_LAYERS"], config["DROPOUT"], src_stoi["<pad>"])
    decoder = DecoderNoAttn(len(trg_stoi), config["EMB_DIM"], config["HID_DIM"], 
                            config["N_LAYERS"], config["DROPOUT"], trg_stoi["<pad>"])
    
    model = Seq2SeqNoAttn(encoder, decoder, DEVICE).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    
    # Load tokenizers spacy
    tok_en, _ = get_tokenizers()
    
    return model, src_stoi, trg_stoi, trg_itos, tok_en

def translate_no_attn(sentence, model, src_stoi, trg_stoi, trg_itos, tok_en):
    # Tokenize
    tokens = tok_en(sentence.lower())
    # Numericalize
    src_indexes = [src_stoi.get("<sos>")] + [src_stoi.get(t, src_stoi.get("<unk>")) for t in tokens] + [src_stoi.get("<eos>")]
    src_tensor = torch.LongTensor(src_indexes).unsqueeze(0).to(DEVICE)
    src_len = torch.LongTensor([len(src_indexes)]).to(DEVICE)

    with torch.no_grad():
        hidden, cell = model.encoder(src_tensor, src_len)

    trg_indexes = [trg_stoi.get("<sos>")]
    # Greedy decode loop
    for _ in range(50):
        trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(DEVICE)
        with torch.no_grad():
            output, hidden, cell = model.decoder(trg_tensor, hidden, cell)
        pred_token = output.argmax(1).item()
        trg_indexes.append(pred_token)
        if pred_token == trg_stoi.get("<eos>"):
            break
    
    trg_tokens = [trg_itos[i] for i in trg_indexes]
    return " ".join(trg_tokens[1:-1])

# ==========================================
# 2. HÀM LOAD MODEL MỚI (ATTENTION + BPE)
# ==========================================
def load_model_attn(checkpoint_path="best_nmt_attn.pt", data_dir="data"):
    print(f"Loading Model 2 (Attention + BPE) from {checkpoint_path}...")
    if not os.path.exists(checkpoint_path):
        print(f"Lỗi: Không tìm thấy file {checkpoint_path}")
        return None, None, None, None

    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    config = ckpt["config"]
    
    # Load BPE Models (Dựa trên ảnh: data/spm_en.model)
    src_spm_path = os.path.join(data_dir, "spm_en.model")
    trg_spm_path = os.path.join(data_dir, "spm_fr.model")
    
    if not os.path.exists(src_spm_path):
        print(f"Lỗi: Không tìm thấy file BPE tại {src_spm_path}")
        return None, None, None, None

    sp_src = spm.SentencePieceProcessor()
    sp_src.load(src_spm_path)
    sp_trg = spm.SentencePieceProcessor()
    sp_trg.load(trg_spm_path)
    
    # Init Model Architecture
    src_vocab_size = sp_src.get_piece_size()
    trg_vocab_size = sp_trg.get_piece_size()
    
    encoder = EncoderAttn(src_vocab_size, config["EMB_DIM"], config["HID_DIM"], config["N_LAYERS"], config["DROPOUT"], sp_src.pad_id())
    attention = LuongAttention(config["HID_DIM"])
    decoder = DecoderAttn(trg_vocab_size, config["EMB_DIM"], config["HID_DIM"], config["N_LAYERS"], config["DROPOUT"], sp_trg.pad_id(), attention)
    
    model = Seq2SeqAttn(encoder, decoder, DEVICE, sp_src.pad_id(), sp_trg.pad_id()).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    # Tạo trg_stoi giả để dùng cho hàm beam_search_decode (vốn yêu cầu dictionary)
    trg_itos = [sp_trg.id_to_piece(i) for i in range(trg_vocab_size)]
    trg_stoi = {w: i for i, w in enumerate(trg_itos)}
    
    return model, sp_src, sp_trg, trg_stoi

def translate_attn(sentence, model, sp_src, sp_trg, trg_stoi):
    # Encode BPE
    src_ids = [sp_src.bos_id()] + sp_src.encode(sentence.lower(), out_type=int) + [sp_src.eos_id()]
    src_tensor = torch.LongTensor(src_ids).unsqueeze(0).to(DEVICE)
    src_len = torch.LongTensor([len(src_ids)]).to(DEVICE)
    
    # Beam Search Decoding (Imported from train_nmt_attn)
    # Lưu ý: max_len và beam_size lấy theo config train
    pred_ids = beam_search_decode(model, src_tensor, src_len, trg_stoi, max_len=50, beam_size=5)
    
    # Lọc bỏ EOS để decode đẹp hơn
    clean_ids = [idx for idx in pred_ids if idx != sp_trg.eos_id()]
    return sp_trg.decode(clean_ids)

# ==========================================
# 3. MAIN: CHẠY SO SÁNH
# ==========================================
def main():
    # --- CẤU HÌNH ĐƯỜNG DẪN (DỰA TRÊN ẢNH FOLDER) ---
    DATA_DIR = "data"
    
    # Lưu ý: Trong ảnh folder có thư mục "data/test". 
    # Bạn cần kiểm tra xem bên trong đó file tên là "test.en" hay "test_2016_flickr.en"
    # Tôi để mặc định là "test.en", nếu lỗi FileNotFoundError hãy sửa dòng dưới này:
    TEST_FILE_PREFIX = "test_2016_flickr"  # Ví dụ: "test" hoặc "test_2016_flickr"
    
    test_src_path = os.path.join(DATA_DIR, "test", f"{TEST_FILE_PREFIX}.en")
    test_trg_path = os.path.join(DATA_DIR, "test", f"{TEST_FILE_PREFIX}.fr")

    # Fallback: Nếu không tìm thấy trong data/test, thử tìm ở data/ (phòng khi bạn để lẫn lộn)
    if not os.path.exists(test_src_path):
        print(f"Không tìm thấy file tại {test_src_path}, thử tìm ở thư mục data/...")
        test_src_path = os.path.join(DATA_DIR, f"{TEST_FILE_PREFIX}.en")
        test_trg_path = os.path.join(DATA_DIR, f"{TEST_FILE_PREFIX}.fr")

    # 1. Load Data Test
    print(f"Đang đọc dữ liệu test từ: {test_src_path}")
    if not os.path.exists(test_src_path):
        print("LỖI: Không tìm thấy file dữ liệu test. Hãy mở file code sửa lại biến TEST_FILE_PREFIX.")
        return

    pairs = load_parallel(test_src_path, test_trg_path)
    print(f"-> Tổng số câu test tìm thấy: {len(pairs)}")

    # 2. Load Model 1 (No Attention) - File nằm ở root
    model1, src_stoi1, trg_stoi1, trg_itos1, tok_en1 = load_model_no_attn("best_nmt_no_attn.pt")

    # 3. Load Model 2 (Attention + BPE) - File nằm ở root
    # Lưu ý: Trong ảnh bạn gửi tên file là "best_nmt_attn.pt"
    model2, sp_src2, sp_trg2, trg_stoi2 = load_model_attn("best_nmt_attn.pt", DATA_DIR)

    if model1 is None or model2 is None:
        print("Dừng chương trình do thiếu model.")
        return

    # 4. Chọn ngẫu nhiên 5 câu
    print("\nĐang chọn ngẫu nhiên 5 câu để so sánh...")
    random.seed(42) # Cố định seed để dễ làm báo cáo
    samples = random.sample(pairs, 5)

    print("\n" + "="*80)
    print(f"{'KẾT QUẢ SO SÁNH (NO ATTN vs ATTN+BPE)':^80}")
    print("="*80)

    for i, (src_text, ref_text) in enumerate(samples):
        print(f"\nExample #{i+1}:")
        print(f"Input (En)   : {src_text}")
        print(f"Ref (Fr)     : {ref_text}")
        
        # Dịch Model 1
        try:
            out1 = translate_no_attn(src_text, model1, src_stoi1, trg_stoi1, trg_itos1, tok_en1)
        except Exception as e:
            out1 = f"[Lỗi dịch: {e}]"

        # Dịch Model 2
        try:
            out2 = translate_attn(src_text, model2, sp_src2, sp_trg2, trg_stoi2)
        except Exception as e:
            out2 = f"[Lỗi dịch: {e}]"

        print(f"Model NoAttn : {out1}")
        print(f"Model Attn   : {out2}")
        print("-" * 50)

if __name__ == "__main__":
    main()