import torch
import spacy
import sentencepiece as spm
import os

# Import modules
import train_nmt_no_attn as NoAttn
import train_nmt_attn as Attn

# ===========================================================================
# 1. CẤU HÌNH PATH
# ===========================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_NO_ATTN = "best_nmt_no_attn.pt"
CHECKPOINT_ATTN    = "best_nmt_attn.pt"

TEST_EN = "data/test/test_2016_flickr.en"
TEST_FR = "data/test/test_2016_flickr.fr"

# ===========================================================================
# 2. HÀM LOAD MODEL
# ===========================================================================

def load_no_attn_system():
    print(f"Loading No-Attention Model from {CHECKPOINT_NO_ATTN}...")
    checkpoint = torch.load(CHECKPOINT_NO_ATTN, map_location=DEVICE)
    config = checkpoint["config"]
    
    src_stoi = checkpoint["src_stoi"]
    src_itos = checkpoint["src_itos"]
    trg_stoi = checkpoint["trg_stoi"]
    trg_itos = checkpoint["trg_itos"]
    
    tok_en, tok_fr = NoAttn.get_tokenizers()
    
    enc = NoAttn.Encoder(len(src_itos), config["EMB_DIM"], config["HID_DIM"], 
                         config["N_LAYERS"], config["DROPOUT"], src_stoi[NoAttn.PAD])
    dec = NoAttn.Decoder(len(trg_itos), config["EMB_DIM"], config["HID_DIM"], 
                         config["N_LAYERS"], config["DROPOUT"], trg_stoi[NoAttn.PAD])
    
    model = NoAttn.Seq2Seq(enc, dec, DEVICE).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    
    return {
        "model": model, "src_stoi": src_stoi, "src_itos": src_itos,
        "trg_stoi": trg_stoi, "trg_itos": trg_itos, "tok_en": tok_en
    }

def load_attn_system():
    print(f"Loading Attention Model from {CHECKPOINT_ATTN}...")
    checkpoint = torch.load(CHECKPOINT_ATTN, map_location=DEVICE)
    config = checkpoint["config"]
    
    sp_src = spm.SentencePieceProcessor()
    sp_src.load(checkpoint["src_spm_model"])
    
    sp_trg = spm.SentencePieceProcessor()
    sp_trg.load(checkpoint["trg_spm_model"])
    
    src_stoi = checkpoint["src_stoi"]
    src_itos = checkpoint["src_itos"]
    trg_stoi = checkpoint["trg_stoi"]
    trg_itos = checkpoint["trg_itos"]
    
    src_pad_idx = sp_src.pad_id()
    trg_pad_idx = sp_trg.pad_id()
    
    enc = Attn.Encoder(len(src_itos), config["EMB_DIM"], config["HID_DIM"], 
                       config["N_LAYERS"], config["DROPOUT"], src_pad_idx)
    attention = Attn.LuongAttention(config["HID_DIM"])
    dec = Attn.Decoder(len(trg_itos), config["EMB_DIM"], config["HID_DIM"], 
                       config["N_LAYERS"], config["DROPOUT"], trg_pad_idx, attention)
    
    model = Attn.Seq2Seq(enc, dec, DEVICE, src_pad_idx, trg_pad_idx).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    
    return {
        "model": model, "sp_src": sp_src, "sp_trg": sp_trg,
        "trg_stoi": trg_stoi, "trg_itos": trg_itos
    }

# ===========================================================================
# 3. HÀM DỊCH WRAPPER
# ===========================================================================

def translate_text_no_attn(text, system):
    model = system["model"]
    src_stoi = system["src_stoi"]
    trg_itos = system["trg_itos"]
    tok_en = system["tok_en"]
    
    tokens = tok_en(text.lower().strip())
    src_tensor = NoAttn.numericalize(tokens, src_stoi).unsqueeze(0).to(DEVICE)
    src_lens = torch.tensor([len(tokens)], dtype=torch.long).to(DEVICE)
    
    translated_tokens_list = NoAttn.translate_batch(model, src_tensor, src_lens, max_len=50, 
                                                    trg_stoi=system["trg_stoi"], trg_itos=trg_itos)
    return " ".join(translated_tokens_list[0])

def translate_text_attn(text, system):
    model = system["model"]
    sp_src = system["sp_src"]
    sp_trg = system["sp_trg"]
    trg_stoi = system["trg_stoi"]
    trg_itos = system["trg_itos"]
    
    src_tensor = Attn.numericalize_bpe(text.lower().strip(), sp_src).unsqueeze(0).to(DEVICE)
    src_lens = torch.tensor([src_tensor.shape[1]], dtype=torch.long).to(DEVICE)
    
    translated_pieces_list = Attn.translate_batch(model, src_tensor, src_lens, max_len=50, 
                                                  trg_stoi=trg_stoi, trg_itos=trg_itos, beam_size=5)
    return sp_trg.DecodePieces(translated_pieces_list[0])

# ===========================================================================
# 4. ANALYSIS LOGIC
# ===========================================================================

def analyze_file(test_en_path, test_fr_path, sys_no, sys_attn):
    if not os.path.exists(test_en_path) or not os.path.exists(test_fr_path):
        print(f"Lỗi: Không tìm thấy file test.")
        return

    print("\nStarting Analysis on Test Set...")
    
    examples_unk = []
    examples_long_src = []
    examples_length_diff = []
    
    MAX_EXAMPLES = 5 

    # --- Biến thống kê ---
    stats_no = {"unk_count": 0, "total_len_pred": 0}
    stats_attn = {"unk_count": 0, "total_len_pred": 0}
    total_len_ref = 0
    
    with open(test_en_path, 'r', encoding='utf-8') as f_en, \
         open(test_fr_path, 'r', encoding='utf-8') as f_fr:
        
        src_lines = f_en.readlines()
        ref_lines = f_fr.readlines()
        total = len(src_lines)
        
        for i, (src, ref) in enumerate(zip(src_lines, ref_lines)):
            src = src.strip()
            ref = ref.strip()
            if not src: continue
            
            # Dịch
            pred_no = translate_text_no_attn(src, sys_no)
            pred_attn = translate_text_attn(src, sys_attn)
            
            # Tokenize sơ bộ để tính độ dài từ (word count)
            ref_tokens = ref.split()
            no_tokens = pred_no.split()
            attn_tokens = pred_attn.split()
            
            # --- CẬP NHẬT THỐNG KÊ ---
            # 1. Độ dài
            total_len_ref += len(ref_tokens)
            stats_no["total_len_pred"] += len(no_tokens)
            stats_attn["total_len_pred"] += len(attn_tokens)

            # 2. Đếm <unk> và lấy ví dụ
            if "<unk>" in pred_no: 
                stats_no["unk_count"] += 1
                if len(examples_unk) < MAX_EXAMPLES:
                    # Thêm ref vào dict
                    examples_unk.append({"src": src, "ref": ref, "model": "No-Attn", "pred": pred_no})

            if "<unk>" in pred_attn:
                stats_attn["unk_count"] += 1
                if len(examples_unk) < MAX_EXAMPLES:
                    # Thêm ref vào dict
                    examples_unk.append({"src": src, "ref": ref, "model": "Attn", "pred": pred_attn})

            # 3. Check câu dài
            if len(src.split()) > 20 and len(examples_long_src) < MAX_EXAMPLES:
                examples_long_src.append({
                    "src": src, "ref": ref,
                    "no_attn": pred_no, "attn": pred_attn,
                    "len": len(src.split())
                })
                
            # 4. Check chênh lệch độ dài
            if len(no_tokens) < len(ref_tokens) * 0.6 and len(attn_tokens) > len(ref_tokens) * 0.8:
                 if len(examples_length_diff) < MAX_EXAMPLES:
                    examples_length_diff.append({
                        "src": src, "ref": ref,
                        "no_attn": pred_no, "attn": pred_attn
                    })

            if (i+1) % 50 == 0:
                print(f"Processed {i+1}/{total} sentences...")

    # --- IN KẾT QUẢ THỐNG KÊ ---
    print("\n" + "="*40)
    print("THỐNG KÊ CHI TIẾT")
    print("="*40)

    # Model No Attention
    unk_rate_no = stats_no["unk_count"] / total
    avg_len_ref = total_len_ref / total
    avg_len_pred_no = stats_no["total_len_pred"] / total

    print(f"Model: No Attention")
    print(f"  - Tỉ lệ câu có <unk>: {unk_rate_no*100:.2f}%")
    print(f"  - Độ dài trung bình (ref) : {avg_len_ref:.2f} từ")
    print(f"  - Độ dài trung bình (pred): {avg_len_pred_no:.2f} từ\n")

    # Model With Attention
    unk_rate_attn = stats_attn["unk_count"] / total
    avg_len_pred_attn = stats_attn["total_len_pred"] / total

    print(f"Model: Attention + BPE")
    print(f"  - Tỉ lệ câu có <unk>: {unk_rate_attn*100:.2f}%")
    print(f"  - Độ dài trung bình (ref) : {avg_len_ref:.2f} từ")
    print(f"  - Độ dài trung bình (pred): {avg_len_pred_attn:.2f} từ")
    print("="*40 + "\n")
    
    return examples_unk, examples_long_src, examples_length_diff

# ===========================================================================
# 5. PRINTING HELPER
# ===========================================================================

def print_examples(title, examples):
    print(f"\n=== {title} ===")
    if not examples:
        print("Không tìm thấy ví dụ phù hợp.")
        return

    for idx, ex in enumerate(examples):
        print(f"\nExample #{idx+1}:")
        if "model" in ex: # Cho trường hợp unk
             print(f"  Model  : {ex['model']}")
             print(f"  Source : {ex['src']}")
             print(f"  Ref    : {ex['ref']}") # <--- ĐÃ THÊM DÒNG NÀY
             print(f"  Pred   : {ex['pred']}")
        else:
            print(f"  Source : {ex['src']}")
            print(f"  Ref    : {ex['ref']}")
            print(f"  No-Attn: {ex['no_attn']}")
            print(f"  Attn   : {ex['attn']}")

# ===========================================================================
# 6. MAIN
# ===========================================================================

def main():
    try:
        sys_no = load_no_attn_system()
        sys_attn = load_attn_system()
    except Exception as e:
        print(f"ERROR: {e}")
        print("Kiểm tra lại xem đã train xong và có file checkpoint chưa.")
        return

    ex_unk, ex_long, ex_short = analyze_file(TEST_EN, TEST_FR, sys_no, sys_attn)
    
    print_examples("ANALYSIS 1: Unknown Words (<unk>)", ex_unk)
    print_examples("ANALYSIS 2: Long Sentences (>20 words)", ex_long)
    print_examples("ANALYSIS 3: Dropped Content (Short Translations)", ex_short)
    
    print("\nDone Analysis.")

if __name__ == "__main__":
    main()