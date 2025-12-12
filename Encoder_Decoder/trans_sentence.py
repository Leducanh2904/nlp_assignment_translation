import torch
import spacy
from train_nmt_no_attn import Encoder, Decoder, Seq2Seq  # Nếu bạn có hàm clean_text, nếu không thì bỏ qua

# Cấu hình thiết bị
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(checkpoint_path="checkpoint_no_attn.pt"):
    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    
    config = checkpoint["config"]
    src_stoi = checkpoint["src_stoi"]
    trg_stoi = checkpoint["trg_stoi"]
    trg_itos = checkpoint["trg_itos"]
    
    # Khởi tạo model với cấu hình đã lưu
    encoder = Encoder(len(src_stoi), config["EMB_DIM"], config["HID_DIM"], 
                      config["N_LAYERS"], config["DROPOUT"], src_stoi["<pad>"])
    decoder = Decoder(len(trg_stoi), config["EMB_DIM"], config["HID_DIM"], 
                      config["N_LAYERS"], config["DROPOUT"], trg_stoi["<pad>"])
    
    model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    
    return model, src_stoi, trg_stoi, trg_itos

def translate_sentence(sentence, model, src_stoi, trg_stoi, trg_itos, max_len=50):
    model.eval()
    
    # 1. Tokenize (Dùng spacy tiếng Anh)
    try:
        spacy_en = spacy.load("en_core_web_sm")
    except OSError:
        print("Đang tải model spacy en_core_web_sm...")
        spacy.cli.download("en_core_web_sm")
        spacy_en = spacy.load("en_core_web_sm")
        
    tokens = [token.text.lower() for token in spacy_en(sentence)]
    
    # 2. Numericalize (Thêm <sos>, <eos>)
    src_indexes = [src_stoi.get("<sos>")] + \
                  [src_stoi.get(token, src_stoi.get("<unk>")) for token in tokens] + \
                  [src_stoi.get("<eos>")]
    
    src_tensor = torch.LongTensor(src_indexes).unsqueeze(0).to(DEVICE) # [1, src_len]
    src_len = torch.LongTensor([len(src_indexes)]).to(DEVICE)
    
    # 3. Feed forward Encoder
    with torch.no_grad():
        hidden, cell = model.encoder(src_tensor, src_len)

    # 4. Decode từng bước (Greedy)
    trg_indexes = [trg_stoi.get("<sos>")]
    
    for _ in range(max_len):
        trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(DEVICE) # [1]
        
        with torch.no_grad():
            output, hidden, cell = model.decoder(trg_tensor, hidden, cell)
            
        pred_token = output.argmax(1).item()
        trg_indexes.append(pred_token)
        
        if pred_token == trg_stoi.get("<eos>"):
            break
            
    # 5. Convert ids to words
    trg_tokens = [trg_itos[i] for i in trg_indexes]
    
    # Bỏ <sos> và <eos> để in ra cho đẹp
    return trg_tokens[1:-1]

if __name__ == "__main__":
    # Load model
    try:
        model, src_stoi, trg_stoi, trg_itos = load_model()
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file 'best_nmt.pt'. Hãy train model trước!")
        exit()

    print("\n--- ENGLISH TO FRENCH TRANSLATOR (Type 'q' to exit) ---")
    
    while True:
        src_sentence = input("\nNhập câu tiếng Anh: ")
        if src_sentence.lower() in ['q', 'quit', 'exit']:
            break
            
        translation_tokens = translate_sentence(src_sentence, model, src_stoi, trg_stoi, trg_itos)
        translation_text = " ".join(translation_tokens)
        
        print(f"-> Tiếng Pháp: {translation_text}")