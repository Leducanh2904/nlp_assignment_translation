import torch
import pickle
import matplotlib.pyplot as plt
import os

def load_history_no_attn(ckpt_path="checkpoint_no_attn.pt"):
    """Đọc history từ file checkpoint .pt (Model cũ)"""
    if not os.path.exists(ckpt_path):
        print(f"Warning: Không tìm thấy file {ckpt_path}")
        return None
    
    print(f"Đang đọc {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    return checkpoint.get("loss_history", None)

def load_history_attn(pkl_path="loss_history.pkl"):
    """Đọc history từ file .pkl (Model Attention)"""
    if not os.path.exists(pkl_path):
        print(f"Warning: Không tìm thấy file {pkl_path}")
        return None

    print(f"Đang đọc {pkl_path}...")
    with open(pkl_path, "rb") as f:
        history = pickle.load(f)
    
    return {
        "train": history["train_loss"],
        "valid": history["valid_loss"]
    }

def plot_single_model(history, title, filename, color_train='b--', color_valid='b-o'):
    """Vẽ biểu đồ cho 1 model riêng biệt (Train + Valid)"""
    epochs = range(1, len(history['train']) + 1)
    
    plt.figure(figsize=(10, 6))
    
    # Vẽ Train Loss (nét đứt)
    plt.plot(epochs, history['train'], color_train, alpha=0.5, label='Training Loss')
    # Vẽ Valid Loss (nét liền, có chấm tròn)
    plt.plot(epochs, history['valid'], color_valid, linewidth=2, label='Validation Loss')
    
    plt.title(title)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.savefig(filename)
    print(f"-> Đã lưu ảnh riêng: '{filename}'")
    plt.close() # Đóng hình để giải phóng bộ nhớ

def plot_comparison(hist_no_attn, hist_attn):
    """Vẽ biểu đồ so sánh 2 model (Chỉ vẽ Valid Loss)"""
    plt.figure(figsize=(12, 6))

    # Model No Attention (Màu đỏ)
    if hist_no_attn:
        epochs = range(1, len(hist_no_attn['train']) + 1)
        plt.plot(epochs, hist_no_attn['valid'], 'r--o', label='No Attention (Valid Loss)')

    # Model Attention (Màu xanh)
    if hist_attn:
        epochs = range(1, len(hist_attn['train']) + 1)
        plt.plot(epochs, hist_attn['valid'], 'b-o', linewidth=2, label='With Attention (Valid Loss)')

    plt.title('So sánh hiệu suất: Model thường vs Model Attention')
    plt.xlabel('Epochs')
    plt.ylabel('Validation Loss (Thấp hơn là tốt hơn)')
    plt.legend()
    plt.grid(True)
    
    filename = "comparison_loss.png"
    plt.savefig(filename)
    print(f"-> Đã lưu ảnh so sánh: '{filename}'")
    plt.close()

def main():
    # 1. Load dữ liệu
    hist_no_attn = load_history_no_attn()
    hist_attn = load_history_attn()

    if hist_no_attn is None and hist_attn is None:
        print("LỖI: Không tìm thấy dữ liệu history nào cả. Hãy kiểm tra lại tên file .pt và .pkl")
        return

    # 2. Vẽ ảnh riêng từng model (Nếu có dữ liệu)
    if hist_no_attn:
        plot_single_model(
            hist_no_attn, 
            "Learning Curve: Model No Attention", 
            "loss_no_attn.png",
            color_train='r--', color_valid='r-o'
        )
    
    if hist_attn:
        plot_single_model(
            hist_attn, 
            "Learning Curve: Model With Attention + BPE", 
            "loss_attn.png",
            color_train='b--', color_valid='b-o'
        )

    # 3. Vẽ ảnh so sánh
    plot_comparison(hist_no_attn, hist_attn)
    print("\nHOÀN TẤT! Hãy kiểm tra 3 file ảnh vừa tạo trong thư mục.")

if __name__ == "__main__":
    main()