🇬🇧 🇫🇷 Neural Machine Translation (NMT) with LSTM & Attention
Đồ án Xử lý Ngôn ngữ Tự nhiên (NLP)

Đề tài: Dịch máy Anh – Pháp / Anh – Đức sử dụng mô hình Encoder–Decoder LSTM và cơ chế Attention.

📖 Giới thiệu (Introduction)
Dự án này triển khai và so sánh hiệu năng của các mô hình Dịch máy Nơ-ron (Neural Machine Translation) để dịch từ tiếng Anh sang tiếng Pháp. Hệ thống được xây dựng hoàn toàn bằng PyTorch từ con số 0 (from scratch), không sử dụng các thư viện seq2seq có sẵn.

Dự án bao gồm 2 kiến trúc chính để so sánh:

1.Seq2Seq LSTM cơ bản: Sử dụng context vector cố định (No Attention).

2.Seq2Seq LSTM + Luong Attention: Tích hợp cơ chế Attention và Tokenizer BPE (SentencePiece) để xử lý câu dài và từ vựng mở.

📂 Cấu trúc dự án (Directory Structure)
NLP_Assignment_Translation/
├── data/                       # Thư mục chứa dữ liệu (Train/Val/Test) & BPE models
├── Encoder_Decoder/            # Source code chính
│   ├── train_nmt_no_attn.py    # Huấn luyện model cơ bản (No Attn)
│   ├── train_nmt_attn.py       # Huấn luyện model nâng cao (Luong Attn + BPE)
│   ├── eva_bleu_no_attn.py     # Tính điểm BLEU cho model cơ bản
│   ├── eva_bleu_attn.py        # Tính điểm BLEU cho model Attention
│   ├── trans_sentence.py       # Tool dịch thử câu nhập từ bàn phím
│   ├── translate_log_error.py  # So sánh kết quả dịch song song giữa 2 model
│   ├── error_analysis.py       # Phân tích lỗi chi tiết (câu dài, unk words)
│   ├── visualize_compare.py    # Vẽ biểu đồ Loss từ history
│   └── ... (.pt checkpoints)   # Sẽ không công khai checkpoint (xem thêm ở phần tài liệu đính kèm)
└── README.md

⚙️ Cài đặt (Installation)
1. Yêu cầu hệ thống
Python 3.x

CUDA (khuyến nghị để train nhanh hơn)

2. Cài đặt thư viện
Chạy lệnh sau để cài đặt các thư viện cần thiết:
pip install torch torchvision torchaudio
pip install spacy nltk matplotlib sentencepiece

3. Tải dữ liệu ngôn ngữ (Spacy)
Dự án sử dụng spacy để tách từ (tokenization) cho mô hình cơ bản:
python -m spacy download en_core_web_sm
python -m spacy download fr_core_news_sm

📊 Dữ liệu (Dataset Preparation)
Dự án sử dụng bộ dữ liệu Multi30K hoặc Flickr. Bạn cần tạo thư mục data/ tại thư mục gốc và cấu trúc file như sau:
data/
├── train.en, train.fr          # Dữ liệu huấn luyện
├── val.en, val.fr              # Dữ liệu kiểm thử (validation)
├── test_2016_flickr.en         # Dữ liệu đánh giá (test)
├── test_2016_flickr.fr
└── ...
Lưu ý: Đối với mô hình Attention, file BPE model (spm_en.model, spm_fr.model) sẽ tự động được tạo ra trong thư mục data/ khi chạy file train lần đầu.

🚀 Hướng dẫn sử dụng (Usage)
1. Huấn luyện mô hình (Training)
Bạn có thể huấn luyện hai phiên bản mô hình riêng biệt.

Mô hình 1: LSTM cơ bản (No Attention)
python train_nmt_no_attn.py --epochs 15 --batch_size 64
Output: File best_nmt_no_attn.pt và checkpoint_no_attn.pt.

Mô hình 2: LSTM + Luong Attention + BPE
python train_nmt_attn.py --epochs 15 --batch_size 64
Output: File best_nmt_attn.pt và checkpoint_attn.pt.

2. Đánh giá chất lượng (Evaluation)
Tính điểm BLEU Score trên tập test để đánh giá độ chính xác.

Đánh giá model No Attention:
python eva_bleu_no_attn.py --ckpt best_nmt_no_attn.pt

Đánh giá model Attention (Beam Search):
python eva_bleu_attn.py --ckpt best_nmt_attn.pt --beam_size 5

3. Phân tích & Trực quan hóa (Analysis & Visualization)
Vẽ biểu đồ Loss (Learning Curve): So sánh quá trình hội tụ giữa 2 mô hình.
python visualize_compare.py
Output: File ảnh comparison_loss.png.

Phân tích lỗi chi tiết: Thống kê các lỗi như từ lạ (<unk>), lỗi dịch câu dài, v.v.
python error_analysis.py

4. Dịch thử nghiệm (Inference)
Dịch tương tác (Nhập câu từ bàn phím):
python trans_sentence.py
So sánh kết quả thực tế: Chạy script này để xem 2 model dịch cùng 1 câu input khác nhau như thế nào:
python translate_log_error.py

📈 Kết quả (Results)
Dưới đây là bảng so sánh hiệu năng trên tập test Flickr 2016:
Mô hình,BLEU Score,Ghi chú
Seq2Seq (Basic),~31.86,"Gặp khó khăn với câu dài, nhiều <unk>"
Seq2Seq (Attention),~48.20,"Cải thiện vượt trội, xử lý ngữ cảnh tốt hơn"

Biểu đồ Loss
(Hình ảnh so sánh Loss function giữa 2 mô hình sẽ hiển thị ở đây sau khi bạn chạy visualize_compare.py)

👥 Tác giả (Authors)
Đồ án được thực hiện bởi sinh viên trường Đại học Sài Gòn (SGU):

Lê Đức Anh - 3122411005

Đặng Quốc Đông Quân - 3122411165

GVHD: TS. Nguyễn Tuấn Đăng

📝 Ghi chú về Git (Git LFS)
Do các file checkpoint model (.pt) thường có dung lượng lớn (>100MB), nếu bạn muốn push lên Github, hãy sử dụng Git LFS:
git lfs install
git lfs track "*.pt"
git add .gitattributes