
# 🧠 English → French Neural Machine Translation (Seq2Seq LSTM)

Đồ án môn **Xử lý Ngôn ngữ Tự nhiên** – **Dịch máy Anh–Pháp** với mô hình **Encoder–Decoder LSTM**.

Project gồm 2 mô hình:
- **Model 1:** Seq2Seq LSTM **không Attention** (word-level, greedy decoding)
- **Model 2:** Seq2Seq LSTM **có Luong Attention + BPE (SentencePiece) + Beam Search (beam = 5)**

---

## ✨ Kết quả đầu ra

Sau khi train, hệ thống sinh ra các file:

### Model 1 – No Attention
- `checkpoint_no_attn.pt`
- `best_nmt_no_attn.pt`

### Model 2 – Attention + BPE
- `checkpoint_attn.pt`
- `best_nmt_attn.pt`
- `loss_history.pkl`
- `spm_en.model`, `spm_fr.model`

---

## 📁 Cấu trúc thư mục

```
project/
├─ data/
│  ├─ Train/
│  │  ├─ train.en
│  │  └─ train.fr
│  ├─ Val/
│  │  ├─ val.en
│  │  └─ val.fr
│  └─ test/
│     ├─ test_2016_flickr.en
│     └─ test_2016_flickr.fr
│     ├─ test_2017_mscoco.en
│     └─ test_2017_mscoco.fr
│     ├─ test_2018_flickr.en
│     └─ test_2018_flickr.fr
├─ train_nmt_no_attn.py
├─ train_nmt_attn.py
├─ eva_bleu_no_attn.py
├─ eva_bleu_attn.py
├─ trans_sentence.py
├─ translate_log_error.py
├─ visualize_compare.py
└─ error_analysis.py
```

---

## ⬇️ Chuẩn bị dữ liệu

Bạn cần chuẩn bị dữ liệu song ngữ Anh–Pháp với định dạng:
- `.en` cho tiếng Anh
- `.fr` cho tiếng Pháp

Sau đó copy vào đúng thư mục:
- Train: `data/Train/train.en`, `train.fr`
- Validation: `data/Val/val.en`, `val.fr`
- Test: `data/test/test_2016_flickr.en`, `test_2016_flickr.fr`, `test_2017_mscoco.en`, `test_2017_mscoco.fr`,`test_2018_flickr.en`,`test_2018_flickr.fr`
---

## 🧩 Cài đặt thư viện

Khuyến nghị dùng môi trường ảo:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

Cài đặt các thư viện cần thiết:

```bash
pip install torch spacy nltk sentencepiece matplotlib
```

Cài model cho spaCy:

```bash
python -m spacy download en_core_web_sm
python -m spacy download fr_core_news_sm
```

---

## 🚀 Train mô hình

### Train Model 1 – No Attention

```bash
python train_nmt_no_attn.py --data_dir data --train_prefix Train/train --valid_prefix Val/val
```

Output:
- `checkpoint_no_attn.pt`
- `best_nmt_no_attn.pt`

---

### Train Model 2 – Attention + BPE

```bash
python train_nmt_attn.py --data_dir data --train_prefix Train/train --valid_prefix Val/val --bpe_vocab_size 10000
```

Output:
- `checkpoint_attn.pt`
- `best_nmt_attn.pt`
- `loss_history.pkl`
- file SentencePiece `.model`

---

## 📏 Đánh giá BLEU score

### Model 1

```bash
python eva_bleu_no_attn.py --data_dir data --eval_prefix test/test_2016_flickr --ckpt best_nmt_no_attn.pt
```

### Model 2

```bash
python eva_bleu_attn.py --data_dir data --eval_prefix test/test_2016_flickr --ckpt best_nmt_attn.pt --beam_size 5
```

---

## 🗣️ Dịch một câu bất kỳ

```bash
python trans_sentence.py
```

Script sẽ load checkpoint và dịch câu bạn nhập từ tiếng Anh sang tiếng Pháp.

---

## 📊 So sánh loss hai mô hình

```bash
python visualize_compare.py
```

Script sẽ vẽ biểu đồ loss và so sánh model có và không có Attention.

---

## 🔍 Phân tích lỗi

```bash
python translate_log_error.py
python error_analysis.py
```

Các script này hỗ trợ:
- So sánh output 2 model
- In ví dụ dịch sai
- Phục vụ viết báo cáo đồ án

---

## 📌 Ghi chú

- Đảm bảo đúng đường dẫn file dữ liệu
- Chạy model Attention trước để sinh file BPE
- Có thể thay đổi `eval_prefix` nếu dùng bộ test khác

---

**Thông tin đồ án**

- **Sinh viên:**  
  - Lê Đức Anh – 3122411005  
  - Đặng Quốc Đông Quân – 3122411165
- **Giảng viên hướng dẫn:** TS. Nguyễn Tuấn Đăng
- **Môn học:** Xử lý Ngôn ngữ Tự nhiên
