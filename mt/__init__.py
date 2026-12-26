"""Dịch máy Anh–Việt: dữ liệu MTet, Transformer train from scratch, đánh giá trên FLORES."""

import os

# Khung này chỉ dùng PyTorch. Trên Colab/Kaggle, transformers sẽ tự nạp TensorFlow nếu
# thấy nó được cài sẵn, và lệnh nạp đó hỏng khi protobuf lệch phiên bản (thường gặp sau
# khi cài unbabel-comet). Phải đặt trước lần import transformers đầu tiên.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
