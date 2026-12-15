# Unified Benchmark cho 5 mô hình LLM4Rec

Bộ mã nguồn và notebook chạy trên Kaggle GPU để đánh giá công bằng 5 phương pháp gợi ý dùng mô hình ngôn ngữ lớn (P5, TIGER, LLMRec, MSL, CFlower) trên cùng một bộ dữ liệu, cùng cách chia leave-one-out và cùng bộ chấm điểm full-catalog ranking.

## Cấu trúc thư mục

- `src/config.py`: Cấu hình dùng chung cho hai tập dữ liệu (`beauty` và `ml-1m`) và siêu tham số của 5 mô hình.
- `src/data_loader.py`: Tải tự động Amazon Beauty (5-core) hoặc MovieLens-1M, lọc k-core, sắp xếp theo thời gian và chia train/val/test theo leave-one-out.
- `src/rqvae.py`: Mã hóa văn bản mặt hàng bằng Sentence-BERT (`all-MiniLM-L6-v2`), huấn luyện RQ-VAE sinh Semantic ID chống trùng lặp và dựng Prefix Trie dùng chung cho TIGER, MSL, CFlower.
- `src/evaluator.py`: Chấm điểm chung `Recall@5/10/20`, `NDCG@5/10/20`, `MRR@20`, `Coverage@10`, `TailRecall@10`, `PopBias@10`, thời gian huấn luyện, độ trễ suy luận (ms/user), VRAM đỉnh và lưu các trường hợp dự đoán sai.
- `src/models/p5_model.py`: P5 (T5-small đa mẫu prompt text-to-text).
- `src/models/tiger_model.py`: TIGER (T5-small trên Semantic ID + beam search ràng buộc theo Prefix Trie).
- `src/models/msl_model.py`: MSL (Masked Softmax Loss giới hạn trên tập token hợp lệ `Z_valid` của Prefix Trie + Adaptive Temperature Strategy).
- `src/models/cflower_model.py`: CFlower (Offline Conservative GFlowNet trên DAG tiền tố sinh từ tập train: state log-flow head, phần thưởng khử thiên lệch phổ biến, Conservative SubTB phạt rò rỉ xác suất ngoài DAG và lấy mẫu on-policy trong DAG).
- `src/models/llmrec_model.py`: LLMRec (sinh 3 loại tăng cường bằng `Qwen2.5-3B-Instruct` 4-bit miễn phí thay API trả phí + LightGCN + BPR Noise Pruning + MAE).
- `src/reporting.py`: Gom các file `metrics_*.json` thành bảng CSV, bảng LaTeX (`benchmark_table.tex`) và 3 biểu đồ so sánh.
- `run_benchmark.py`: Giao diện dòng lệnh chạy từng bước hoặc chạy trọn gói.
- `notebooks/`: 4 notebook tách bước để chạy an toàn trên Kaggle T4/P100.

## Cách chạy trên Kaggle

1. Đẩy thư mục này lên một repo GitHub (hoặc nén zip và tải lên mục Datasets trên Kaggle).
2. Tạo notebook mới trên Kaggle, bật **Accelerator: GPU T4 x2** (hoặc P100) và bật **Internet** cho bước tải dữ liệu và checkpoint.
3. Chạy lần lượt 4 notebook trong thư mục `notebooks/`:
   - `01_prepare_and_rqvae.ipynb` (khoảng 5 phút): Tải dữ liệu, chia split, tạo embedding và Semantic ID. Lưu output của notebook thành Dataset trung gian (hoặc chạy tiếp trong cùng phiên).
   - `02_llmrec_pipeline.ipynb` (khoảng 15-50 phút): Chạy `Qwen2.5-3B-Instruct` sinh dữ liệu tăng cường (tự lưu cache) và huấn luyện, đánh giá LLMRec.
   - `03_seq_models_benchmark.ipynb` (khoảng 2-3 giờ): Chạy lần lượt P5, TIGER, MSL và CFlower; mỗi mô hình lưu riêng `metrics_<ten>.json` nên chạy lại sẽ tự bỏ qua mô hình đã xong.
   - `04_aggregate_and_report.ipynb` (khoảng 1 phút): Gộp toàn bộ kết quả thành `benchmark_summary.csv`, `benchmark_table.tex` và 3 biểu đồ PNG.

## Chạy nhanh qua dòng lệnh

Kiểm thử nhanh pipeline với tập nhỏ (300 user, 2 epoch):

```bash
python run_benchmark.py --dataset ml-1m --stage prepare --smoke-test
python run_benchmark.py --dataset ml-1m --stage llmrec --smoke-test --no-open-llm
python run_benchmark.py --dataset ml-1m --stage seq --smoke-test
python run_benchmark.py --dataset ml-1m --stage report
```

Chạy đủ toàn bộ benchmark trên Amazon Beauty (5-core):

```bash
python run_benchmark.py --dataset beauty --stage all
```

## Lưu ý khi đưa số liệu vào báo cáo

- Bốn mô hình P5, TIGER, MSL và CFlower đều thuộc bài toán gợi ý tuần tự (sử dụng thứ tự lịch sử tương tác).
- LLMRec thuộc nhóm lọc cộng tác trên đồ thị (không dùng thứ tự thời gian trong tập train), nhưng được đặt trên cùng tập dữ liệu, cùng tập test và cùng hàm đánh giá full-catalog ranking để so sánh công bằng các hướng tiếp cận. Khi viết phần phân tích thực nghiệm cần nêu rõ sự khác biệt này.
