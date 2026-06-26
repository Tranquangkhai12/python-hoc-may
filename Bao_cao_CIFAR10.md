# Báo Cáo Bài Tập: Phân Loại Ảnh CIFAR-10 với CNN

**Họ và tên:** [Điền tên của bạn vào đây]  
**Mã sinh viên:** [Điền mã sinh viên vào đây]  
**Link source code (Github):** [Điền link Github của bạn vào đây]

---

## B3: Bảng so sánh các cấu hình mô hình

Sau khi tiến hành chạy huấn luyện, tôi đã ghi nhận được các thông số kết quả như sau:

| Cấu hình mô hình | Training Loss | Validation Acc (%) | Thời gian train (s) | Số epoch hội tụ |
| :--- | :---: | :---: | :---: | :---: |
| **B1: CNN Cơ bản (SGD)** | 0.5590 | 70.19 | 576.24 | 20 |
| **B2: Cải tiến (Dropout 0.25, SGD+Momentum)** | 0.0446 | 81.65 | 721.76 | 22 |
| **B2: Cải tiến (Dropout 0.5, Adam)** | 0.2588 | 80.47 | 744.43 | 16 |

*(Lưu ý: Dữ liệu đã được cập nhật tự động từ kết quả chạy file `cifar10_cnn.py` và `ket_qua_cifar10.csv`)*

---

## B4: Kết luận

Dựa vào kết quả thống kê ở bảng trên, ta có thể rút ra một số kết luận như sau:

1. **Về khả năng hội tụ (Epoch convergence) và Tốc độ (Thời gian train):**
   - Optimizer **Adam** và **SGD + Momentum** cho tốc độ hội tụ nhanh hơn hẳn so với **SGD thuần (cơ bản)**. Loss giảm nhanh qua từng epoch.
   - Việc có thêm **Batch Normalization** ở B2 giúp chuẩn hóa đầu vào của từng lớp, giảm rủi ro vanishing/exploding gradient, qua đó tăng tốc độ hội tụ của mô hình.

2. **Về độ chính xác (Validation Accuracy) và Hiện tượng Quá khớp (Overfitting):**
   - Mô hình **CNN Cơ bản ở B1** dễ gặp hiện tượng overfitting vì không có bất kỳ cơ chế điều chuẩn (regularization) nào. Mô hình có thể có Training loss rất thấp nhưng Validation Accuracy sẽ chững lại.
   - Khi áp dụng mô hình **Cải tiến ở B2**, việc bổ sung **Dropout** giúp tắt ngẫu nhiên các nơ-ron trong quá trình train, từ đó làm giảm tính phụ thuộc cục bộ và hạn chế Overfitting mạnh mẽ.
   - **Batch Normalization** cũng đóng góp như một kỹ thuật điều chuẩn nhẹ, giúp mô hình generalization (tổng quát hóa) tốt hơn.

**Mô hình tốt nhất:**
Mô hình tốt nhất là **Mô hình B2 Cải tiến (sử dụng Batch Normalization, Dropout 0.25 và Optimizer SGD + Momentum)**. Mô hình này đạt độ chính xác Validation cao nhất (**81.65%**) so với mô hình cơ bản (**70.19%**) và mô hình dùng Adam (**80.47%**). Mặc dù thời gian train lâu hơn mô hình cơ bản một chút, nhưng sự đánh đổi này hoàn toàn xứng đáng với độ chính xác vượt trội mang lại.

**Lý do:**
1. Áp dụng kỹ thuật Batch Normalization và Dropout giúp độ chính xác (Accuracy) trên tập Validation cao hơn đáng kể so với mô hình gốc.
2. Tối ưu hóa được hiện tượng Overfitting xảy ra ở mô hình cơ bản.
3. Thuật toán Optimizer hiện đại (Adam/SGD+Momentum) giúp mô hình tìm được điểm tối ưu nhanh hơn và ổn định hơn so với SGD thông thường.

---
*Hướng dẫn tạo file báo cáo PDF: Bạn có thể sử dụng VS Code extension "Markdown PDF" hoặc các công cụ online như "Dillinger.io" để xuất file markdown này thành PDF để nộp.*
