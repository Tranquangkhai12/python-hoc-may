from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

def create_report():
    doc = Document()
    
    # Tiêu đề
    title = doc.add_heading('Báo Cáo Bài Tập: Phân Loại Ảnh CIFAR-10 với CNN', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # Thông tin sinh viên
    doc.add_paragraph('Họ và tên: Trần Quang Khải')
    doc.add_paragraph('Mã sinh viên: BIT230207')
    doc.add_paragraph('Link source code (Github): https://github.com/Tranquangkhai12/python-hoc-may')
    
    doc.add_paragraph('='*50)
    
    # B3
    doc.add_heading('B3: Bảng so sánh các cấu hình mô hình', level=1)
    doc.add_paragraph('Sau khi tiến hành chạy huấn luyện, kết quả ghi nhận được các thông số như sau:')
    
    # Bảng
    table = doc.add_table(rows=4, cols=5)
    table.style = 'Table Grid'
    hdr_cells = table.rows[0].cells
    headers = ['Cấu hình mô hình', 'Training Loss', 'Validation Acc (%)', 'Thời gian train (s)', 'Số epoch hội tụ']
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        
    data = [
        ['B1: CNN Cơ bản (SGD)', '0.5590', '70.19', '576.24', '20'],
        ['B2: Cải tiến (Dropout 0.25, SGD+Momentum)', '0.0446', '81.65', '721.76', '22'],
        ['B2: Cải tiến (Dropout 0.5, Adam)', '0.2588', '80.47', '744.43', '16']
    ]
    
    for i, row in enumerate(data):
        row_cells = table.rows[i+1].cells
        for j, val in enumerate(row):
            row_cells[j].text = val

    doc.add_paragraph('\n')
    
    # B4
    doc.add_heading('B4: Kết luận', level=1)
    doc.add_paragraph('Dựa vào kết quả thống kê ở bảng trên, ta có thể rút ra một số kết luận như sau:')
    
    doc.add_heading('1. Về khả năng hội tụ và tốc độ:', level=2)
    doc.add_paragraph('- Optimizer Adam và SGD + Momentum cho tốc độ hội tụ nhanh hơn so với SGD thuần (cơ bản). Loss giảm nhanh qua từng epoch.', style='List Bullet')
    doc.add_paragraph('- Việc có thêm Batch Normalization ở B2 giúp chuẩn hóa đầu vào của từng lớp, giảm rủi ro vanishing/exploding gradient, qua đó tăng tốc độ hội tụ của mô hình.', style='List Bullet')
    
    doc.add_heading('2. Về độ chính xác và Hiện tượng Quá khớp (Overfitting):', level=2)
    doc.add_paragraph('- Mô hình CNN Cơ bản ở B1 dễ gặp hiện tượng overfitting vì không có bất kỳ cơ chế điều chuẩn (regularization) nào.', style='List Bullet')
    doc.add_paragraph('- Khi áp dụng mô hình Cải tiến ở B2, việc bổ sung Dropout giúp tắt ngẫu nhiên các nơ-ron trong quá trình train, từ đó làm giảm tính phụ thuộc cục bộ và hạn chế Overfitting mạnh mẽ.', style='List Bullet')
    doc.add_paragraph('- Batch Normalization cũng đóng góp như một kỹ thuật điều chuẩn nhẹ, giúp mô hình generalization (tổng quát hóa) tốt hơn.', style='List Bullet')
    
    doc.add_heading('Mô hình tốt nhất:', level=2)
    p = doc.add_paragraph()
    p.add_run('Mô hình tốt nhất là ').bold = True
    p.add_run('Mô hình B2 Cải tiến (sử dụng Batch Normalization, Dropout 0.25 và Optimizer SGD + Momentum)').bold = True
    p.add_run('. Mô hình này đạt độ chính xác Validation cao nhất (81.65%) so với mô hình cơ bản (70.19%) và mô hình dùng Adam (80.47%). Mặc dù thời gian train lâu hơn mô hình cơ bản một chút, nhưng sự đánh đổi này hoàn toàn xứng đáng với độ chính xác vượt trội mang lại.')
    
    doc.add_heading('Lý do:', level=2)
    p2 = doc.add_paragraph('1. Áp dụng kỹ thuật Batch Normalization và Dropout giúp độ chính xác (Accuracy) trên tập Validation cao hơn đáng kể so với mô hình gốc.')
    p3 = doc.add_paragraph('2. Tối ưu hóa được hiện tượng Overfitting xảy ra ở mô hình cơ bản.')
    p4 = doc.add_paragraph('3. Thuật toán Optimizer hiện đại (SGD+Momentum) giúp mô hình tìm được điểm tối ưu hiệu quả và đạt accuracy cao nhất.')
    
    doc.save('Bao_cao_CIFAR10_HoanThien.docx')
    print("Done! File Bao_cao_CIFAR10_HoanThien.docx has been created.")

if __name__ == "__main__":
    create_report()
