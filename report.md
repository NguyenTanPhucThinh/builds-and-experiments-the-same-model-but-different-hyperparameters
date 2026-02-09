# So sánh các Experiment (Overfitting / Underfitting)

| Experiment | Train Loss | Test Loss | Dấu hiệu overfitting | Mức độ tổng quát hóa | Kết luận |
|-----------|------------|-----------|-----------------------|------------------------|----------|
| **Exp 1** | Giảm mạnh liên tục | Giảm đến epoch 4–5 rồi tăng vọt | Tăng test loss mạnh từ epoch 6–9, khoảng cách train-test lớn | Kém | Overfitting nặng |
| **Exp 2** | Giảm đều | Giảm cùng chiều, chỉ tăng nhẹ cuối | Không có spike lớn, khoảng cách nhỏ | Tốt nhất | Fit tốt, gần như không overfitting |
| **Exp 3** | Giảm mượt, ổn định | Giảm đến epoch 6 rồi tăng nhẹ | Tăng test loss nhẹ, không đột ngột | Trung bình khá | Overfitting mức vừa |
| **Exp 4** | Giảm đều | Giảm ổn định, chỉ tăng nhẹ vài điểm | Không tăng mạnh cuối, test loss ổn định | Khá tốt | Fit tốt, overfitting rất nhẹ |
| **Exp 5** | Giảm rất mạnh | Giảm đầu rồi tăng mạnh từ epoch 6 | Spike test loss lớn nhất, chênh lệch rất lớn | Rất kém | Overfitting nặng nhất |

# Evaluate F1, Accuracy, Recall, F1 
![alt text](image.png)
Trong cả 4 metrics (Accuracy, Precision, Recall, F1), Experiment 4 đều đứng đầu.
--> Model 4 tổng quát tốt nhất
Bởi vì nó:
- Ít overfitting nhất
- Phân biệt hai class ổn định
- Hiệu suất cao và cân bằng
→ Đây là best model trong toàn bộ pipeline.
Bốn model này có kết quả khá sát nhau (76–78%).
Tuy nhiên:
Exp 2 và Exp 3 nhỉnh hơn Exp 1 và Exp 5 một chút
Exp 1 và Exp 5 gần giống nhau, bởi exp5 chỉ dùng hơn exp1 early stopping → cũng giống nhau ở metrics

![alt text](image-1.png)
Experiment 1
Dự đoán lớp Cat khá tốt nhưng lớp Dog bị nhầm sang Cat khá nhiều (368 mẫu).
Mô hình hơi thiên về dự đoán Cat → dấu hiệu overfitting và bias nhẹ.
Experiment 2
Cân bằng nhất: số lỗi cho cả hai lớp đều thấp hơn các experiment khác.
Mô hình phân biệt Cat và Dog tốt, ít nhầm lẫn nhất → độ tổng quát cao.
Experiment 3
Khá giống Exp 1 nhưng lỗi ít hơn.
Vẫn có xu hướng nhầm Dog thành Cat, nhưng mức độ nhẹ hơn → overfitting vừa.
Experiment 4
Hiệu suất tốt gần bằng Exp 2.
Ít nhầm nhất trong tất cả (đặc biệt lớp Dog chỉ sai 245 mẫu).
Mô hình fit khá tốt và ổn định.
Experiment 5
Kết quả gần giống hoàn toàn với Exp 1.
Vẫn nhầm Dog sang Cat nhiều (368 mẫu) → early stopping không cải thiện vì đã dừng quá muộn.


