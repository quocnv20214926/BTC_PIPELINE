# Chiến lược

Chiến lược touch_direction_h1_v2 giao dịch BTC theo khung 1 giờ. Mỗi giờ mô hình ước lượng hai điều: xác suất giá chạm biên ±b trong vài giờ tới (mô hình touch) và xác suất giá đi lên hay đi xuống (mô hình direction).

Điều kiện vào lệnh: xác suất chạm nằm trong nhóm cao nhất 20% của 14 ngày gần nhất, và độ lệch hướng nằm trong nhóm cao nhất 10% của 90 ngày gần nhất, cân bằng hai phía long và short.

Mô hình hướng là trung bình 50% XGBoost và 50% LSTM, huấn luyện với 5 hạt giống ngẫu nhiên. Phần giải thích đặc trưng chỉ lấy được từ XGBoost; LSTM không phân rã được.

Chốt lời (TP) và cắt lỗ (SL) đặt đối xứng tỉ lệ 1:1 theo biên b, với b = độ biến động EWM 168 giờ nhân căn 8, giới hạn trong khoảng 1% đến 5%. Một lệnh được giữ tối đa 9 giờ.

Lệnh vào bằng lệnh giới hạn (limit) hơi lùi so với giá đóng cửa, chờ tối đa 10 phút; nếu khớp thì trả phí maker 0.02%, thoát bằng taker 0.05%. Tối đa 5 lệnh cùng mở và cách nhau ít nhất 1 giờ.

Mỗi lệnh chịu rủi ro 1% tài khoản (lãi kép). Kết quả tính bằng R, trong đó 1R là mức lỗ khi chạm SL.
