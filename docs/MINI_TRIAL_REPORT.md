# AM-PPO-SCA
## Thiết lập

| | Giá trị dùng |
|---|---|
| Quỹ đạo | Starlink thật (TLE 06/12/2026); 40 LEO ứng viên ở độ cao 550 km, khoảng 21 khả dụng mỗi slot |
| Thời gian | 36 episode × 300 slot, Δt = 1 s; train 24 / validation 6 / test 6; trời quang / mưa / bão |
| HAPS | Độ cao 20 km; UPA 8×8 = 64 anten; 10 W; 2 GHz, 20 MHz |
| Kênh HAPS–UE | Suy hao không gian tự do, LOS; thêm Rician K = 5 cho vector kênh MU-MIMO |
| Kênh LEO–UE | Ku 12 GHz, 30 MHz; suy hao không gian tự do + khí quyển + mưa + mây; shadow fading = 0 dB |
| UE | 50 UE: 12 critical (w = 5, 20 Mbps), 11 important (w = 3, 13 Mbps), 27 normal (w = 1, 6.5 Mbps); tổng khoảng 540 Mbps |
| Backhaul | Mỗi slot chọn 1 LEO; FSO 15 MHz, khoảng 130 Mbps |
| UE nối thẳng LEO | Chỉ qua chính LEO đang làm backhaul |
| Sensing | 2 mục tiêu, chỉ HAPS đảm nhận, tối đa 7 W, được hoãn khi UE critical thiếu tốc độ |
| Ràng buộc | C1, C2, C3, C5, C6 (chia thời gian trên LEO), C7 |
| Reward | (1/U) Σ w_u Q_u − 2 × mức thiếu của UE critical − 0.1 H_BH − 0.1 H_UE |
| Thuật toán | AM-PPO (A → X, mask) + RZF + SCA; baseline PPO, DDPG, SAC |
| Huấn luyện | 120 vòng, 1 seed; γ = 0.98 |

## Kết quả trên tập test

| Phương pháp | Reward | QoE |
|---|---|---|
| Luật tốt nhất: chọn backhaul dung lượng lớn nhất, gán UE ưu tiên HAPS | **2.001** | 0.810 |
| AM-PPO-SCA, khởi tạo bằng bắt chước luật | 2.000 | 0.809 |
| PPO-SCA có mask (ablation) | 1.984 | 0.802 |
| AM-PPO-SCA, học từ đầu | 1.963 | 0.798 |
| AM-PPO-SCA không mask (ablation) | 1.878 | 0.782 |
| PPO-SCA, khởi tạo bằng bắt chước luật | 1.859 | 0.786 |


QoE bị mất chủ yếu do **nghẽn backhaul**. Luật đã chọn vệ tinh có dung lượng lớn nhất, và thứ tự ưu tiên của nó đẩy phần thiếu sang UE normal, nơi mất ít điểm nhất. Một policy học được không thể làm tốt hơn đáng kể.