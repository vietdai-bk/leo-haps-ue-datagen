# leo-haps-ue-datagen

Bộ sinh dữ liệu chuỗi thời gian (time-series) cho mạng tích hợp **vệ tinh LEO Starlink – HAPS – người dùng (UE)**.
Dữ liệu phục vụ nghiên cứu cấp phát tài nguyên (resource allocation, power allocation), lập lịch theo QoS
và handover trong mạng không gian – không trung – mặt đất (SAGIN).

> **Chỉ quỹ đạo vệ tinh là dữ liệu thật** (TLE/OMM của CelesTrak, tính bằng SGP4).
> Mọi thông số khác (vô tuyến, anten, QoS, chuyển động UE, ISAC) là **giả định mô phỏng**.
> Các giả định được liệt kê bên dưới và ghi vào `metadata.json` ở mỗi lần chạy.

## Repo sinh ra dữ liệu gì

Với mỗi bước thời gian (mặc định 1 s), repo tính:

| Nhóm | Nội dung |
|---|---|
| **Quỹ đạo vệ tinh** | vị trí, vận tốc (ECEF), khoảng cách, góc ngẩng, góc phương vị của từng vệ tinh Starlink so với HAPS và so với từng UE |
| **Người dùng (UE)** | quỹ đạo di chuyển theo **chuỗi Markov** (đứng yên / đi bộ / xe), nhãn **Critical / Normal** và hồ sơ QoS (độ trễ, tốc độ tối thiểu, độ tin cậy, mức ưu tiên) |
| **Kênh truyền** | SNR, độ lợi kênh, công suất nhiễu, băng thông, công suất phát tối đa và dung lượng của 3 loại liên kết: vệ tinh → HAPS (lưu **cả FSO lẫn RF**), vệ tinh → UE và HAPS → UE |
| **ISAC** | sensing **target** riêng (vật thể thụ động, có QoS: $P_d$ ≥ 0.9, sai số ≤ 1 m, chu kỳ 100 ms): SNR sensing, xác suất phát hiện, CRLB, và **dwell / duty** cần để đạt QoS. HAPS monostatic và vệ tinh → HAPS bistatic |
| **Remaining Service Time (RST)** | thời gian còn lại mà vệ tinh còn phục vụ được HAPS / từng UE, có đánh dấu trường hợp bị cắt ở cuối cửa sổ mô phỏng (censored) |
| **Khả dụng** | phân biệt *nhìn thấy về hình học* (góc ngẩng ≥ 0°) với *liên lạc được* (góc ngẩng ≥ 30°, SNR ≥ ngưỡng) |

Dữ liệu chứa đủ đầu vào để tự tính lại kết quả của một thuật toán cấp phát công suất / băng thông
(SNR ở công suất bất kỳ, SINR khi có nhiễu, tốc độ, ràng buộc QoS và backhaul). Xem mục 6 trong
[`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).

## Kịch bản mô phỏng: vị trí HAPS, UE và vệ tinh

```
             Vệ tinh Starlink (~350–560 km, ~8 100 vệ tinh thật)
                ✦        ✦            ✦         ✦
                  \      |  FSO / RF  |        /
                   \     | (backhaul) |       /    RF trực tiếp
                    \    v            v      /     (Sat -> UE)
                         ■  HAPS (20 km, đứng yên)
                        /|\
              RF (HAPS -> UE) + ISAC
                      /  |  \
        ── ● ── ▲ ── ■ ──┼── ● ── ▲ ──  mặt đất, hình tròn bán kính 10 km
              UE di chuyển theo chuỗi Markov
```

| Thành phần | Vị trí / cấu hình mặc định |
|---|---|
| **HAPS** | đứng yên tại **35.6762°N, 139.6503°E** (Tokyo), độ cao **20 km**. Đổi được qua `haps=dict(lat, lon, alt_m)` |
| **UE** | **50 UE** ở mặt đất (độ cao 0 m), phân bố đều trong **hình tròn bán kính 10 km** quanh điểm chiếu của HAPS. **20 % Critical**, 80 % Normal. Di chuyển theo chuỗi Markov 3 trạng thái (0, 1–2, 10–20 m/s); chạm biên thì phản xạ lại. Có seed để tái lập kết quả |
| **Vệ tinh** | toàn bộ chòm Starlink trong file `data/STARLINK_20250810.txt` (8 111 vệ tinh, epoch 2025-08-10; 8 110 vệ tinh qua kiểm tra). Phần lớn ở độ cao 540–560 km, một phần nhỏ ở lớp khoảng 350 km. Vệ tinh có epoch lệch quá 3 ngày, lỗi SGP4 hoặc không còn ở quỹ đạo LEO đều bị loại |
| **Thời gian** | bắt đầu **2025-08-10 06:00 UTC** (vài giờ sau epoch của TLE, nên sai số SGP4 nhỏ), kéo dài **1 giờ**, bước **1 s** |
| **Ngưỡng liên lạc** | góc ngẩng **≥ 30°** cho cả HAPS và UE |

Với cấu hình mặc định, tại mỗi giây có khoảng **25–46 vệ tinh** (trung bình khoảng 36) ở góc ngẩng ≥ 30° so với HAPS.
Khoảng cách vệ tinh–HAPS từ khoảng 300 km (vệ tinh lớp thấp gần thiên đỉnh) tới khoảng 1 000 km (góc ngẩng 30°). Mỗi lượt bay khả dụng kéo dài từ vài giây tới khoảng 4 phút.

## Chạy nhanh

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

# kiểm tra nhanh: 5 phút mô phỏng, 10 UE, vài giây
.venv/bin/python -m leo_haps_ue_datagen.build_dataset --quick --out output/quick

# kịch bản mặc định: 1 giờ, bước 1 s, 50 UE (khoảng 1 GB Parquet, ~1 phút)
.venv/bin/python -m leo_haps_ue_datagen.build_dataset --out output/run

# 1 ngày: tính theo khối 10 phút, RAM vẫn ~1.7 GB (khoảng 25 phút, ~27 GB Parquet)
.venv/bin/python -m leo_haps_ue_datagen.build_dataset --duration 86400 --out output/day

# chạy test
.venv/bin/python -m pytest tests
```

**Google Colab:** mở [`notebooks/run_on_colab.ipynb`](https://colab.research.google.com/github/vietdai-bk/leo-haps-ue-datagen/blob/main/notebooks/run_on_colab.ipynb) rồi chạy tất cả các ô.
Notebook cài thư viện, chạy test, sinh dữ liệu (bản nhanh và bản đầy đủ), xem nhanh dữ liệu, hiển thị hình động
(bầu trời nhìn từ HAPS, UE di chuyển, quỹ đạo 3D, timeline khả dụng), rồi lưu kết quả vào Drive hoặc tải về dạng zip.

Cần file **CSV** (mở bằng Excel) thay vì Parquet? Dùng [`notebooks/run_on_colab_csv.ipynb`](notebooks/run_on_colab_csv.ipynb). Notebook này giống hệt bản trên, chỉ khác định dạng lưu. CSV nặng hơn khoảng 3.7 lần: bản mặc định khoảng 4.3 GB, so với 1.2 GB của Parquet.

**Tham số dòng lệnh:**

| Tham số | Ý nghĩa |
|---|---|
| `--orbit` | file TLE (`.txt`) hoặc OMM (`.json`) |
| `--start` | thời điểm bắt đầu, UTC, ISO 8601 |
| `--duration` | thời lượng [s] |
| `--n-ue` | số UE |
| `--n-target` | số sensing target (mặc định 10) |
| `--seed` | seed ngẫu nhiên |
| `--qos` | `default` hoặc `high`. Preset `high` là tải cao: tổng nhu cầu (khoảng 1.1 Gbps với 50 UE) bằng khoảng 73 % dung lượng truy nhập của HAPS. Chỉ `min_rate_bps` thay đổi: critical 10 Mbps, normal 25 Mbps |
| `--no-xgain` | không sinh bảng nhiễu `haps_ue_xgain` |
| `--episodes` | N > 1: sinh N episode vào `OUT/ep_000`, …; episode i dùng seed + i và bắt đầu muộn hơn i × duration. Giữ N × duration trong khoảng 3 ngày tính từ epoch TLE |
| `--fmt` | `parquet` hoặc `csv` |
| `--chunk` | số giây mỗi khối (mặc định 600; `0` = không chia) |
| `--out` | thư mục kết quả |
| `--quick` | chạy bản kiểm tra nhanh |

Lệnh trả về mã thoát 1 nếu có kiểm tra validation không đạt.

**Dùng quỹ đạo mới hơn:** tải snapshot OMM rồi truyền vào `--orbit`. Chọn `--start` cách epoch không quá 3 ngày.
CelesTrak chỉ cập nhật dữ liệu 2 giờ một lần và từ chối tải lặp lại trong khoảng đó.

```bash
curl -o data/starlink_$(date -u +%Y%m%dT%H%M%SZ).json \
  "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=JSON"
```

## Dữ liệu đầu ra

| File | Mỗi dòng là | Nội dung chính |
|---|---|---|
| `sat_haps.parquet` | (vệ tinh, t), góc ngẩng nhìn từ HAPS ≥ 20° | vị trí và vận tốc vệ tinh, vị trí HAPS, khoảng cách, góc ngẩng / phương vị, `geometric_visible`, `available`, RST, backhaul **FSO** (`fso_capacity_bps`, `fso_mean_snr_dB`, `fso_gamma_max_dB`) và **RF** (`rf_snr_dB`, `rf_capacity_bps`, `rf_channel_gain`, `rf_noise_power_dBm`, `rf_bandwidth_hz`, `rf_p_max_dBm`) |
| `sat_ue.parquet` | (vệ tinh, UE, t), góc ngẩng nhìn từ UE ≥ 20° | khoảng cách, góc ngẩng, `snr_sat_ue_dB`, `channel_gain`, `noise_power_dBm`, `bandwidth_hz`, `p_max_dBm`, `capacity_bps`, `available`, RST |
| `haps_ue.parquet` | (UE, t) | khoảng cách, góc ngẩng, `snr_haps_ue_dB`, các đầu vào cho power allocation, `capacity_bps` |
| `ue.parquet` | (UE, t) | quỹ đạo (ENU và lat/lon), vận tốc, trạng thái di chuyển, `user_type`, QoS |
| `target.parquet` | (target, t) | quỹ đạo sensing target, `rcs_m2`, QoS sensing (`pd_min`, `range_err_max_m`, `revisit_s`, `priority`) |
| `haps_target.parquet` | (target, t) | ISAC monostatic: `isac_snr_dB`, `isac_pd`, `isac_range_crlb_m`, `dwell_req_s`, `duty`, `sensing_feasible` |
| `sat_target.parquet` | (vệ tinh, target, t), góc ngẩng nhìn từ target ≥ 20° | ISAC bistatic, cùng các cột như trên |
| `haps_ue_xgain.parquet` | (t, UE nhận, beam nhắm UE j) | độ lợi nhiễu giữa các beam HAPS (mẫu anten 3GPP TR 38.811), để tính SINR và cấp phát công suất |
| `metadata.json` | – | cấu hình, seed, file quỹ đạo và SHA-256, vệ tinh bị loại, preset, đơn vị, giả định, kết quả validation |
| `validation.png` | – | số vệ tinh khả dụng, khoảng cách vệ tinh–HAPS, SNR, RST, quỹ đạo UE, phân bố SNR theo loại UE |

- Nối các bảng theo `t_idx` / `timestamp`, `sat_id` (số NORAD) và `ue_id`.
- **Mô tả chi tiết từng cột, công thức (LaTeX) và cách suy ra các đại lượng không lưu sẵn**: [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).
- Đơn vị: m, m/s, độ, dB, dBm, bit/s, Hz, s. Thời gian theo UTC.
- Giá trị thiếu là **NaN, không bao giờ là 0**:
  - RST là NaN khi không phục vụ hoặc khi bị censored;
  - các cột FSO là NaN khi góc ngẩng dưới ngưỡng.
- `rst_status`:
  - `0`: không phục vụ;
  - `1`: đang phục vụ, `rst_*_s` chính xác tới 1 bước thời gian;
  - `2`: censored, vẫn phục vụ ở cuối cửa sổ; `rst_lb_s` là cận dưới.
- Các cột SNR tính ở `p_max_dBm`, là **tổng** công suất của nút phát; tức là cận trên khi một UE dùng hết. Với công suất p bất kỳ: SNR = p · `channel_gain` / nhiễu.
- Kế hoạch tần số (giả định): beam HAPS và beam vệ tinh trực tiếp dùng chung kênh S-band. SINR tính theo mục 6 của [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).
- Cả hai bảng vệ tinh chỉ lưu dòng có góc ngẩng ≥ 20° (`row_min_elev_deg`). Dải này đầy đủ, không thiếu
  vệ tinh nào (đã đối chiếu với skyfield). Ngưỡng khả dụng là 30°.

**Chạy dài với RAM hạn chế.** Trục thời gian được chia thành các khối `chunk_s` (mặc định 600 s). Mỗi khối được tính,
kiểm tra rồi ghi nối tiếp vào file, nên RAM chỉ phụ thuộc kích thước khối, không phụ thuộc tổng thời lượng
(50 UE: khoảng 1.7 GB với khối 10 phút, khoảng 4.4 GB với khối 30 phút). Mỗi khối được tính thêm một đoạn nhìn trước
`lookahead_s` (mặc định 600 s, dài hơn lượt bay dài nhất khoảng 4 phút) để RST không bị cắt sai ở ranh giới khối.
Nếu đoạn nhìn trước không đủ, chương trình báo lỗi chứ không ghi dữ liệu sai. Kết quả chia khối **giống hệt từng dòng**
với chạy một lần (có test kiểm tra). Khi chạy nhiều khối, `validation.png` chỉ vẽ khối đầu tiên.
Dung lượng tăng theo thời lượng × số UE: khoảng 1.1 GB Parquet (hoặc ~4 GB CSV) cho mỗi giờ × 50 UE.

## Cấu trúc code

| Module | Nội dung |
|---|---|
| `orbit.py` | đọc và kiểm tra TLE/OMM (tuổi epoch, lỗi SGP4, độ cao LEO, trùng ID); SGP4 → TEME → ECEF qua GMST (Vallado et al. 2006); vận tốc ECEF; tìm lượt bay theo hai bước (lọc thô rồi tính mịn) |
| `visibility.py` | đọc TLE, GMST, và định dạng visibility cũ `(name, elev, vt, slant, cfso, ENU)` của project gốc |
| `haps_ue.py` | HAPS; chuyển động Markov của UE, hướng đi random walk, phản xạ ở biên; hồ sơ QoS Critical / Normal |
| `rf_link.py` | link budget, FSPL, suy hao khí quyển (cosecant), xác suất LoS Al-Hourani (HAPS–UE), shadowing, fading Rician, SINR, dung lượng Shannon |
| `fso_sat_haps.py` | FSO vệ tinh → HAPS: suy hao tầng bình lưu Beer–Lambert, mô hình sai lệch hướng (Le et al., IEEE TAES 2023), dung lượng ergodic tính bằng phép đổi biến chính xác (không NaN), SNR trung bình |
| `isac.py` | phương trình radar: HAPS monostatic (R⁴) và vệ tinh → HAPS bistatic (Rt²Rr²); P_d Swerling 1 / Albersheim; CRLB khoảng cách; QoS sensing → dwell / duty |
| `rst.py` | RST có xử lý censored; phân biệt nhìn thấy và khả dụng; hỗ trợ UE di chuyển |
| `build_dataset.py` | ghép dữ liệu, validation, biểu đồ, dòng lệnh |
| `viz.py` | hình động bầu trời nhìn từ HAPS, UE di chuyển, quỹ đạo 3D (plotly), timeline khả dụng. `greedy_selection` là một chính sách chọn vệ tinh **chỉ để minh họa** |
| `v3/` | bộ sinh **episode cho DRL / SCA** (xem mục dưới) |

## v3: episode cho DRL / SCA (`leo_haps_ue_datagen/v3/`)

Mỗi đại lượng là một module riêng `v3/parameters/<kind>/<name>.py` (225 module: `config`, `data`, `runtime`),
khai báo trong `v3/parameter_registry.json` (ký hiệu, đơn vị, shape, công thức, phụ thuộc). `v3/context.py` tính
lười theo đồ thị phụ thuộc với seed ổn định. So với bảng dữ liệu ở trên, v3 thêm: beamforming UPA 16×16 (CSI phức),
3 lớp UE (critical / important / normal) có trọng số QoE, thời tiết clear / rain / storm, sensing chiếm công suất HAPS,
và reward = QoE − λ_D·thiếu hụt − λ_H·handover. Mô hình FSO, RST và chuyển động UE dùng lại code của repo này.

```bash
# quỹ đạo tổng hợp (mặc định); profile: research_ku | repo_2ghz | datagen_sband (giả định radio/UE của v2, xem config.py)
python -m leo_haps_ue_datagen.v3.build --profile research_ku --out output/v3 --split train=30,validation=5,test=5
# quỹ đạo Starlink thật: mỗi episode một cửa sổ thời gian liên tiếp, chọn S vệ tinh nhìn thấy HAPS lâu nhất
python -m leo_haps_ue_datagen.v3.build --tle data/STARLINK_20250810.txt --start 2025-08-10T06:00:00 --out output/v3_tle
# một tham số
python leo_haps_ue_datagen/v3/parameters/data/bh_capacity_bps.py --profile repo_2ghz --scenario rain
# kiểm tra code khớp registry (+ nhiễu loạn từng field config)
python leo_haps_ue_datagen/v3/audit_parameters.py --dynamic
```

Đầu ra mỗi episode: `<tham số data>.npy`, `config_values/`, `runtime_demo/`, `config.json`, `metadata.json`,
`validation_report.json`; gốc có `manifest.json`. Đọc lại bằng `v3.dataset_loader.Episode(path).slot(t)`.
Trên Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vietdai-bk/leo-haps-ue-datagen/blob/main/notebooks/run_v3_on_colab.ipynb) [`notebooks/run_v3_on_colab.ipynb`](notebooks/run_v3_on_colab.ipynb): lấy code, kiểm tra, sinh data (mặc định profile `datagen_sband`, quỹ đạo TLE, 100 episode ≈ 4.5 GB), có thể ghi thẳng lên Google Drive.
**`runtime_demo/` là heuristic MRT (chọn LEO backhaul mạnh nhất, ưu tiên HAPS, chia đều công suất), không phải nhãn.**
Hành động A/X/W phải do actor hoặc SCA sinh ra; `mask_a` / `mask_x` cho biết hành động hợp lệ.

## Giả định chính (mặc định)

| Hạng mục | Giá trị | Nguồn / ghi chú |
|---|---|---|
| HAPS–UE | 2 GHz, **20 MHz**, 40 dBm, anten mảng HAPS 30 dBi, NF 5.82 dB → N = −95.2 dBm | 20 MHz: kênh LTE/NR thường dùng cho HAPS làm trạm gốc IMT (HIBS, WRC-23) ở băng dưới 2.7 GHz; báo cáo gốc dùng 600 MHz, không thực tế ở 2 GHz. 30 dBi tương ứng mảng khoảng 256 phần tử |
| Vệ tinh–UE | 2 GHz, 30 MHz, EIRP 78.77 dBm (30 dBi), UE 0 dBi, NF 7 dB | 3GPP TR 38.821 LEO-600 S-band; **cần đối chiếu lại với TR** |
| Vệ tinh–HAPS (RF) | 20 GHz, 400 MHz, EIRP 60 dBm (P_tx 21.5 dBm, 38.5 dBi), HAPS thu 40 dBi, NF 2 dB → 1.1–2.2 Gbps | phía vệ tinh theo 3GPP TR 38.821 LEO-600 Ka (**cần đối chiếu lại với TR**); phía HAPS là giả định |
| Vệ tinh–HAPS (FSO) | λ = 1550 nm, θ_div = 20 µrad, P_t = 15 dBm, B = 1550 MHz, D_r = 8 cm, α = 0.02 /km, H_st = 28 km | σ_Rd = 1 m và hệ số đáp ứng 0.9 A/W **chưa rõ nguồn** |
| ISAC | 10 target, RCS 1 m², dwell tham chiếu N_p = 64 × T_p = 10 µs, P_fa = 10⁻⁶. QoS: P_d ≥ 0.9, CRLB ≤ 1 m, chu kỳ 100 ms (SNR yêu cầu 21.14 dB). Khả thi khi duty ≤ 1 | giả định; chưa tính clutter mặt đất. Bistatic không khả thi với RCS 1 m² |
| Chuyển động UE | tốc độ 0 / 1–2 / 10–20 m/s; ma trận chuyển trạng thái `haps_ue.DEFAULT_P` | cho bước 1 s |
| QoS | Critical: 10 ms, 1 Mbps, 99.999 %, ưu tiên 1. Normal: 100 ms, 5 Mbps, 99 %, ưu tiên 5. Preset `high`: 10 / 25 Mbps | tham khảo 3GPP TS 22.261 / 23.501; preset `high` là giả định |
| Nhiễu | HAPS đa beam, tái dùng tần số toàn phần, mẫu Bessel 30 dBi, sàn búp phụ −30 dB; vệ tinh dùng chung kênh | giả định |