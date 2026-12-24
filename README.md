# Khôi phục ảnh bằng TAPE và đánh giá bằng YOLO trên Android

App Android khôi phục ảnh bị suy thoái (nhiễu, mưa nhẹ, mưa nặng, giọt nước, vân moiré), rồi đo xem YOLOv8 nhận
diện tốt hơn hay không. Mọi thứ chạy ngay trên điện thoại, không cần Internet.

Mô hình dựa trên ý tưởng của bài báo [TAPE: Task-Agnostic Prior Embedding for Image Restoration](https://arxiv.org/abs/2203.06074)
(ECCV 2022). Đây là bản rút gọn tự cài đặt, không phải mã nguồn của tác giả.

## Dùng thử

Tải file APK ở mục **Releases**, cài lên máy Android 10 trở lên. Cách dùng từng tab xem trong
[HUONG_DAN_SU_DUNG.txt](HUONG_DAN_SU_DUNG.txt).

App có 3 phần:

- **Khôi phục:** chia ảnh thành các mảnh 256×256, khôi phục từng mảnh rồi ghép lại đúng kích thước ban đầu.
- **Đánh giá YOLO:** đo mAP phát hiện đối tượng và mAP phân vùng, trước và sau khi khôi phục.
- **Tốc độ:** đo ba trường hợp chạy hoàn toàn trên GPU, một phần trên GPU, hoàn toàn trên CPU (khởi động 5 lần, đo 50 lần).

## Thư mục

| Thư mục | Nội dung |
|---|---|
| `android_app/` | Mã nguồn app (Kotlin, TensorFlow Lite), kèm các file `.tflite` trong `app/src/main/assets/models` |
| `tape_pytorch/` | Mô hình PyTorch, huấn luyện, xuất TFLite, đánh giá |
| `test_images/` | 25 ảnh test đi kèm app (5 ảnh mỗi loại), ảnh sạch và nhãn |

## Build app

Mở `android_app` bằng Android Studio rồi bấm Run, hoặc:

```
cd android_app
./gradlew assembleDebug
```

## Chạy phần Python

Cần [uv](https://docs.astral.sh/uv/) và GPU NVIDIA để huấn luyện.

```
cd tape_pytorch
uv sync
uv run python export_tflite.py        # checkpoints/real/best.pt -> TFLite
uv run python evaluate_tape.py        # PSNR và mAP trên 25 ảnh của app
```

`export_tflite.py` ghi vào `tape_pytorch/exported_models`. Chép các file đó vào
`android_app/app/src/main/assets/models` để đưa vào app. `evaluate_tape.py` cũng đọc mô hình từ `exported_models`,
nên cần chạy lệnh xuất trước.

## Kết quả

PSNR và SSIM trên tập test của từng bộ dữ liệu thật, đo bằng `evaluate_real.py`:

| Loại | Tập test | Số ảnh | PSNR trước | PSNR sau | SSIM trước | SSIM sau |
|---|---|---|---|---|---|---|
| Nhiễu | SIDD | 1280 | 23,66 | **36,44** | 0,333 | **0,872** |
| Mưa nhẹ | Rain100L | 100 | 25,52 | **33,54** | 0,825 | **0,957** |
| Mưa nặng | Rain100H | 100 | 12,13 | **26,37** | 0,349 | **0,822** |
| Giọt nước | Raindrop (test_a) | 58 | 23,81 | **28,72** | 0,845 | **0,891** |
| Vân moiré | TIP2018 (256×256) | 200 | 19,45 | **24,48** | 0,707 | **0,800** |

mAP của YOLOv8n đo ngay trong app, trên 25 ảnh đi kèm:

| | Trước | Sau | Ảnh sạch |
|---|---|---|---|
| Box mAP@0.5 | 0,525 | **0,651** | 0,809 |
| Box mAP@0.5:0.95 | 0,422 | **0,532** | 0,670 |
| Mask mAP@0.5 | 0,511 | **0,677** | 0,757 |
| Mask mAP@0.5:0.95 | 0,342 | **0,446** | 0,556 |

Thời gian xử lý một mảnh 256×256 trên Samsung SM-A566B (Galaxy A56 5G), Android 17, app 1.2.1 (khởi động 5 lần, trung bình 50 lần, FP32):

| Nơi chạy | Trung bình | So với CPU | Phép tính trên GPU |
|---|---|---|---|
| Hoàn toàn trên GPU | **62,6 ms** | nhanh 7,3 lần | 353/353 |
| Một phần trên GPU | 226,8 ms | nhanh 2,0 lần | 42/399 |
| Hoàn toàn trên CPU | 459,0 ms | | 0/353 |

Thời gian nạp mô hình trên cùng điện thoại. Bản 1.2.1 lưu mô hình đã biên dịch cho GPU vào máy, nên chỉ lần đầu của mỗi chế độ sau khi cài hoặc cập nhật phải chờ lâu:

| Nơi chạy | Bản 1.2.0 | Bản 1.2.1 |
|---|---|---|
| Hoàn toàn trên GPU | 10,7 giây | **0,2 giây** (đọc lại bản đã biên dịch) |
| Một phần trên GPU | 16,4 giây | 8,5 giây (lần đầu, còn phải biên dịch) |
| Hoàn toàn trên CPU | 9 ms | 9 ms |

Cần biết khi đọc các số này:

- Nhãn tính mAP là kết quả của YOLOv8x-seg trên ảnh sạch, không phải do người gán, vì các bộ dữ liệu này không có nhãn vật thể.
- Mỗi loại chỉ có 5 ảnh trong app nên mAP của từng loại dao động mạnh.
- Vân moiré là loại yếu nhất, nhiều ảnh vẫn còn vân sau khi khôi phục.
- Tốc độ mới được đo trên một điện thoại. Chạy hoàn toàn trên GPU cần máy có OpenCL.

Các điểm khác bài báo được liệt kê ở mục 4 của [HUONG_DAN_SU_DUNG.txt](HUONG_DAN_SU_DUNG.txt).

## Huấn luyện lại

Dữ liệu không nằm trong repo. Cần khoảng 50 GB ổ đĩa và khoảng 2 giờ trên GPU laptop 8 GB. Tải về `tape_pytorch/datasets/real_raw/` theo đúng tên thư mục, giải nén `testData.rar` vào
`tip2018/extracted`, rồi chạy `python -m data.prepare_real` và `python -u train_real.py`.

| Thư mục | File | Nguồn |
|---|---|---|
| `sidd/` | `SIDD_Medium_Srgb.zip` | [cdtrejo/sidd-medium-lmdb](https://huggingface.co/datasets/cdtrejo/sidd-medium-lmdb) |
| `sidd_val/input/`, `sidd_val/gt/` | `data.mdb` trong `val/input_crops.lmdb` và `val/gt_crops.lmdb` | cùng nguồn trên |
| `raindrop/` | `train.zip`, `test_a.zip` | [rui1996/DeRaindrop](https://github.com/rui1996/DeRaindrop) |
| `tip2018/` | `testData.rar` | [zxbsmk/TIP-2018](https://huggingface.co/datasets/zxbsmk/TIP-2018) |
| `rain_heavy/` | `DeRain-H.zip` | [binwindow/DeRain-H](https://huggingface.co/datasets/binwindow/DeRain-H) |
| `rain_light_train/` | `RainTrainL.zip` | thư mục Drive trong [PromptIR](https://github.com/va1shn9v/PromptIR/blob/main/INSTALL.md) |
| `rain_light_test/` | `input/`, `target/` của Rain100L | [dronefreak/Rain13K](https://huggingface.co/datasets/dronefreak/Rain13K) |

Bài báo dùng Rain200L và Rain200H. Trang tải gốc của hai bộ này không còn, nên ở đây thay bằng Rain100L và Rain100H của cùng tác giả.

## Giấy phép của thành phần bên ngoài

YOLOv8 của Ultralytics dùng giấy phép AGPL-3.0. Ảnh test lấy từ các bộ SIDD, Rain100L, Rain100H, Raindrop và TIP2018, mỗi bộ có điều khoản riêng của tác giả.
