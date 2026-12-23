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
| `test_images/` | 15 ảnh test đi kèm app, ảnh sạch và nhãn |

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
uv run python evaluate_tape.py        # PSNR và mAP của bản TFLite
uv run python export_tflite.py --checkpoint checkpoints/tape_best.pt
```

`export_tflite.py` ghi vào `tape_pytorch/exported_models`. Chép các file đó vào
`android_app/app/src/main/assets/models` để đưa vào app. `evaluate_tape.py` cũng đọc mô hình từ `exported_models`,
nên cần chạy lệnh xuất trước.

## Trạng thái mô hình

Mô hình đang nằm trong app được huấn luyện bằng ảnh COCO128 làm hỏng **bằng mô phỏng**. Trên 15 ảnh test mô phỏng, PSNR
trung bình tăng từ 19,94 lên 29,57 dB. Trên ảnh thật nó yếu hơn nhiều, gần như không có tác dụng với vân moiré và giọt nước:

| Tập test thật | Số ảnh | PSNR trước | PSNR sau |
|---|---|---|---|
| SIDD | 1280 | 23,66 | 27,51 |
| Rain100L | 100 | 25,52 | 28,50 |
| Rain100H | 100 | 12,13 | 17,09 |
| Raindrop (test_a) | 58 | 23,81 | 23,97 |
| TIP2018 | 200 | 19,45 | 19,43 |

Bản huấn luyện trên dữ liệu thật (`train_real.py`) đang được thực hiện.

### Dữ liệu để huấn luyện trên ảnh thật

Dữ liệu không nằm trong repo. Tải về `tape_pytorch/datasets/real_raw/` theo đúng tên thư mục, giải nén `testData.rar` vào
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

YOLOv8 của Ultralytics dùng giấy phép AGPL-3.0. Ảnh test lấy từ COCO. Mỗi bộ dữ liệu có điều khoản riêng của tác giả.
