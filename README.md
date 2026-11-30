# PixVerse Clean

App Android (Kotlin) xoá watermark **PixVerse.ai** khỏi video bằng **MI-GAN** (AI, chạy GPU/NPU qua NNAPI, tự dự phòng CPU) hoặc thuật toán cổ điển (OpenCV).

## Cách hoạt động
1. **Mặt nạ**: watermark của PixVerse là animation (chữ → bay lên/lật → logo → trượt → chữ) nằm ở dải góc trên phải
   (52% chiều rộng bên phải, 14% chiều cao phía trên). `WatermarkDetector` tìm vật thể trắng xám, ít bão hoà, sáng hơn
   nền cục bộ; lõi sáng + viền mờ dính lõi, lấp lỗ, nở vài pixel. Mặt nạ mọi khung được gộp ±1 khung để chống chớp.
2. **Xoá**:
   - *MI-GAN (mặc định)*: model tải từ Hugging Face khi bấm chế độ (MI-GAN, DeepFill v2, LaMa INT4/INT8), lưu trong bộ nhớ app, chạy bằng ONNX Runtime. Cắt cửa sổ ngữ cảnh quanh mặt nạ,
     đưa về 512×512, model lấp vùng mặt nạ, rồi trộn ngược vào khung (mép mềm + grain). Lần đầu app đo tốc độ NNAPI (GPU/NPU) và XNNPACK (CPU)
     rồi chọn cái nhanh hơn; tên backend hiện trên thanh tiến trình. Lỗi model -> tự dùng Telea.
   - *Nhanh*: Telea inpainting trên vùng nhỏ + thêm lại grain theo nhiễu của nền xung quanh.
   - *Clone*: lấp từng mảnh 9×9 bằng mảnh nền thật giống nhất (exemplar-based), giữ chi tiết; chậm hơn.
   - *Chỉ xuất mặt nạ*: xuất video trắng/đen để kiểm tra mặt nạ.
3. Giải mã/mã hoá bằng MediaCodec (H.264), âm thanh được copy nguyên. Kết quả lưu vào `Movies/PixVerseClean/`.

## Chạy ngầm
Hàng đợi chạy trong foreground service (`CleanService`) + wake lock; nút "Cho phép chạy ngầm" xin tắt tối ưu pin để hệ thống không giết/giảm tốc khi tắt màn hình.

## Build
Đẩy lên GitHub nhánh `main`, workflow `.github/workflows/build.yml` sẽ build APK debug (tải ở tab Actions → Artifacts).
Có thể mở bằng Android Studio / AndroidIDE (cần Gradle 8.9+, JDK 17).

## Thư mục
- `samples/mask_sample.mp4`: mặt nạ tạo từ video mẫu 15 giây; `samples/before_after_brightened.png`: so sánh trước/sau (đã tăng sáng).
- `tools/reference_mask.py`: bản Python của bộ dò mặt nạ để chỉnh thông số (`python3 reference_mask.py in.mp4 mask.mp4`).

## Chỉnh thông số
Trong `WatermarkDetector.kt`: `BAND_X`/`BAND_H` (dải tìm), ngưỡng `26` (lõi) và `8` (viền mờ). Watermark ở vị trí khác thì đổi dải.
