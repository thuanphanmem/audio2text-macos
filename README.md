# Audio2Text macOS

App desktop Tkinter để chạy `mlx-whisper` trên macOS.

## Tính năng

- Chọn nhiều file audio để chạy theo lô
- Theo dõi tiến trình từng file và toàn bộ hàng đợi
- Xem transcript đổ dần trong lúc xử lý
- Ghi transcript `.txt` ra thư mục output
- Chọn model và thời lượng chunk ngay trong giao diện

## Cài đặt

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Chạy app

```bash
python3 app.py
```

Hoặc:

```bash
./run_app.command
```

## Cấu hình

- Mặc định app dùng `python3` hiện có trong máy
- Có thể chọn Python MLX riêng trong phần `Hiện cấu hình nâng cao`
- Cache model mặc định nằm ở `.cache/hf` trong thư mục dự án
- Có thể override bằng biến môi trường:

```bash
export MLX_WHISPER_PYTHON=/duong/dan/toi/python
export MLX_WHISPER_CACHE_DIR=/duong/dan/toi/cache
```

## File không đưa lên git

Repo đã bỏ qua:

- `outputs/`
- `settings.json`
- `__pycache__/`
- `.venv/`
