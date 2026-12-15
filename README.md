# Anime N3 Agent

Ứng dụng hỏi đáp ngữ pháp tiếng Nhật N3.

## Cài đặt

Yêu cầu Python 3.14 và `uv`.

```bash
uv sync
```

Tạo file `.env` ở thư mục gốc và thêm khóa API cần thiết:

```env
GROQ_API_KEY=your_key
```

## Dữ liệu

Đặt dữ liệu ngữ pháp vào thư mục `documents/`. Thư mục này không được đưa lên GitHub.

File Markdown cần có tên:

```text
documents/JLPT_N3_Ngu_Phap_Tieng_Viet_RAG_Hoan_Thien 1.md
```

## Tạo dữ liệu tìm kiếm

```bash
uv run python -m anime_n3_agent.indexing
```

Dữ liệu tạo ra được lưu trong `storage/chroma/` và không được đưa lên GitHub.

## Chạy thử

```bash
uv run python main.py
```
