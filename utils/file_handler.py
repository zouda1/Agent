# 文件处理工具（file_handler.py）：读 data/ 下的外部数据（csv / 文本）
import csv

from utils.path_tool import resolve_path


def read_csv_records(relative_path: str) -> list[dict]:
    """读 csv 文件 -> [ {列名: 值, ...}, ... ]

    """
    file_path = resolve_path(relative_path)
    if not file_path.exists():
        return []

    with file_path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def read_text_file(relative_path: str) -> str:
    """读纯文本文件 -> 字符串（文件不存在返回空字符串）"""
    file_path = resolve_path(relative_path)
    if not file_path.exists():
        return ""
    return file_path.read_text(encoding="utf-8")
