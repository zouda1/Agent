# =============================================================
# 文件处理工具（file_handler.py）
#
# 作用：读取 data/ 目录下的"外部数据"文件（目前是 csv），
#      供 generate_external_data 工具调用，模拟企业里查业务数据。
# =============================================================
import csv

from utils.path_tool import resolve_path


def read_csv_records(relative_path: str) -> list[dict]:
    """读 csv 文件 -> [ {列名: 值, ...}, ... ]

    语法：with open(...) as f: 离开缩进块自动关闭文件
    语法：encoding="utf-8-sig" 兼容 Excel 导出时带 BOM 的 utf-8（防止第一列列名多出怪字符）
    语法：newline="" 是 csv 模块的固定要求，避免行尾换行被处理两次
    """
    file_path = resolve_path(relative_path)
    if not file_path.exists():
        return []

    with file_path.open("r", encoding="utf-8-sig", newline="") as f:
        # 语法：csv.DictReader 把每一行按表头变成字典，取数用 列名 而不是下标
        return [dict(row) for row in csv.DictReader(f)]


def read_text_file(relative_path: str) -> str:
    """读纯文本文件 -> 字符串（文件不存在返回空字符串）"""
    file_path = resolve_path(relative_path)
    if not file_path.exists():
        return ""
    return file_path.read_text(encoding="utf-8")
