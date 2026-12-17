import json
import os
import ast
import pandas as pd


def safe_str(v):
    if pd.isna(v):
        return ""
    return str(v).strip()


def parse_json_or_ast(value):
    """尝试用 json.loads 解析字符串，失败后用 ast.literal_eval，都失败则抛异常。
    Args:
        value: 待解析的字符串（如果是非空字符串才尝试解析）
    Returns:
        解析后的 Python 对象；如果输入为空或 None 则返回 None
    Raises:
        ValueError: 两种解析方式都失败时抛出
    """
    if value and not isinstance(value, str):
        raise ValueError(f"非字符串!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    try:
        if not value or not value.strip():
            return None
        return json.loads(value)
    except Exception:
        try:
            return ast.literal_eval(value)
        except Exception as e:
            raise ValueError(f"解析失败: {e}")


# 辅助函数：递归地对 JSON 数据中所有 string 类型做 strip()
def strip_strings(obj):
    """
    递归地对 JSON 数据中所有 string 类型做 strip()
    """
    if isinstance(obj, str):
        return obj.strip()
    elif isinstance(obj, list):
        return [strip_strings(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: strip_strings(v) for k, v in obj.items()}
    else:
        return obj


# 辅助函数：对 DataFrame 中所有 string / object 类型的值做 strip()
def strip_df_strings(df: pd.DataFrame) -> pd.DataFrame:
    """
    对 DataFrame 中所有 string / object 类型的值做 strip()
    """
    df = df.copy()  # 创建副本以避免 SettingWithCopyWarning
    for col in df.columns:
        if df[col].dtype == "object":
            # 使用 .apply() 结合 lambda 函数处理，确保只对字符串类型进行 strip()
            df[col] = df[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )
    return df
