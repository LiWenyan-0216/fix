import pandas as pd


def safe_str(v):
    if pd.isna(v):
        return ""
    return str(v).strip()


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
    df = df.copy()  # 创建副本以避免SettingWithCopyWarning
    for col in df.columns:
        if df[col].dtype == "object":
            # 使用 .apply() 结合 lambda 函数处理，确保只对字符串类型进行 strip()
            df[col] = df[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )
    return df


def split_excel_train_test(excel_path: str, train_output_path: str, test_output_path: str, test_ratio: float = 0.2,
                           random_state: int = 42):
    """
    使用 pandas 随机拆分 Excel 为训练集和测试集（不依赖 sklearn）
    """
    # 读取 Excel
    df = pd.read_excel(excel_path)
    # 随机打乱
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    # 计算切分点
    split_idx = int(len(df) * (1 - test_ratio))
    # 切分
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    # 保存
    train_df.to_excel(train_output_path, index=False)
    test_df.to_excel(test_output_path, index=False)
    return train_df, test_df


def clean_user_column(input_path, output_path):
    # 读取Excel
    df = pd.read_excel(input_path)
    df = strip_df_strings(df)
    # 清洗 user 列
    df["user"] = (
        df["user"]
        .astype(str)
        .str.replace(" 回复：", "回复：", regex=False)
        .str.replace(" 用户：", "用户：", regex=False)
    )
    # 保存新的Excel
    df.to_excel(output_path, index=False)
    print("清洗完成，文件保存到：", output_path)