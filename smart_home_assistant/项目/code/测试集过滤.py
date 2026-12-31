"""
过滤测试集：去除 user 字段出现在训练集中的数据，仅保留训练集中没有的 user。

输入：
  - 训练集：data/20260806/mgr数据转换训练集格式/训练集合并-2600806-训练集V3.xlsx (sheet: 训练集V3)
  - 测试集：data/20260806/mgr_测试集/测试集3_mgr_260807_converted.xlsx (sheet: Sheet1)

输出：
  - data/20260806/mgr_测试集/测试集3_mgr_260807_converted_filtered.xlsx
"""
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "data/20260806/mgr数据转换训练集格式/训练集合并-2600806-训练集V3.xlsx")
TEST_PATH = os.path.join(BASE_DIR, "data/20260806/mgr_测试集/测试集3_mgr_260807_converted.xlsx")
OUTPUT_PATH = os.path.join(BASE_DIR, "data/20260806/mgr_测试集/测试集3_mgr_260807_converted_filtered.xlsx")


def main():
    # 读取训练集 user 集合
    train_df = pd.read_excel(TRAIN_PATH, sheet_name="训练集V3")
    train_users = set(train_df["user"].dropna().astype(str).tolist())
    print(f"训练集 user 数量（去重）: {len(train_users)}")

    # 读取测试集
    test_df = pd.read_excel(TEST_PATH, sheet_name="Sheet1")
    print(f"测试集原始行数: {len(test_df)}")

    # 过滤：保留 user 不在训练集中的行
    mask = ~test_df["user"].astype(str).isin(train_users)
    filtered_df = test_df[mask].reset_index(drop=True)
    print(f"过滤后保留行数: {len(filtered_df)}")
    print(f"被过滤掉的行数: {len(test_df) - len(filtered_df)}")

    # 写出
    filtered_df.to_excel(OUTPUT_PATH, index=False, sheet_name="Sheet1")
    print(f"已写入: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
