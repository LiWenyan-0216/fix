"""
分割数据集脚本：把指定 sheet 按「类别」列分层，各分割为训练集和测试集，输出一个 Excel（每个 sheet 生成 _train/_test 两个）。
"""
import pandas as pd


def split_dataset(
    excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/分割训练测试集/训练集V7-260825.xlsx",
    output_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/分割训练测试集/训练集V7-260825_split.xlsx",
    sheet_names=None,
    test_ratio=0.5,
    cat_col="类别",
    seed=42,
):
    """
    作用：把指定 sheet 按「类别」列分层，每个类别组内按比例分割为训练集和测试集，
          输出一个 Excel（每个 sheet 生成 _train/_test 两个）。

    参数：
        excel_path: 输入 Excel 文件路径
        output_path: 输出 Excel 文件路径
        sheet_names: 要分割的 sheet 名列表，默认 ["功能不存在", "设备不存在", "模糊Query"]
        test_ratio: 测试集比例（0~1），默认 0.5（1:1 分割）
        cat_col: 类别列名（可设置），默认 "类别"
        seed: 随机种子，默认 42
    """
    if not 0 < test_ratio < 1:
        raise ValueError(f"test_ratio 必须在 (0, 1) 之间: {test_ratio}")

    xl = pd.ExcelFile(excel_path)
    all_sheets = xl.sheet_names
    if sheet_names is None:
        sheet_names = ["功能不存在", "设备不存在", "模糊Query"]

    # 校验目标 sheet 存在
    missing = [sn for sn in sheet_names if sn not in all_sheets]
    if missing:
        raise ValueError(f"以下 sheet 不存在: {missing}，可用 sheet: {all_sheets}")

    # 逐 sheet 按类别分层分割
    sheet_dfs = {}
    for sn in sheet_names:
        df = pd.read_excel(excel_path, sheet_name=sn)

        if cat_col not in df.columns:
            raise ValueError(f"[{sn}] 缺少类别列 {cat_col!r}，可用列: {list(df.columns)}")

        train_parts = []
        test_parts = []
        for cat, group in df.groupby(cat_col, dropna=False):
            group = group.sample(frac=1, random_state=seed).reset_index(drop=True)
            # 测试集向下取整，剩余全给训练集（无法整除时多的给训练集）
            test_count = int(len(group) * test_ratio)
            split_idx = len(group) - test_count
            train_parts.append(group.iloc[:split_idx])
            test_parts.append(group.iloc[split_idx:])

        train_df = pd.concat(train_parts, ignore_index=True)
        test_df = pd.concat(test_parts, ignore_index=True)

        sheet_dfs[f"{sn}_train"] = train_df
        sheet_dfs[f"{sn}_test"] = test_df
        print(f"{sn}: 总 {len(df)} -> train {len(train_df)} / test {len(test_df)}（{len(train_parts)} 个类别）")

    # 写回
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sn, df in sheet_dfs.items():
            df.to_excel(writer, sheet_name=sn, index=False)

    print(f"完成：输出 {len(sheet_dfs)} 个 sheet -> {output_path}")
    return output_path


if __name__ == "__main__":
    split_dataset(
        excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/mgr_数据.xlsx",
        output_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/mgr_数据_split_多操作-2类-v3.xlsx",
        sheet_names=["多操作-2类-v3"],
        test_ratio=0.5,
        cat_col="类别",
        seed=42,
    )
    split_dataset(
        excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/mgr_数据.xlsx",
        output_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/mgr_数据_split_多设备-4类-v2.xlsx",
        sheet_names=["多设备-4类-v2"],
        test_ratio=0.5,
        cat_col="类别",
        seed=42,
    )

    # split_dataset(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/训练集V8_转换格式之后.xlsx",
    #     output_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/训练集V8_转换格式之后_split.xlsx",
    #     sheet_names=["冰箱冷藏冷冻"],
    #     test_ratio=0.5,
    #     cat_col="tools",
    #     seed=42,
    # )
    # split_dataset()
