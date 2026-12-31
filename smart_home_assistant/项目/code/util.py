import pandas as pd
from collections import defaultdict
import ast
import json
import random
from pathlib import Path
import math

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


def rrf_fusion(rank_lists, k=60):
    """
    rank_lists: List[List[str]]  多个排序列表
    k: RRF 常数（默认 60）

    return:
        sorted_items: 融合后的排序列表
        scores: 对应分数
    """
    scores = defaultdict(float)
    for rank_list in rank_lists:
        for rank, item in enumerate(rank_list, start=1):
            scores[item] += 1.0 / (k + rank)
    # 按分数排序
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    result_list = [item for item, _ in sorted_items]
    score_list = [score for _, score in sorted_items]
    return result_list, score_list


def jsonl_to_excel(jsonl_file_path, excel_file_path):
    """
    将 JSONL 文件中的数据转换为 Excel 文件。
    Args:
        jsonl_file_path (str): JSONL 文件路径（一行一个 JSON）
        excel_file_path (str): 输出 Excel 文件路径
    """
    try:
        records = []
        with open(jsonl_file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    data = strip_strings(data)
                    records.append(data)
                except json.JSONDecodeError as e:
                    raise ValueError(f"第 {line_num} 行 JSON 解析失败：{e}")
        if not records:
            raise ValueError("JSONL 文件为空或无有效数据")
        df = pd.DataFrame(records)
        df.to_excel(excel_file_path, index=False)
        print(f"✅ 数据已成功从 '{jsonl_file_path}' 写入到 '{excel_file_path}'")
    except FileNotFoundError:
        print(f"❌ 文件未找到：'{jsonl_file_path}'")
    except Exception as e:
        print(f"❌ 发生错误：{e}")


def sample_by_tool(
    source_path: str = '/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/未命名表格-260809.xlsx',
    sheet_name: str = 'service_data不为空-epoch3',
    output_path: str = '/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/抽样数据.xlsx',
    samples_per_group: int = 2,
    seed: int = 42
):
    """
    参数:
        source_path: Excel文件路径
        sheet_name: 要读取的工作表名称
        output_path: 抽样后输出的Excel路径
        samples_per_group: 每个tool分组抽几条（默认2）
        seed: 随机种子（默认42，保证可复现）
    """
    random.seed(seed)

    # 读取Excel
    df = pd.read_excel(source_path, sheet_name=sheet_name)

    # 按tools列分组，每组抽样
    sampled_rows = []
    grouped = df.groupby('tools')

    for tools_val, group in grouped:
        if len(group) <= samples_per_group:
            sampled_rows.append(group)
        else:
            sampled = group.sample(n=samples_per_group, random_state=seed)
            sampled_rows.append(sampled)

    # 合并并输出
    result_df = pd.concat(sampled_rows, ignore_index=True)

    # 写入Excel
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_excel(output_path, index=False)

    print(f"完成！共 {len(result_df)} 行，输出至: {output_path}")
    print(f"分组统计:")
    for tools_val, count in df.groupby('tools').size().items():
        print(f"  {tools_val}: {count} 条")


def sample_by_original_query(
    source_path: str,
    sheet_name: str,
    output_path: str,
    samples_per_group: int = 2,
    seed: int = 42
):
    """
    按original_query列分组，每组随机抽2条

    参数:
        source_path: Excel文件路径
        sheet_name: 要读取的工作表名称
        output_path: 抽样后输出的Excel路径
        samples_per_group: 每个original_query分组抽几条（默认2）
        seed: 随机种子（默认42，保证可复现）
    """
    random.seed(seed)

    # 读取Excel
    df = pd.read_excel(source_path, sheet_name=sheet_name)

    # 按original_query列分组，每组抽样
    sampled_rows = []
    grouped = df.groupby('original_query')

    for query_val, group in grouped:
        if len(group) <= samples_per_group:
            sampled_rows.append(group)
        else:
            sampled = group.sample(n=samples_per_group, random_state=seed)
            sampled_rows.append(sampled)

    # 合并并输出
    result_df = pd.concat(sampled_rows, ignore_index=True)

    # 写入Excel
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_excel(output_path, index=False)

    print(f"完成！共 {len(result_df)} 行，输出至: {output_path}")
    print(f"分组统计:")
    for query_val, count in df.groupby('original_query').size().items():
        print(f"  {query_val[:50]}...: {count} 条")


if __name__ == "__main__":
    jsonl_to_excel(
        r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/冰箱冷冻冷藏_260827_doubao-seed-2.0-pro.jsonl",
        r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/冰箱冷冻冷藏_260827_doubao-seed-2.0-pro.xlsx"
    )

    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/模糊语义类数据/模糊语义数据_固定方向_20260825_132841_doubao-seed-2.0-pro.jsonl",
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/模糊语义类数据/模糊语义数据_固定方向_20260825_132841_doubao-seed-2.0-pro.xlsx"
    # )

    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/模糊语义类数据/模糊语义数据_固定方向_20260825_131051_doubao-seed-2.0-pro.jsonl",
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/模糊语义类数据/模糊语义数据_固定方向_20260825_131051_doubao-seed-2.0-pro.xlsx"
    # )



    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/功能不存在数据/设备功能不存在_260824_doubao-seed-2.0-pro_v2_20260824_131837_dedup.jsonl",
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/功能不存在数据/设备功能不存在_260824_doubao-seed-2.0-pro_v2_20260824_131837_dedup.xlsx"
    # )

    
    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260823_设备生成/实体不存在-设备不存在-生成数据/device_not_exist_data_doubao-seed-2.0-pro_4_dedup.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260823_设备生成/实体不存在-设备不存在-生成数据/device_not_exist_data_doubao-seed-2.0-pro_4_dedup.xlsx"
    # )

    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-功能不存在数据/设备功能不存在_260821_doubao-seed-2.0-pro.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-功能不存在数据/设备功能不存在_260821_doubao-seed-2.0-pro.xlsx"
    # )

    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-设备不存在-改写后数据/query_data_260821_有service_mismatch_data_ernie-speed-pro-128k_split.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-设备不存在-改写后数据/query_data_260821_有service_mismatch_data_ernie-speed-pro-128k_split..xlsx"
    # )
    
    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-设备不存在-改写后数据/query_data_260821_无service_mismatch_data_ernie-speed-pro-128k_split.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-设备不存在-改写后数据/query_data_260821_无service_mismatch_data_ernie-speed-pro-128k_split.xlsx"
    # )
    # jsonl_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/0_treegrpo/output_data/260818/eval_results_summary.json", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-模型错误-V4泛化结果_2.xlsx"
    # )

    # jsonl_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/0_treegrpo/output_data/260818/eval_results_summary.json", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-模型错误-V4泛化结果_2.xlsx"
    # )

    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-模型错误-V4泛化结果_2.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-模型错误-V4泛化结果_2.xlsx"
    # )

    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-Sheet9-V4泛化结果_1.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-Sheet9-V4泛化结果_1.xlsx"
    # )
    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-模型错误-V4泛化结果_1.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-模型错误-V4泛化结果_1.xlsx"
    # )


    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260812/V4模型badcase-新版校验/两case-模型错误-V2泛化结果_1.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260812/V4模型badcase-新版校验/两case-模型错误-V2泛化结果_1.xlsx"
    # )
    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260812/V4模型badcase-新版校验/两case-模型错误-V3泛化结果_1.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260812/V4模型badcase-新版校验/两case-模型错误-V3泛化结果_1.xlsx"
    # )


    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260812/V4模型badcase-新版校验/V4模型badcase-260812-模型错误-V2泛化结果_6.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260812/V4模型badcase-新版校验/V4模型badcase-260812-模型错误-V2泛化结果_6.xlsx"
    # )

    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5训练集需要泛化的badcase/训练集V5-260811-badcase泛化结果.jsonl", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5训练集需要泛化的badcase/训练集V5-260811-badcase泛化结果.xlsx"
    # )

    # sample_by_original_query(
    #     source_path=r'/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/训练集V4-随机三条/训练集V4-260810.xlsx',
    #     sheet_name=r'service_data不为空-epoch3-泛化',
    #     output_path=r'/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/训练集V4-随机三条/service_data不为空-epoch3-泛化-3条.xlsx',
    #     samples_per_group=3,
    #     seed=42
    # )
    # sample_by_original_query(
    #     source_path=r'/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/训练集V4-随机三条/训练集V4-260810.xlsx',
    #     sheet_name=r'mgr数据-epoch3-泛化',
    #     output_path=r'/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/训练集V4-随机三条/mgr数据-epoch3-泛化-3条.xlsx',
    #     samples_per_group=3,
    #     seed=42
    # )


    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/要泛化的数据2/模型自动化校验-泛化结果-service_data不为空-epoch3.jsonl",
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/要泛化的数据2/模型自动化校验-泛化结果-service_data不为空-epoch3.xlsx"
    # )
    # jsonl_to_excel(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/要泛化的数据2/模型自动化校验-泛化结果-mgr数据-epoch3.jsonl",
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/要泛化的数据2/模型自动化校验-泛化结果-mgr数据-epoch3.xlsx"
    # )
    # pass
