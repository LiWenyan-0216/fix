import ast
import os
import re
import json
from util import *


def merge_excel_sheets(files, columns, output_file, tool_col="positive_tools"):
    """
    files: [(file_path, sheet_name), ...]
    columns: 需要保留的列
    output_file: 输出文件
    """
    all_df = []
    for file_path, sheet_name in files:
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        # 补齐缺失列
        for col in columns:
            if col not in df.columns:
                df[col] = ""
        df = df[columns]
        all_df.append(df)
    if all_df:
        result = pd.concat(all_df, ignore_index=True)
    else:
        result = pd.DataFrame(columns=columns)
    result.to_excel(output_file, index=False)
    print("合并完成:", output_file)
    print("总行数:", len(result))
    # ===== 统计 tool_col 工具种类 =====
    tool_set = set()
    for x in result[tool_col]:
        if pd.isna(x):
            continue
        try:
            tools = ast.literal_eval(str(x))
        except:
            continue
        if isinstance(tools, list):
            for t in tools:
                tool_set.add(str(t).strip())
    print(f"{tool_col} 工具种类数:", len(tool_set))


def natural_key(s):
    parts = re.split(r'(\d+)', str(s))
    return [int(p) if p.isdigit() else p for p in parts]


def extract_part_num(filename: str) -> int:
    """
    从文件名中提取 part 后面的数字。
    例如：rerank_xxx_part10.jsonl -> 10
    """
    m = re.search(r"_part(\d+)\.jsonl$", filename)
    if not m:
        return 0
    return int(m.group(1))


def merge_jsonl_files_v2(input_jsonl_path, output_jsonl_path):
    """
    合并某个目录下所有 JSONL 文件为一个 JSONL 文件（不去重），
    并为所有样本重新分配 dialog_id（从 1 开始连续递增）。
    :param input_jsonl_path: str，目录路径，该目录下的所有 .jsonl 文件会被合并
    :param output_jsonl_path: str，合并后的输出文件路径
    """
    if not os.path.isdir(input_jsonl_path):
        raise NotADirectoryError(f"输入路径不是目录: {input_jsonl_path}")

    # 找出该目录下所有 .jsonl 文件（不递归子目录）
    jsonl_files = [
        os.path.join(input_jsonl_path, f)
        for f in os.listdir(input_jsonl_path)
        if f.endswith(".jsonl")
    ]

    if not jsonl_files:
        raise FileNotFoundError(f"目录下未找到任何 .jsonl 文件: {input_jsonl_path}")

    # 按文件名中的 part 编号排序，保证合并顺序：part1, part2, ..., part10
    jsonl_files = sorted(
        jsonl_files,
        key=lambda p: extract_part_num(os.path.basename(p))
    )

    print("将按如下顺序合并：")
    for p in jsonl_files:
        print("  ", p)

    total_count = 0  # 合并后总样本数
    per_file_count = {}  # 每个文件的样本数
    dialog_id_counter = 0  # 全局 dialog_id 计数器，从 0 开始，写入时先自增

    with open(output_jsonl_path, "w", encoding="utf-8") as fout:
        for path in jsonl_files:
            file_count = 0
            with open(path, "r", encoding="utf-8") as fin:
                for line_no, line in enumerate(fin, start=1):
                    line = line.strip()
                    if not line:
                        continue

                    # 校验每一行都是合法 JSON
                    try:
                        obj = json.loads(line)
                        obj = strip_strings(obj)
                    except Exception as e:
                        raise ValueError(
                            f"JSON 解析失败: {path}, line {line_no}"
                        ) from e

                    # ===== 关键改动：这里重写 dialog_id =====
                    dialog_id_counter += 1
                    obj["dialog_id"] = dialog_id_counter
                    # ======================================

                    fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    file_count += 1
                    total_count += 1

            per_file_count[path] = file_count

    print(f"✅ JSONL 合并完成并重写 dialog_id: {output_jsonl_path}")
    print("✅ 各文件样本数:")
    for path, cnt in per_file_count.items():
        print(f"  - {path}: {cnt}")

    print(f"✅ 合并后总样本数: {total_count}")
    print(f"✅ dialog_id 范围: 1 ~ {dialog_id_counter}")


def merge_jsonl_files(input_jsonl_paths, output_jsonl_path, is_add_dialog_id=False):
    """
    合并多个 JSONL 文件为一个 JSONL 文件（不去重）
    :param input_jsonl_paths: List[str]，多个 jsonl 文件路径
    :param output_jsonl_path: str，合并后的输出路径
    :param is_add_dialog_id: 是否添加 dialog_id 默认为否（从1开始递增）
    """
    total_count = 0
    per_file_count = {}
    dialog_id_counter = 0
    with open(output_jsonl_path, "w", encoding="utf-8") as fout:
        for path in input_jsonl_paths:
            file_count = 0
            with open(path, "r", encoding="utf-8") as fin:
                for line_no, line in enumerate(fin, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    # 校验每一行都是合法 JSON
                    try:
                        obj = json.loads(line)
                        obj = strip_strings(obj)
                    except Exception as e:
                        raise ValueError(
                            f"JSON 解析失败: {path}, line {line_no}"
                        ) from e
                    if is_add_dialog_id:
                        # 重新分配 dialog_id
                        dialog_id_counter += 1
                        obj["dialog_id"] = dialog_id_counter
                    else:
                        obj.pop("dialog_id", None)  # 如果存在就删除
                    fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    file_count += 1
                    total_count += 1
            per_file_count[path] = file_count
    print(f"✅ JSONL 合并完成: {output_jsonl_path}")
    print("✅ 各文件样本数:")
    for path, cnt in per_file_count.items():
        print(f"  - {path}: {cnt}")
    print(f"✅ 合并后总样本数: {total_count}")
    if is_add_dialog_id:
        print(f"✅ dialog_id 范围: 1 ~ {dialog_id_counter}")


def extract_field_num(value: str) -> int:
    """
    提取类似 lwy_1 / lwy_23 中的数字
    """
    m = re.search(r"(\d+)$", str(value))
    return int(m.group(1)) if m else 0


def merge_jsonl_sort_by_field(input_jsonl_path, output_jsonl_path, field_name):
    """
    合并目录下所有 jsonl 文件，然后按某个字段排序
    :param input_jsonl_path: jsonl 文件目录
    :param output_jsonl_path: 输出文件
    :param field_name: 用于排序的字段，例如 "sample_id"
    """
    if not os.path.isdir(input_jsonl_path):
        raise NotADirectoryError(f"输入路径不是目录: {input_jsonl_path}")
    jsonl_files = [
        os.path.join(input_jsonl_path, f)
        for f in os.listdir(input_jsonl_path)
        if f.endswith(".jsonl")
    ]
    if not jsonl_files:
        raise FileNotFoundError(f"目录下未找到 jsonl 文件: {input_jsonl_path}")
    all_data = []
    # 读取所有 json
    for path in jsonl_files:
        with open(path, "r", encoding="utf-8") as fin:
            for line_no, line in enumerate(fin, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    obj = strip_strings(obj)
                except Exception as e:
                    raise ValueError(
                        f"JSON 解析失败: {path}, line {line_no}"
                    ) from e
                all_data.append(obj)
    print(f"读取完成，总样本数: {len(all_data)}")
    # ===== 根据字段排序 =====
    all_data.sort(key=lambda x: extract_field_num(x.get(field_name, "")))
    # ===== 重写 dialog_id =====
    with open(output_jsonl_path, "w", encoding="utf-8") as fout:
        for i, obj in enumerate(all_data, start=1):
            obj["dialog_id"] = i
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"✅ 合并并排序完成: {output_jsonl_path}")
    print(f"✅ dialog_id 范围: 1 ~ {len(all_data)}")


def merge_jsonl_files_v4(input_jsonl_paths, output_jsonl_path, sort_key="qid", do_sort=True):
    """
    合并多个 JSONL 文件为一个 JSONL 文件（不去重），
    可按指定字段排序，并为所有样本重新分配 dialog_id（从1开始）。
    :param input_jsonl_paths: List[str]
    :param output_jsonl_path: str
    :param sort_key: str，用于排序的字段（默认 qid）
    :param do_sort: bool，是否排序
    """
    total_count = 0
    per_file_count = {}
    all_data = []
    for path in input_jsonl_paths:
        file_count = 0
        with open(path, "r", encoding="utf-8") as fin:
            for line_no, line in enumerate(fin, start=1):
                line = line.strip()
                if not line:
                    continue
                # 校验每一行都是合法 JSON
                try:
                    obj = json.loads(line)
                    obj = strip_strings(obj)
                except Exception as e:
                    raise ValueError(
                        f"JSON 解析失败: {path}, line {line_no}"
                    ) from e
                all_data.append(obj)
                file_count += 1
                total_count += 1
        per_file_count[path] = file_count
    # 排序
    if do_sort:
        all_data.sort(key=lambda x: natural_key(x.get(sort_key, "")))
    # 写入并重新编号 dialog_id
    with open(output_jsonl_path, "w", encoding="utf-8") as fout:
        for idx, obj in enumerate(all_data, start=1):
            obj["dialog_id"] = idx
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"✅ JSONL 合并完成: {output_jsonl_path}")
    print("✅ 各文件样本数:")
    for path, cnt in per_file_count.items():
        print(f"  - {path}: {cnt}")
    print(f"✅ 合并后总样本数: {total_count}")
    print(f"✅ dialog_id 范围: 1 ~ {len(all_data)}")
    if do_sort:
        print(f"✅ 已按字段排序: {sort_key}")


def merge_json_files(input_json_paths, output_json_path):
    """
    合并多个 JSON 文件为一个 JSON 文件（不去重）
    :param input_json_paths: List[str]，多个 json 文件路径
    :param output_json_path: str，合并后的输出路径
    """
    merged_data = []
    total_count = 0
    per_file_count = {}
    for path in input_json_paths:
        with open(path, "r", encoding="utf-8") as f:
            data_list = json.load(f)
        file_count = 0
        for idx, obj in enumerate(data_list, start=1):
            try:
                obj = strip_strings(obj)
            except Exception as e:
                raise ValueError(
                    f"JSON 处理失败: {path}, index {idx}"
                ) from e
            merged_data.append(obj)
            file_count += 1
            total_count += 1
        per_file_count[path] = file_count
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, ensure_ascii=False, indent=2)
    print(f"✅ JSON 合并完成: {output_json_path}")
    print("✅ 各文件样本数:")
    for path, cnt in per_file_count.items():
        print(f"  - {path}: {cnt}")
    print(f"✅ 合并后总样本数: {total_count}")


def merge_parquet_files(files, output_file):
    dfs = []
    for f in files:
        df = pd.read_parquet(f)
        print(f"read {f}, rows={len(df)}")
        dfs.append(df)
    merged_df = pd.concat(dfs, ignore_index=True)
    merged_df.to_parquet(output_file, index=False)
    print(f"merged rows: {len(merged_df)}")
    print(f"saved to: {output_file}")


if __name__ == '__main__':   
    files = [
        (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/训练集合并/训练集V8_准备合并.xlsx", "训练集V7"),
        (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/训练集合并/训练集V8_准备合并.xlsx", "冰箱冷藏冷冻_train"),
        (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/训练集合并/训练集V8_准备合并.xlsx", "多操作-2类-v3_train"),
        (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/训练集合并/训练集V8_准备合并.xlsx", "多设备-4类-v2_train"),
    ]
    columns = ["dialog_id", "user", "tools", "entity_str", "need_retrieval_tools", "model_name", "times", "created_at", "类别", "data_source"]
    merge_excel_sheets(
        files,
        columns,
        r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/训练集合并/训练集V8_merged_260827.xlsx",
        tool_col="tools"
    )


    # files = [
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/训练集V7.xlsx", "训练集V6"),
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/训练集V7.xlsx", "功能不存在_train"),
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/训练集V7.xlsx", "设备不存在_train"),
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/训练集V7.xlsx", "模糊Query_train"),
    # ]
    # columns = ["dialog_id", "user", "tools", "entity_str", "need_retrieval_tools", "model_name", "times", "created_at", "类型"]
    # merge_excel_sheets(
    #     files,
    #     columns,
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/训练集V7_merged_260825.xlsx",
    #     tool_col="tools"
    # )

    # files = [
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5模型-V4模型badcase检查/实验记录-V5模型测试-260810-V4badcase检查.xlsx", "95_P1_epoch3"),
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5模型-V4模型badcase检查/实验记录-V5模型测试-260810-V4badcase检查.xlsx", "模糊集_P1_epoch3"),
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5模型-V4模型badcase检查/实验记录-V5模型测试-260810-V4badcase检查.xlsx", "service_data不为空_P1_epoch3"),
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5模型-V4模型badcase检查/实验记录-V5模型测试-260810-V4badcase检查.xlsx", "mgr_P1_epoch3"),
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5模型-V4模型badcase检查/实验记录-V5模型测试-260810-V4badcase检查.xlsx", "95_P3_epoch3"),
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5模型-V4模型badcase检查/实验记录-V5模型测试-260810-V4badcase检查.xlsx", "模糊集_P3_epoch3"),
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5模型-V4模型badcase检查/实验记录-V5模型测试-260810-V4badcase检查.xlsx", "service_data不为空_P3_epoch3"),
    #     (r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5模型-V4模型badcase检查/实验记录-V5模型测试-260810-V4badcase检查.xlsx", "mgr_P3_epoch3"),
    # ]
    # columns = ["dialog_id", "user", "tools", "entity_str", "all_tools", "result", "status", "response_text", "实体", "模型输出", "原始模型输出", "错误类型"]

    # merge_excel_sheets(
    #     files,
    #     columns,
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5模型-V4模型badcase检查/V5模型-V4模型badcase检查-全测试集.xlsx",
    #     tool_col="tools"
    # )

