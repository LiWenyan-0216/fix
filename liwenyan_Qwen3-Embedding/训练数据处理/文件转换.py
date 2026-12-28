import ast
import json
import random
from pathlib import Path
import pandas as pd
from util import *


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


def json_to_excel(json_file_path, excel_file_path):
    """
    将 JSON 文件中的数据转换为 Excel 文件。
    Args:
        json_file_path (str): JSON 文件的路径。
        excel_file_path (str): 输出 Excel 文件的路径。
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        # 将 JSON 数据转换为 pandas DataFrame
        # pandas 可以直接处理这种列表嵌套字典的 JSON 结构
        df = pd.DataFrame(json_data)
        df = strip_df_strings(df)
        # 将 DataFrame 写入 Excel 文件
        # index=False 表示不将 DataFrame 的索引写入 Excel
        df.to_excel(excel_file_path, index=False)
        print(f"数据已成功从 '{json_file_path}' 写入到 '{excel_file_path}'")
    except FileNotFoundError:
        print(f"错误：文件 '{json_file_path}' 未找到。请检查文件路径是否正确。")
    except json.JSONDecodeError:
        print(f"错误：文件 '{json_file_path}' 不是有效的 JSON 格式。")
    except Exception as e:
        print(f"发生了一个错误：{e}")


def generate_jsonl_from_excel(input_excel_path, tool_api_path, output_jsonl_path, sheet_name=None):
    """
    根据给定的Excel文件和工具API描述文件，生成JSONL格式的训练数据。
    此版本包含强校验，任何错误或格式不匹配将抛出异常。
    Args:
        input_excel_path (str): 包含 'user', 'positive_tools', 'negative_tools' 列的Excel文件路径。
        tool_api_path (str): 包含 'name' 和 'description' 列的工具API Excel文件路径。
        output_jsonl_path (str): 生成的JSONL文件的保存路径。
    """
    # 1. 读取主Excel文件
    try:
        if sheet_name:
            df_data = pd.read_excel(input_excel_path, sheet_name=sheet_name)
        else:
            df_data = pd.read_excel(input_excel_path)
        df_data = strip_df_strings(df_data)  # 调用辅助函数处理空白
    except FileNotFoundError:
        raise FileNotFoundError(f"错误：输入Excel文件未找到：{input_excel_path}")
    except Exception as e:
        raise Exception(f"读取输入Excel文件时发生错误：{e}")

    # 2. 读取工具API Excel文件并创建描述映射
    try:
        df_api = pd.read_excel(tool_api_path)
        df_api = strip_df_strings(df_api)  # 调用辅助函数处理空白
    except FileNotFoundError:
        raise FileNotFoundError(f"错误：工具API Excel文件未找到：{tool_api_path}")
    except Exception as e:
        raise Exception(f"读取工具API Excel文件时发生错误：{e}")

    if 'name' not in df_api.columns or 'description' not in df_api.columns:
        raise ValueError("错误：工具API Excel文件中缺少'name'或'description'列。")

    # 创建工具名称到描述的映射字典
    tool_descriptions = df_api.set_index('name')['description'].to_dict()

    # 用于存储所有JSONL行的列表
    jsonl_lines = []

    # 3. 遍历主DataFrame中的每一行，生成JSON对象
    for index, row in df_data.iterrows():
        user_query = str(row['user'])  # 确保用户Query是字符串

        # 处理正例工具
        positive_tools_str = row['positive_tools']
        positive_messages = []
        if pd.notna(positive_tools_str):
            if not isinstance(positive_tools_str, str):
                raise TypeError(
                    f"错误：行 {index} 的 'positive_tools' 列类型不正确，应为字符串，但实际是 {type(positive_tools_str)}")
            try:
                positive_tool_list = ast.literal_eval(positive_tools_str)
                if not isinstance(positive_tool_list, list):
                    raise ValueError(f"错误：行 {index} 的 'positive_tools' 列解析后不是列表格式：{positive_tools_str}")

                for positive_tools in positive_tool_list:
                    desc = tool_descriptions.get(str(positive_tools))
                    if desc:
                        positive_messages.append([{"role": "user", "content": desc}])
                    else:
                        raise ValueError(
                            f"错误：在行 {index} 的正例工具 '{positive_tools}' 未找到描述。请检查工具名称是否在API文件中。")
            except (ValueError, SyntaxError) as e:
                raise ValueError(
                    f"错误：无法解析行 {index} 的 'positive_tools' 列为列表：{positive_tools_str}。原始错误：{e}")

        # 处理负例工具
        negative_tools_str = row['negative_tools']
        negative_messages = []
        if pd.notna(negative_tools_str):
            if not isinstance(negative_tools_str, str):
                raise TypeError(
                    f"错误：行 {index} 的 'negative_tools' 列类型不正确，应为字符串，但实际是 {type(negative_tools_str)}")
            try:
                negative_tool_list = ast.literal_eval(negative_tools_str)
                if not isinstance(negative_tool_list, list):
                    raise ValueError(f"错误：行 {index} 的 'negative_tools' 列解析后不是列表格式：{negative_tools_str}")

                for positive_tools in negative_tool_list:
                    desc = tool_descriptions.get(str(positive_tools))
                    if desc:
                        negative_messages.append([{"role": "user", "content": desc}])
                    else:
                        raise ValueError(
                            f"错误：在行 {index} 的负例工具 '{positive_tools}' 未找到描述。请检查工具名称是否在API文件中。")
            except (ValueError, SyntaxError) as e:
                raise ValueError(
                    f"错误：无法解析行 {index} 的 'negative_tools' 列为列表：{negative_tools_str}。原始错误：{e}")

        # 构建最终的JSON结构
        json_entry = {
            "messages": [{"role": "user", "content": user_query}],
            "positive_messages": positive_messages,
            "negative_messages": negative_messages
        }
        jsonl_lines.append(json.dumps(json_entry, ensure_ascii=False))

    # 4. 将所有JSON对象写入JSONL文件
    try:
        with open(output_jsonl_path, 'w', encoding='utf-8') as f:
            for line in jsonl_lines:
                f.write(line + '\n')
        print(f"成功生成JSONL文件：{output_jsonl_path}")
    except Exception as e:
        raise Exception(f"写入JSONL文件时发生错误：{e}")


def generate_excel_from_jsonl(input_path, tool_api_path, output_path):
    """
    将 jsonl 文件转换为 Excel：
    - user: 用户 Query
    - positive_tools: 正例工具名
    - negative_tools: 负例工具名
    """
    input_path = Path(input_path)
    tool_api_path = Path(tool_api_path)
    output_path = Path(output_path)

    # ---------- 强校验：文件存在 ----------
    if not input_path.exists():
        raise FileNotFoundError(f"input_path 不存在: {input_path}")
    if not tool_api_path.exists():
        raise FileNotFoundError(f"tool_api_path 不存在: {tool_api_path}")

    # ---------- 读取工具 API ----------
    tool_df = pd.read_excel(tool_api_path)
    tool_df = strip_df_strings(tool_df)
    required_columns = {"name", "description"}
    if not required_columns.issubset(tool_df.columns):
        raise ValueError(
            f"tool_api Excel 必须包含列 {required_columns}, 实际为 {set(tool_df.columns)}"
        )

    # description -> name 映射（强校验唯一）
    desc_to_name = {}
    for _, row in tool_df.iterrows():
        desc = str(row["description"]).strip()
        name = str(row["name"]).strip()

        if desc in desc_to_name:
            raise ValueError(f"工具描述重复，无法唯一映射: {desc}")
        desc_to_name[desc] = name

    rows = []

    # ---------- 处理 jsonl ----------
    with input_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                data = strip_strings(data)
            except json.JSONDecodeError as e:
                raise ValueError(f"第 {line_no} 行不是合法 JSON: {e}")

            # ---------- 强校验结构 ----------
            for key in ["messages", "positive_messages", "negative_messages"]:
                if key not in data:
                    raise KeyError(f"第 {line_no} 行缺少字段: {key}")

            messages = data["messages"]
            if not isinstance(messages, list) or len(messages) != 1:
                raise ValueError(f"第 {line_no} 行 messages 必须只有一个元素")

            msg = messages[0]
            if msg.get("role") != "user" or "content" not in msg:
                raise ValueError(f"第 {line_no} 行 messages 格式非法")

            user_query = msg["content"].strip()

            # ---------- 工具匹配函数 ----------
            def match_tools(message_groups, group_name):
                tool_names = []
                for idx, group in enumerate(message_groups):
                    if not isinstance(group, list) or len(group) != 1:
                        raise ValueError(f"第 {line_no} 行 {group_name}[{idx}] 必须是单元素 list")

                    content = group[0].get("content", "").strip()
                    if content not in desc_to_name:
                        raise ValueError(
                            f"第 {line_no} 行 {group_name}[{idx}] "
                            f"未在 tool_api 中找到对应描述: {content}"
                        )

                    tool_names.append(desc_to_name[content])
                return tool_names

            positive_tools = match_tools(data["positive_messages"], "positive_messages")
            negative_tools = match_tools(data["negative_messages"], "negative_messages")

            rows.append(
                {
                    "user": user_query,
                    "positive_tools": positive_tools,
                    "negative_tools": negative_tools
                }
            )

    # ---------- 输出 Excel ----------
    output_df = pd.DataFrame(rows, columns=["user", "positive_tools", "negative_tools"])
    output_df.to_excel(output_path, index=False)
    return output_path


def split_positive_messages(input_jsonl_path: str, output_jsonl_path: str):
    """
    将 jsonl 文件中 positive_messages 拆分成多条记录输出
    """
    with open(input_jsonl_path, "r", encoding="utf-8") as fin, \
            open(output_jsonl_path, "w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue

            data = json.loads(line)
            data = strip_strings(data)
            messages = data.get("messages", [])
            positive_messages = data.get("positive_messages", [])
            negative_messages = data.get("negative_messages", [])

            # 如果 positive_messages 不是列表或为空，直接原样写出
            if not isinstance(positive_messages, list) or len(positive_messages) == 0:
                fout.write(json.dumps(data, ensure_ascii=False) + "\n")
                continue

            # 拆分 positive_messages
            for pm in positive_messages:
                new_item = {
                    "messages": messages,
                    "positive_messages": [pm],
                    "negative_messages": negative_messages
                }
                fout.write(json.dumps(new_item, ensure_ascii=False) + "\n")


def convert_rerank_data(input_jsonl_path, output_jsonl_path, system=None):
    """
    将 JSONL 文件中：
    - positive_messages 里的 role: user 改为 role: assistant
    - negative_messages 里的 role: user 改为 role: assistant
    messages 字段保持不变
    """
    count = 0
    with open(input_jsonl_path, "r", encoding="utf-8") as fin, \
            open(output_jsonl_path, "w", encoding="utf-8") as fout:

        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
                obj = strip_strings(obj)
            except Exception as e:
                raise ValueError(
                    f"JSON 解析失败: {input_jsonl_path}, line {line_no}"
                ) from e

            # ===== 处理 messages =====
            if system and system.strip():
                # obj["messages"].append({"role": "system", "content": system.strip()})
                obj["messages"].insert(0, {"role": "system", "content": system.strip()})

            # ===== 处理 positive_messages =====
            for group in obj.get("positive_messages", []):
                for msg in group:
                    if msg.get("role") == "user":
                        msg["role"] = "assistant"

            # ===== 处理 negative_messages =====
            for group in obj.get("negative_messages", []):
                for msg in group:
                    if msg.get("role") == "user":
                        msg["role"] = "assistant"

            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            count += 1

    print(f"✅ role 转换完成: {output_jsonl_path}")
    print(f"✅ 处理样本数: {count}")


def build_negative_tools(input_excel_path: str, output_excel_path: str, max_negative_num: int = 10):
    """
    从每个 sheet 的 top10_tool_en_names 中筛选不包含在 tools 中的工具，
    按 score 降序保留前 max_negative_num 个，
    对所有 sheet 处理并保存到新的 Excel（保持 sheet 名不变）
    """
    # 读取所有 sheet
    sheet_dict = pd.read_excel(input_excel_path, sheet_name=None)
    with pd.ExcelWriter(output_excel_path, engine="xlsxwriter") as writer:
        for sheet_name, df in sheet_dict.items():
            df = strip_df_strings(df)
            result_rows = []
            for idx, row in df.iterrows():
                dialog_id = row["dialog_id"]
                user = row["user"]
                # 解析字符串形式的列表
                positive_tools = ast.literal_eval(row["tools"])
                candidate_tools = ast.literal_eval(row["top10_tool_en_names"])
                candidate_scores = ast.literal_eval(row["top10_tool_scores"])
                # 1️⃣ 长度一致性校验
                if len(candidate_tools) != len(candidate_scores):
                    raise ValueError(
                        f"[sheet={sheet_name}] Length mismatch at row {idx} "
                        f"(dialog_id={dialog_id}): "
                        f"{len(candidate_tools)} vs {len(candidate_scores)}"
                    )
                tool_score_pairs = list(zip(candidate_tools, candidate_scores))
                # 2️⃣ 过滤正样本
                negative_pairs = [
                    (tool, score)
                    for tool, score in tool_score_pairs
                    if tool not in positive_tools
                ]
                # 3️⃣ 按分数排序 + 截断
                negative_pairs.sort(key=lambda x: x[1], reverse=True)
                # 取前 N 个
                negative_pairs = negative_pairs[:max_negative_num]
                # 4️⃣ 数量校验
                if len(negative_pairs) < max_negative_num:
                    raise ValueError(
                        f"[sheet={sheet_name}] Insufficient negative tools at row {idx} "
                        f"(dialog_id={dialog_id}): "
                        f"expected {max_negative_num}, got {len(negative_pairs)}. "
                        f"positive_tools={positive_tools}, "
                        f"candidate_tools_size={len(candidate_tools)}"
                    )
                negative_tools = [tool for tool, _ in negative_pairs]
                negative_scores = [score for _, score in negative_pairs]
                result_rows.append({
                    "dialog_id": dialog_id,
                    "user": user,
                    "positive_tools": positive_tools,
                    "negative_tools": negative_tools,
                    "negative_scores": negative_scores
                })
            # 当前 sheet 的结果
            result_df = pd.DataFrame(result_rows)
            result_df.to_excel(writer, sheet_name=sheet_name, index=False)


def rebuild_negative_tools_with_confusion(confusion_excel_path: str, train_excel_path: str, output_excel_path: str,
                                          confusion_pick_num: int = 5, total_negative_num: int = 10,
                                          positive_tools_col="positive_tools"):
    """
    根据混淆工具表，重建训练集中的 negative_tools
    - positive_tools > 1：不修改
    - positive_tools == 1：
        - 若在混淆工具表中找到：
            - 从 similar_tools 中随机选 confusion_pick_num 个
            - 再从原 negative_tools 中随机补齐到 total_negative_num
        - 若未找到：不修改
    """
    # ===== 1. 读取混淆工具表 =====
    confusion_df = pd.read_excel(confusion_excel_path)
    confusion_df = strip_df_strings(confusion_df)
    # tool -> similar_tools 映射
    confusion_map = {}
    for _, row in confusion_df.iterrows():
        tool = row["tool"].strip()
        similar_tools = ast.literal_eval(row["similar_tools"])
        similar_tools = strip_strings(similar_tools)
        confusion_map[tool] = similar_tools
    # ===== 2. 读取训练集 =====
    train_df = pd.read_excel(train_excel_path)
    train_df = strip_df_strings(train_df)
    result_rows = []
    # ===== 3. 逐行处理 =====
    for idx, row in train_df.iterrows():
        dialog_id = idx + 1
        user = row["user"]
        positive_tools = ast.literal_eval(row[positive_tools_col])
        negative_tools = ast.literal_eval(row["negative_tools"])
        # 默认：不修改
        new_negative_tools = list(negative_tools)
        # 只处理单正例
        if len(positive_tools) == 1:
            pos_tool = positive_tools[0]
            # 在混淆表中找到
            if pos_tool in confusion_map:
                similar_tools = list(confusion_map[pos_tool])
                # 随机选混淆工具
                picked_confusion_tools = random.sample(similar_tools, min(confusion_pick_num, len(similar_tools)))
                # 从原 negative_tools 中补齐
                remaining_num = total_negative_num - len(picked_confusion_tools)
                # 去掉已经选过的
                candidate_origin_negatives = [
                    t for t in negative_tools
                    if t not in picked_confusion_tools
                ]
                if len(candidate_origin_negatives) < remaining_num:
                    raise ValueError(
                        f"Row {idx}: insufficient negatives after filtering. "
                        f"pos_tool={pos_tool}, "
                        f"need={remaining_num}, "
                        f"got={len(candidate_origin_negatives)}"
                    )
                picked_origin_negatives = random.sample(candidate_origin_negatives, remaining_num)
                new_negative_tools = (picked_confusion_tools + picked_origin_negatives)
                # 最终数量校验
                if len(new_negative_tools) != total_negative_num:
                    raise ValueError(
                        f"Row {idx}: final negative_tools size mismatch, "
                        f"expected={total_negative_num}, "
                        f"got={len(new_negative_tools)}"
                    )
        # ✅ 只写你明确列出的字段
        result_rows.append({
            "dialog_id": dialog_id,
            "user": user,
            "positive_tools": positive_tools,
            "negative_tools": new_negative_tools,
        })
    # ===== 4. 保存为【全新的 Excel】 =====
    result_df = pd.DataFrame(result_rows)
    result_df.to_excel(output_excel_path, index=False)


def rebuild_negative_tools_with_multi_positive_confusion(
        confusion_excel_path: str, train_excel_path: str, output_excel_path: str,
        confusion_pick_num: int = 5, total_negative_num: int = 10, positive_tools_col="positive_tools"
):
    """
    根据混淆工具表，重建训练集中的 negative_tools（支持多正例）
    规则：
    - positive_tools == 1：行为与单正例版本一致
    - positive_tools > 1：
        - 合并所有 positive_tools 对应的 similar_tools
        - 从合并后的混淆工具池中随机选 confusion_pick_num 个
        - 再从原 negative_tools 中随机补齐到 total_negative_num
    - 若任一正例工具不在混淆表中：直接跳过该工具，仅合并存在的
    """
    # ===== 1. 读取混淆工具表 =====
    confusion_df = pd.read_excel(confusion_excel_path)
    confusion_df = strip_df_strings(confusion_df)
    confusion_map = {}
    for _, row in confusion_df.iterrows():
        tool = row["tool"].strip()
        similar_tools = ast.literal_eval(row["similar_tools"])
        similar_tools = strip_strings(similar_tools)
        confusion_map[tool] = similar_tools
    # ===== 2. 读取训练集 =====
    train_df = pd.read_excel(train_excel_path)
    train_df = strip_df_strings(train_df)
    result_rows = []
    # ===== 3. 逐行处理 =====
    for idx, row in train_df.iterrows():
        dialog_id = idx + 1
        user = row["user"]
        positive_tools = ast.literal_eval(row[positive_tools_col])
        negative_tools = ast.literal_eval(row["negative_tools"])
        new_negative_tools = list(negative_tools)
        # ===== 单正例 & 多正例统一处理 =====
        if len(positive_tools) >= 1:
            positive_tool_set = set(positive_tools)
            # 合并所有正例的混淆工具
            merged_confusion_tools = set()
            for pos_tool in positive_tools:
                if pos_tool in confusion_map:
                    merged_confusion_tools.update(confusion_map[pos_tool])
            # ✅ 去除所有正例工具，避免正负冲突
            merged_confusion_tools -= positive_tool_set
            merged_confusion_tools = list(merged_confusion_tools)
            if merged_confusion_tools:
                picked_confusion_tools = random.sample(
                    merged_confusion_tools,
                    min(confusion_pick_num, len(merged_confusion_tools))
                )
                remaining_num = total_negative_num - len(picked_confusion_tools)
                candidate_origin_negatives = [
                    t for t in negative_tools
                    if t not in picked_confusion_tools and t not in positive_tool_set
                ]
                if len(candidate_origin_negatives) < remaining_num:
                    raise ValueError(
                        f"Row {idx}: insufficient negatives after filtering. "
                        f"positive_tools={positive_tools}, "
                        f"need={remaining_num}, "
                        f"got={len(candidate_origin_negatives)}"
                    )
                picked_origin_negatives = random.sample(candidate_origin_negatives, remaining_num)
                new_negative_tools = (picked_confusion_tools + picked_origin_negatives)
                if len(new_negative_tools) != total_negative_num:
                    raise ValueError(
                        f"Row {idx}: final negative_tools size mismatch, "
                        f"expected={total_negative_num}, "
                        f"got={len(new_negative_tools)}"
                    )
                # ✅ 最终安全校验
                assert not (set(new_negative_tools) & positive_tool_set), \
                    f"Row {idx}: positive / negative tool conflict detected"
        # ===== 只写明确字段 =====
        result_rows.append({
            "dialog_id": dialog_id,
            "user": user,
            "positive_tools": positive_tools,
            "negative_tools": new_negative_tools,
        })
    # ===== 4. 保存为全新 Excel =====
    result_df = pd.DataFrame(result_rows)
    result_df.to_excel(output_excel_path, index=False)


def rebuild_negative_tools_with_multi_positive_confusion_v2(
        confusion_excel_path: str, train_excel_path: str, tool_api_path: str, output_excel_path: str,
        confusion_pick_num: int = 5, total_negative_num: int = 10, positive_tools_col="positive_tools"
):
    """
    根据混淆工具表，重建训练集中的 negative_tools（支持多正例）
    """
    # ===== 1. 读取混淆工具表 =====
    confusion_df = pd.read_excel(confusion_excel_path)
    confusion_df = strip_df_strings(confusion_df)
    confusion_map = {}
    for _, row in confusion_df.iterrows():
        tool = row["tool"].strip()
        similar_tools = ast.literal_eval(row["similar_tools"])
        similar_tools = strip_strings(similar_tools)
        confusion_map[tool] = similar_tools
    # ===== 1.5 读取 tool API 全量工具池 ✅ =====
    tool_api_df = pd.read_excel(tool_api_path)
    tool_api_df = strip_df_strings(tool_api_df)
    all_tools = set(tool_api_df["tool_en_name"].astype(str).str.strip().tolist())
    # ===== 2. 读取训练集 =====
    train_df = pd.read_excel(train_excel_path)
    train_df = strip_df_strings(train_df)
    result_rows = []
    # ===== 3. 逐行处理 =====
    for idx, row in train_df.iterrows():
        dialog_id = idx + 1
        user = row["user"]
        positive_tools = ast.literal_eval(row[positive_tools_col])
        # negative_tools = ast.literal_eval(row["negative_tools"])
        # new_negative_tools = list(negative_tools)
        new_negative_tools = list()
        # ===== 单正例 & 多正例统一处理 =====
        if len(positive_tools) >= 1:
            positive_tool_set = set(positive_tools)
            # ===== 合并所有正例的混淆工具 =====
            merged_confusion_tools = set()
            for pos_tool in positive_tools:
                if pos_tool in confusion_map:
                    merged_confusion_tools.update(confusion_map[pos_tool])
            # ✅ 去除正例，避免正负冲突
            merged_confusion_tools -= positive_tool_set
            merged_confusion_tools = list(merged_confusion_tools)
            picked_confusion_tools = []
            if merged_confusion_tools:
                picked_confusion_tools = random.sample(
                    merged_confusion_tools,
                    min(confusion_pick_num, len(merged_confusion_tools))
                )
            # ===== ✅ 从 tool_api 工具池补齐 =====
            remaining_num = total_negative_num - len(picked_confusion_tools)
            if remaining_num > 0:
                candidate_api_tools = list(all_tools - positive_tool_set - set(picked_confusion_tools))
                if len(candidate_api_tools) < remaining_num:
                    raise ValueError(
                        f"Row {idx}: insufficient tools in tool_api pool. "
                        f"need={remaining_num}, got={len(candidate_api_tools)}"
                    )
                picked_api_tools = random.sample(candidate_api_tools, remaining_num)
            else:
                picked_api_tools = []
            new_negative_tools = picked_confusion_tools + picked_api_tools
            # ===== ✅ 最终校验 =====
            if len(new_negative_tools) != total_negative_num:
                raise ValueError(
                    f"Row {idx}: final negative_tools size mismatch, "
                    f"expected={total_negative_num}, got={len(new_negative_tools)}"
                )
            assert not (set(new_negative_tools) & positive_tool_set), \
                f"Row {idx}: positive / negative tool conflict detected"
        # ===== 只写明确字段 =====
        result_rows.append({
            "dialog_id": dialog_id,
            "user": user,
            "positive_tools": positive_tools,
            "negative_tools": new_negative_tools,
        })
    # ===== 4. 保存 =====
    result_df = pd.DataFrame(result_rows)
    result_df.to_excel(output_excel_path, index=False)


def parse_tool_outputs_and_generate_excel(input_excel_path: str, output_excel_path: str):
    """
    解析 Excel 中的 tool_outputs 列，只提取 tool_name，
    并生成包含 dialog_id、user、tools 的新 Excel
    """
    # 读取原 Excel
    df = pd.read_excel(input_excel_path)
    df = strip_df_strings(df)

    def extract_tool_names(tool_outputs):
        """
        从 tool_outputs JSON 字符串中提取 tool_name 列表
        """
        if pd.isna(tool_outputs):
            return []
        try:
            data = json.loads(tool_outputs)
            seen = set()
            result = []
            for item in data:
                tool_name = item.get("tool_name")
                if tool_name and tool_name not in seen:
                    seen.add(tool_name)
                    result.append(tool_name)
            return result
        except Exception:
            return []

    # 解析 tools
    df["tools"] = df["tool_outputs"].apply(lambda x: str(extract_tool_names(x)))
    # 生成 dialog_id
    df["dialog_id"] = range(1, len(df) + 1)
    # user 列来自原 excel 的 query
    df["user"] = df["query"]
    # 只保留目标列
    new_df = df[["dialog_id", "user", "tools"]]
    # 保存新 Excel
    new_df.to_excel(output_excel_path, index=False)
    return new_df


def parse_tool_outputs_and_generate_excel_V2(input_excel_path: str, output_excel_path: str):
    """
    解析 Excel 中的 tool_outputs 列，只提取 tool_name，
    并生成包含 dialog_id、user、tools 的新 Excel
    """
    # 读取原 Excel
    df = pd.read_excel(input_excel_path)
    df = strip_df_strings(df)

    def extract_tool_names(tool_outputs):
        """
        从 tool_outputs JSON 字符串中提取 tool_name 列表
        """
        if pd.isna(tool_outputs):
            return []
        try:
            data = json.loads(tool_outputs)
            return [item.get("tool_name") for item in data if "tool_name" in item]
        except Exception:
            return []

    # 解析 tools
    df["tools"] = df["tool_outputs"].apply(lambda x: str(extract_tool_names(x)))
    # 生成 dialog_id
    df["dialog_id"] = range(1, len(df) + 1)
    # user 列来自原 excel 的 query
    df["user"] = df["query"]
    # 只保留目标列
    new_df = df[["dialog_id", "user", "tools"]]
    # 保存新 Excel
    new_df.to_excel(output_excel_path, index=False)
    return new_df


if __name__ == '__main__':
    pass
    # generate_jsonl_from_excel 将excel转换为jsonl