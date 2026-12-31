import ast
import json
import pandas as pd
import random
from transformers import AutoTokenizer
from util import *
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from pathlib import Path

def get_need_retrieval_tools(input_file, api_file, output_file, all_tools_count=10, seed=42, sheet_name="Sheet1"):
    """
    读取测试数据和工具定义表，生成带 need_retrieval_tools 列的新 Excel
    Args:
        input_file: 输入测试数据 Excel 路径
        api_file: 工具定义表 Excel 路径
        output_file: 输出 Excel 路径
        all_tools_count: 总工具数量
        seed: 随机种子
    """
    random.seed(seed)
    df = pd.read_excel(input_file,sheet_name=sheet_name)
    df = strip_df_strings(df)
    api_df = pd.read_excel(api_file)
    api_df = strip_df_strings(api_df)
    # 检查 entityId 是否有重复
    if api_df["entityId"].duplicated().any():
        dupes = api_df[api_df["entityId"].duplicated(keep=False)]["entityId"].unique()
        raise ValueError(f"api_df 中存在重复的 entityId: {dupes}")
    all_entity_ids = list(dict.fromkeys(api_df["entityId"].tolist()))
    need_retrieval_tools_list = []
    for index, row in df.iterrows():
        # 解析 tools 列
        tools_str = str(row["tools"]).strip()
        correct_tool_names = ast.literal_eval(tools_str)
        if not isinstance(correct_tool_names, list):
            raise ValueError(f"第 {index} 行 tools 必须为 list")
        # 检查重复工具
        unique_tools = set()
        for t_name in correct_tool_names:
            t_name = t_name.strip()
            if t_name in unique_tools:
                raise ValueError(f"第 {index} 行工具 '{t_name}' 重复")
            unique_tools.add(t_name)
        # 加入正确工具
        selected = []
        for t_name in correct_tool_names:
            t_name = t_name.strip()
            if t_name in all_entity_ids:
                selected.append(t_name)
            else:
                raise ValueError(f"第 {index} 行工具 '{t_name}' 在 api_df 中未找到")
        # 随机补充工具
        selected_set = set(selected)
        remain = [eid for eid in all_entity_ids if eid not in selected_set]
        need_count = max(0, all_tools_count - len(selected))
        if need_count > 0 and remain:
            sampled = random.sample(remain, min(need_count, len(remain)))
            selected.extend(sampled)
        # 打乱顺序
        random.shuffle(selected)
        need_retrieval_tools_list.append(selected)
    df["need_retrieval_tools"] = [json.dumps(t, ensure_ascii=False) for t in need_retrieval_tools_list]
    df.to_excel(output_file, index=False)
    print(f"已保存: {output_file}")
    print(f"共 {len(df)} 行")
    return df


def convert_test_to_inference_format(input_file, output_file):
    """
    将测试集数据转换为推理格式
    Args:
        input_file: 输入文件路径（包含 tool_name, service_name, service, service_data, query 等列）
        output_file: 输出文件路径（包含 dialog_id, user, tools, entity_str, need_retrieval_tools 列）
    """
    # 读取源文件
    df = pd.read_excel(input_file)
    df = strip_df_strings(df)
    # 添加 user 列（从 query）
    df['user'] = df['query']
    # 添加 entity_str 列（JSON 数组格式）
    def create_entity_str(row):
        # 从 tool_name 提取 domain（如 "switch.cuco_cn_959368035_v3_on_p_2_1" -> "switch"）
        tool_name = str(row['tool_name'])
        domain = tool_name.split('.')[0]

        # 解析 service_data
        service_data = row['service_data']
        if isinstance(service_data, str):
            service_data = ast.literal_eval(service_data)

        entity = {
            "entityId": tool_name,
            "domain": domain,
            "service": str(row['service']),
            "service_data": service_data
        }
        return json.dumps([entity], ensure_ascii=False)

    df['entity_str'] = df.apply(create_entity_str, axis=1)

    # 确保列顺序：dialog_id, user, tools, entity_str, need_retrieval_tools 在前
    required_cols = ['dialog_id', 'user', 'tools', 'entity_str', 'need_retrieval_tools']
    other_cols = [col for col in df.columns if col not in required_cols]
    df = df[required_cols + other_cols]

    # 保存到目标文件
    df.to_excel(output_file, index=False)

    print(f"转换完成！")
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    print(f"总行数: {len(df)}")
    print(f"列名: {list(df.columns)}")

    return df


def generate_inference_json(input_file, api_file, output_file, system_prompt, model_path, enable_thinking=False, sheet_name="Sheet1"):
    """
    读取测试数据和工具定义表，生成包含 prompt_string 的 JSON 文件
    Args:
        input_file: 输入测试数据 Excel 路径（需包含 need_retrieval_tools 列）
        api_file: 工具定义表 Excel 路径（需包含 entityId 和 tool_api 列）
        output_file: 输出 JSON 文件路径
        system_prompt: system prompt 字符串
        model_path: 模型路径，用于加载 tokenizer
        enable_thinking: 是否启用 thinking 模式
    """
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # 读取数据
    df = pd.read_excel(input_file, sheet_name=sheet_name)
    df = strip_df_strings(df)
    api_df = pd.read_excel(api_file)
    api_df = strip_df_strings(api_df)
    # 构建 entityId -> tool_api 映射
    tool_api_map = {}
    for _, row in api_df.iterrows():
        entity_id = row["entityId"]
        tool_api_str = row["tool_api"]
        try:
            tool_api_json = json.loads(tool_api_str)
            tool_api_map[entity_id] = tool_api_json
        except json.JSONDecodeError as e:
            raise ValueError(f"entityId '{entity_id}' 的 tool_api 解析失败: {e}")
    results = []
    for index, row in df.iterrows():
        dialog_id = row["dialog_id"]
        user = row["user"]
        tools = row["tools"]
        need_retrieval_tools_str = row["need_retrieval_tools"]
        entity_str = row["entity_str"]
        # 解析 need_retrieval_tools
        need_retrieval_tools = ast.literal_eval(need_retrieval_tools_str)
        # 获取工具定义
        tools_list = []
        for entity_id in need_retrieval_tools:
            if entity_id not in tool_api_map:
                raise ValueError(f"第 {index} 行工具 '{entity_id}' 在 api_df 中未找到")
            tools_list.append(tool_api_map[entity_id])
        # 构造 messages
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user}
        ]
        # 生成 prompt_string
        prompt_string = tokenizer.apply_chat_template(
            messages,
            tools=tools_list,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking
        )
        results.append({
            "dialog_id": dialog_id,
            "messages": messages,
            "prompt_string": prompt_string,
            "tools": tools,
            "need_retrieval_tools": need_retrieval_tools,
            "entity_str": entity_str
        })
    # 保存为 JSON
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"已保存: {output_file}")
    print(f"共 {len(results)} 条数据")
    return results


def mgr_convert_20260803_2k_to_inference(
    source_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260804/mgr_data/智能家居实体设备参数关系表_20260803-2K.xlsx",
    target_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260804/mgr_data/mgr_20260803_2K_converted.xlsx",
    source_sheet_name="20260803-2K",
):
    """
    将 mgr_data 中的数据转换为 inference 格式的 xlsx 文件。

    列映射规则：
        - dialog_id    : 优先从源文件读取，否则使用行号
        - user         : query 列
        - tools        : entity_id 列，包装为 JSON 字符串列表格式
        - entity_str   : 由 entity_id / service / service_data 等字段拼接成 JSON 列表；
                         entityId  = entity_id 列值，
                         domain    = entity_id 按 '.' 分割后的第一段（如 "switch"），
                         service   = service 列值，
                         service_data = 除 dialog_id、query、entity_id、domain、service、natural_desc 之外的
                                        其余列中非空值组成的字典 {列名: 值, ...}

    参数：
        source_path      : 源 Excel 文件路径
        target_path      : 目标 Excel 文件保存路径
        source_sheet_name: 源文件中要读取的 sheet 名称，默认 "20260803-2K"
    """
    # ---------- 1. 读取源文件 ----------
    wb_src = openpyxl.load_workbook(source_path, data_only=True)
    ws_src = wb_src[source_sheet_name]

    headers = [cell.value for cell in ws_src[1]]
    exclude_cols = {"dialog_id", "query", "entity_id", "domain", "service", "natural_desc"}
    col_idx_by_name = {name: idx for idx, name in enumerate(headers)}

    # ---------- 2. 准备目标 workbook ----------
    wb_dst = Workbook()
    ws_dst = wb_dst.active
    ws_dst.title = "Sheet1"

    target_headers = [
        "dialog_id",
        "user",
        "tools",
        "entity_str",
    ]
    ws_dst.append(target_headers)

    # 表头样式
    header_font = Font(bold=True)
    header_fill = PatternFill(fill_type="solid", fgColor="D9D9D9")
    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )
    for col_idx in range(1, len(target_headers) + 1):
        cell = ws_dst.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border

    col_widths = {
        "dialog_id": 10, "user": 45, "tools": 65,
        "entity_str": 90,
    }
    for col_idx, header in enumerate(target_headers, 1):
        ws_dst.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(header, 20)

    # ---------- 3. 逐行转换 ----------
    for row_idx, row in enumerate(ws_src.iter_rows(min_row=2, values_only=True), start=1):
        # dialog_id: 优先从源文件读取，否则使用行号
        if "dialog_id" in col_idx_by_name:
            dialog_id = row[col_idx_by_name["dialog_id"]]
            if dialog_id is None:
                dialog_id = row_idx
        else:
            dialog_id = row_idx

        entity_id = row[col_idx_by_name["entity_id"]]
        service = row[col_idx_by_name["service"]]
        query = row[col_idx_by_name["query"]]

        # tools: entity_id 的 JSON 字符串列表
        tools_str = json.dumps([entity_id], ensure_ascii=False) if entity_id else "[]"

        # service_data: 除 exclude_cols 之外的非空列
        service_data = {}
        for col_name, col_idx in col_idx_by_name.items():
            if col_name in exclude_cols:
                continue
            val = row[col_idx]
            if val is not None:
                service_data[col_name] = val

        # domain: entity_id 按 '.' 分割后的第一段
        domain = ""
        if entity_id and isinstance(entity_id, str) and "." in entity_id:
            domain = entity_id.split(".")[0]

        entity_str_list = [
            {
                "entityId": entity_id,
                "domain": domain,
                "service": service,
                "service_data": service_data,
            }
        ]
        entity_str_json = json.dumps(entity_str_list, ensure_ascii=False)

        output_row = [
            dialog_id,            # dialog_id
            query,                # user
            tools_str,            # tools
            entity_str_json,      # entity_str
        ]
        ws_dst.append(output_row)

        # 为新增行添加边框和换行格式
        current_row = row_idx + 1
        for col_idx_cell in range(1, len(target_headers) + 1):
            cell = ws_dst.cell(row=current_row, column=col_idx_cell)
            cell.border = thin_border
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    # ---------- 4. 保存 ----------
    wb_dst.save(target_path)
    print(f"转换完成：共处理 {ws_src.max_row - 1} 行数据，保存至 {target_path}")


"""
将包含三种不匹配类型的查询数据拆分成单独的记录
每条输入记录包含 device_mismatch, location_mismatch, brand_mismatch
拆分成 3 条输出记录，每条包含一种不匹配类型
"""
def split_mismatch_data(input_file, output_file):
    """
    拆分不匹配数据

    Args:
        input_file: 输入 jsonl 文件路径
        output_file: 输出 jsonl 文件路径
    """
    input_path = Path(input_file)
    output_path = Path(output_file)
    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 读取输入文件并拆分
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        for line_num, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            original_query = data.get('original_query', '')
            model_name = data.get('model_name', '')
            times = data.get('times', 0)
            status = data.get('status', 0)
            created_at = data.get('created_at', '')
            # 拆分三种不匹配类型
            mismatch_types = ['device_mismatch', 'location_mismatch', 'brand_mismatch']
            for mismatch_type in mismatch_types:
                if mismatch_type not in data:
                    print(f"第 {line_num} 行缺少 {mismatch_type} 字段")
                    continue
                mismatch_data = data[mismatch_type]
                # 构建输出记录
                output_record = {
                    'original_query': original_query,
                    'mismatch_type': mismatch_type,
                    'query': mismatch_data.get('query', ''),
                    'explanation': mismatch_data.get('explanation', ''),
                    'model_name': model_name,
                    'times': times,
                    'status': status,
                    'created_at': created_at
                }
                # 写入输出文件
                fout.write(json.dumps(output_record, ensure_ascii=False) + '\n')
    # 统计结果
    input_count = sum(1 for _ in open(input_path, 'r', encoding='utf-8'))
    output_count = sum(1 for _ in open(output_path, 'r', encoding='utf-8'))
    print(f"拆分完成！")
    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print(f"输入记录数: {input_count}")
    print(f"输出记录数: {output_count}")
    print(f"每条记录拆分为: {output_count // input_count if input_count > 0 else 0} 条")


if __name__ == "__main__":
    pass
