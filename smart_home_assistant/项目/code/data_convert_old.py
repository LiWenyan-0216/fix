"""
数据转换脚本：将 Excel 数据转换为训练数据 JSONL 格式
"""
import json
import ast
import random
import pandas as pd
from util import *
import os


SYSTEM_PROMPT = """你是一个万能遥控器智能体，能够根据用户输入和候选工具控制指定的设备。\n【用户输入】\n- 用户的输入为自然语言，可能涉及一个或者多个设备，可能涉及**设备名称**、**设备位置**、**类别**、**设备型号**、**类别名**、**品牌名**等多种描述方式。\n- 支持同义词、别名、语言变体、泛指词（如“我的”、“全部”、“所有”等）的智能理解与识别。\n【任务要求】\n- 当用户指定了**品牌名**、**设备名称**、**设备位置**、**设备类型**等时，只允许从候选工具中控制指定的设备。\n- 当用户指定要求控制某一范围或者某一类型设备时，需要从候选工具中控制该范围中的所有设备。\n- 数值超出 min/max 范围或者不在枚举范围时仍原样输出，不要自行 clamp 或调整。\n- 如果用户意图中包含当前实体无法处理的部分（如预约时间、其他设备操作），只处理当前实体能控制的部分。\n- 设置空调温度时（climate.set_temperature）必须始终带上 hvac_mode 参数，使用当前状态中的模式；如果当前设备状态是 off 则用 cool。不带 hvac_mode 会导致设备关闭。\n- “摇头”是左右摆风的口语化说法，当用户说“摆风”统称（如“停止摆风”“打开摆风”“关闭摆风”）时，同时控制设备的左右摆风和上下摆风时功能。\n【输出要求】\n- 只允许输出控制设备所需要的一个或者多个工具调用。\n- 如果没有可以控制的设备或者可以使用的工具，返回空的工具调用<tool_call>\n</tool_call>。"""


def load_tools(tools_file: str) -> dict:
    """加载工具定义，返回 {tool_name: tool_def} 字典"""
    with open(tools_file, "r", encoding="utf-8") as f:
        tools = json.load(f)
        tools = strip_strings(tools)
    # 检查是否有重复工具
    tool_names = [t["function"]["name"] for t in tools]
    if len(tool_names) != len(set(tool_names)):
        dupes = [name for name in tool_names if tool_names.count(name) > 1]
        raise ValueError(f"工具定义中存在重复工具: {set(dupes)}")
    return {t["function"]["name"]: t for t in tools}


def add_need_retrieval_tools(input_file, tools_file, output_file, all_tools_count=10, seed=42, sheet_name="Sheet1"):
    """
    读取 Excel 和工具定义 JSON，为每行生成 tools 和 need_retrieval_tools 列并输出新 Excel
    Args:                                                                                                                                             
        input_file: 输入 Excel 文件路径（需包含 tool_name 列）                                                                                        
        tools_file: 工具定义 JSON 文件路径                                                                                                            
        output_file: 输出 Excel 文件路径                                                                                                              
        all_tools_count: need_retrieval_tools 中的工具总数                                                                                            
        seed: 随机种子                                                                                                                                
    """
    random.seed(seed)
    df = pd.read_excel(input_file, sheet_name=sheet_name)
    df = strip_df_strings(df)
    # 加载工具定义
    tools_map = load_tools(tools_file)
    # 检查是否有重复工具
    all_tool_names = list(tools_map.keys())
    if len(all_tool_names) != len(set(all_tool_names)):
        raise ValueError("工具定义中存在重复工具")
    all_tool_names = list(dict.fromkeys(all_tool_names))
    need_retrieval_tools_list = []
    tools_list = []
    for index, row in df.iterrows():
        # 解析 tool_name 转成列表
        correct_tool_name = row["tool_name"].strip()
        tools = [correct_tool_name]
        # 检查重复工具
        unique_tools = set()
        for t_name in tools:
            t_name = t_name.strip()
            if t_name in unique_tools:
                raise ValueError(f"第 {index} 行工具 '{t_name}' 重复")
            unique_tools.add(t_name)
        # 加入正确工具
        selected = []
        for t_name in tools:
            t_name = t_name.strip()
            if t_name in all_tool_names:
                selected.append(t_name)
            else:
                raise ValueError(f"第 {index} 行工具 '{t_name}' 在工具定义中未找到")
        # tools 列
        tools_list.append(selected.copy())
        # 随机补充工具
        selected_set = set(selected)
        remain = [name for name in all_tool_names if name not in selected_set]
        need_count = max(0, all_tools_count - len(selected))
        if need_count > 0 and remain:
            sampled = random.sample(remain, min(need_count, len(remain)))
            selected.extend(sampled)
        # 打乱顺序
        random.shuffle(selected)
        need_retrieval_tools_list.append(selected)
    df["tools"] = [json.dumps(t, ensure_ascii=False) for t in tools_list]
    df["need_retrieval_tools"] = [json.dumps(t, ensure_ascii=False) for t in need_retrieval_tools_list]
    df.to_excel(output_file, index=False)
    print(f"已保存: {output_file}")
    print(f"共 {len(df)} 行")
    return df


def validate_and_build(
    row: dict,
    tools_map: dict,
    row_tools_list: list,
    row_tools_json_str: str,
) -> dict:
    """
    强校验并构建训练数据
    
    Args:                                                                                                                                             
        row: Excel 行数据                                                                                                                             
        tools_map: 工具定义字典 {tool_name: tool_def}                                                                                                 
        row_tools_list: 当前行使用的工具定义列表                                                                                                      
        row_tools_json_str: 当前行使用的工具定义 JSON 字符串                                                                                          

    Returns:                                                                                                                                          
        训练数据字典                                                                                                                                  
        
        Raises:                                                                                                                                           
        ValueError: 校验失败时抛出                                                                                                                    
    """
    tool_name = row["tool_name"]
    service_name = row["service_name"]
    service = row["service"]
    service_data_str = row["service_data"]
    query = row["query"]

    # 1. 校验 tool_name 是否存在
    if tool_name not in tools_map:
        raise ValueError(f"tool_name 不存在: {tool_name}")

    tool_def = tools_map[tool_name]
    properties = tool_def["function"]["parameters"]["properties"]

    # 2. 校验 service_name 是否存在
    if service_name not in properties:
        raise ValueError(f"service_name 不存在: {tool_name} -> {service_name}")

    service_def = properties[service_name]
    service_props = service_def["properties"]

    # 3. 校验 service 是否匹配
    expected_service = service_props["service"]["enum"][0]
    if service != expected_service:
        raise ValueError(f"service 不匹配: {tool_name} -> {service_name}, 期望 {expected_service}, 实际 {service}")

    # 4. 解析 service_data
    try:
        service_data = ast.literal_eval(service_data_str)
    except Exception as e:
        raise ValueError(f"service_data 解析失败: {service_data_str}, 错误: {e}")

    # 5. 校验 service_data 参数
    service_data_def = service_props.get("service_data", {})
    service_data_properties = service_data_def.get("properties", {})
    required_params = service_data_def.get("required", [])

    # 5.1 校验必填参数
    for param in required_params:
        if param not in service_data:
            raise ValueError(f"必填参数缺失: {tool_name} -> {service_name} -> {param}")

    # 5.2 校验参数是否在定义中
    for param in service_data.keys():
        if param not in service_data_properties:
            raise ValueError(f"参数不存在: {tool_name} -> {service_name} -> {param}")

    # 6. 构建 assistant 内容
    param_content = json.dumps({"service": service, "service_data": service_data}, ensure_ascii=False)
    assistant_content = f"<tool_call>\n<function={tool_name}>\n<parameter={service_name}>\n{param_content}\n</parameter>\n</function>\n</tool_call>"

    # 7. 构建训练数据
    record = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
            {"role": "assistant", "content": assistant_content},
        ],
        "tools": row_tools_json_str,
    }
    return record


def convert_excel_to_jsonl(
    excel_file: str,
    tools_file: str,
    output_jsonl: str,
    sheet_name: str = "Sheet1"
):
    """
    将 Excel 数据转换为训练数据 JSONL 格式
    
    Args:                                                                                                                                             
        excel_file: 输入 Excel 文件路径                                                                                                               
        tools_file: 工具定义 JSON 文件路径                                                                                                            
        output_jsonl: 输出 JSONL 文件路径                                                                                                             
        
    Raises:                                                                                                                                           
        ValueError: 校验失败时抛出                                                                                                                    
    """
    # 1. 加载工具定义
    tools_map = load_tools(tools_file)

    # 2. 读取 Excel（需包含 need_retrieval_tools 列）
    df = pd.read_excel(excel_file, sheet_name=sheet_name)
    df = strip_df_strings(df)

    if "need_retrieval_tools" not in df.columns:
        raise ValueError("Excel 中缺少 need_retrieval_tools 列，请先调用 add_need_retrieval_tools 生成")

    # 3. 逐行校验并转换
    records = []
    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        # service_data 可能是 dict 或 str
        if isinstance(row_dict.get("service_data"), dict):
            row_dict["service_data"] = str(row_dict["service_data"])

        # 解析当前行的 need_retrieval_tools，构建该行的 tools 列表
        need_retrieval_tools = ast.literal_eval(row_dict["need_retrieval_tools"])
        row_tools_list = []
        for name in need_retrieval_tools:
            if name not in tools_map:
                raise ValueError(f"第 {idx} 行 need_retrieval_tools 中的 '{name}' 在工具定义中未找到")
            row_tools_list.append(tools_map[name])
        row_tools_json_str = json.dumps(row_tools_list, ensure_ascii=False)

        record = validate_and_build(row_dict, tools_map, row_tools_list, row_tools_json_str)
        records.append(record)

    # 4. 写入输出文件
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"转换完成！共 {len(records)} 条数据")
    print(f"输出文件: {output_jsonl}")


def convert_excel_v3_to_jsonl(
    excel_file: str,
    tools_file: str,
    output_jsonl: str,
    sheet_name: str = "训练集V3"
):
    """
    将 V3 格式的 Excel 数据转换为训练数据 JSONL 格式
    """
    # 1. 加载工具定义
    tools_map = load_tools(tools_file)
    # 2. 读取 Excel
    df = pd.read_excel(excel_file, sheet_name=sheet_name)
    df = strip_df_strings(df)

    if "entity_str" not in df.columns:
        raise ValueError("Excel 中缺少 entity_str 列")

    if "need_retrieval_tools" not in df.columns:
        raise ValueError("Excel 中缺少 need_retrieval_tools 列")

    # 3. 逐行校验并转换
    records = []
    for idx, row in df.iterrows():
        row_dict = row.to_dict()

        # 解析 entity_str
        try:
            entity_list = json.loads(row_dict["entity_str"])
        except Exception as e:
            raise ValueError(f"第 {idx} 行 entity_str 解析失败: {e}")

        if not isinstance(entity_list, list) or len(entity_list) == 0:
            raise ValueError(f"第 {idx} 行 entity_str 格式错误")

        # 解析当前行的 need_retrieval_tools，构建该行的 tools 列表
        need_retrieval_tools = ast.literal_eval(row_dict["need_retrieval_tools"])
        row_tools_list = []
        for name in need_retrieval_tools:
            if name not in tools_map:
                raise ValueError(f"第 {idx} 行 need_retrieval_tools 中的 '{name}' 在工具定义中未找到")
            row_tools_list.append(tools_map[name])
        row_tools_json_str = json.dumps(row_tools_list, ensure_ascii=False)

        # 获取 query
        query = row_dict.get("query", "")

        # 构建 assistant 内容（支持多个实体）
        assistant_parts = []
        for entity in entity_list:
            tool_name = entity.get("entityId")
            service = entity.get("service")
            service_data = entity.get("service_data", {})

            # 校验 tool_name 是否存在
            if tool_name not in tools_map:
                raise ValueError(f"第 {idx} 行 entityId 不存在: {tool_name}")

            # 推导 service_name
            service_name = f"{service}_service"

            # 构建参数内容
            param_content = json.dumps({"service": service, "service_data": service_data}, ensure_ascii=False)
            assistant_content = f"<tool_call>\n<function={tool_name}>\n<parameter={service_name}>\n{param_content}\n</parameter>\n</function>\n</tool_call>"
            assistant_parts.append(assistant_content)

        # 合并所有实体的 assistant 内容
        combined_assistant = "\n".join(assistant_parts)

        # 构建训练数据
        record = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
                {"role": "assistant", "content": combined_assistant},
            ],
            "tools": row_tools_json_str,
        }
        records.append(record)

    # 4. 写入输出文件
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"转换完成！共 {len(records)} 条数据")
    print(f"输出文件: {output_jsonl}")