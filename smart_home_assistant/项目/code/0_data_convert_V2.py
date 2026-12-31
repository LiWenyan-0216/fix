"""
数据转换脚本：将 Excel 数据转换为训练数据 JSONL 格式
"""
import json
import ast
import random
import pandas as pd
from util import *
import os
from prompt import *

SYSTEM_PROMPT = SYSTEM_PROMPT_V4

def load_tools(tools_file: str) -> dict:
    """作用：加载工具定义 JSON，返回 {tool_name: tool_def} 字典，并校验无重复工具。"""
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
    作用：读取 Excel 和工具定义 JSON，为每行生成 tools 和 need_retrieval_tools 列并输出新 Excel。
        若输入无 entity_str 列且含 tool_name/service_name/service/service_data 列，则同时生成 entity_str 列。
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

    # 无 entity_str 列且含 tool_name/service_name/service/service_data 列时，
    # 自动生成 entity_str 列（entityId=tool_name，domain=tool_name 的 '.' 前缀）
    if "entity_str" not in df.columns and {"tool_name", "service_name", "service", "service_data"}.issubset(df.columns):
        def create_entity_str(row):
            tool_name = str(row["tool_name"]).strip()
            domain = tool_name.split(".")[0] if "." in tool_name else ""
            # 解析 service_data：str（单引号/双引号字典）或 dict，非法/空则 {}
            raw_sd = row["service_data"]
            if isinstance(raw_sd, str):
                try:
                    service_data = ast.literal_eval(raw_sd)
                except Exception:
                    service_data = {}
            elif isinstance(raw_sd, dict):
                service_data = raw_sd
            else:
                service_data = {}
            # service：空/NaN 置 ""
            service = row["service"]
            if service is None or (not isinstance(service, str) and pd.isna(service)):
                service = ""
            else:
                service = str(service).strip()
            entity = {
                "entityId": tool_name,
                "domain": domain,
                "service": service,
                "service_data": service_data,
            }
            return json.dumps([entity], ensure_ascii=False)

        df["entity_str"] = df.apply(create_entity_str, axis=1)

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
    作用：强校验单行数据（工具/服务/参数与定义一致），并构建一条训练数据。
    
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
    作用：将含 tool_name/service_name/service/service_data 列的 Excel 转换为训练数据 JSONL。
    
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
    作用：将 V3 格式 Excel（含 entity_str/need_retrieval_tools 列）转换为训练数据 JSONL，支持多实体。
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
            raise ValueError(f"第 {idx} 行 entity_str 解析失败:{row_dict['entity_str']}，具体报错：{e}")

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
        query = row_dict["user"]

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


def _is_empty_cell(value):
    """作用：判断单元格是否为空（None / NaN / 空字符串 / 空白字符串）。"""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, float):
        return bool(pd.isna(value))
    return False


def _parse_list_string(value, row_idx, col_name):
    """
    作用：把「列表格式字符串」解析为 list。

    - None / 数值 NaN 返回 None（由调用方决定是否报错）；
    - 空字符串 / 空白字符串返回 None；
    - 已经是 list 直接返回；
    - 解析失败或结果不是 list 时抛 ValueError。
    """
    if value is None:
        return None
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            parsed = ast.literal_eval(s)
        except Exception as e:
            raise ValueError(
                f"第 {row_idx} 行列 {col_name!r} 无法解析为列表：{value!r}，错误：{e}"
            )
        if not isinstance(parsed, list):
            raise ValueError(
                f"第 {row_idx} 行列 {col_name!r} 解析结果不是列表：{value!r}"
            )
        return parsed
    if isinstance(value, float) and pd.isna(value):
        return None
    raise ValueError(
        f"第 {row_idx} 行列 {col_name!r} 的值类型不支持："
        f"{type(value).__name__} = {value!r}"
    )

def mgr_convert_multi_entity_v1(
    source_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr-多操作-2类-v1.xlsx",
    target_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr-多操作-2类-v1_converted.xlsx",
    source_sheet_name="多操作-2类",
    tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    retrieval_tools_size=20,
    seed=42,
):
    """
    作用：将「多实体语料」Excel 转换为带 data_source / user / tools / entity_str 列的格式。

    源数据约定：
    - entity_id / domain / service 三列为「列表格式字符串」，长度相等且一一对应
      （entity_id[n] / domain[n] / service[n] 对应同一个实体）。
    - 其余参数列为「列表格式字符串」或空值；为列表时长度必须与 entity_id 相等，
      且按位置一一对应；某位置为 None 表示该实体未用到该参数。
    - 若存在 dialog_id 列则沿用，否则用行号新造一列。

    输出列（在保留原列的基础上追加）：
    - data_source = 文件名去掉后缀 - sheet_name
    - user        = query 列
    - tools       = entity_id 列
    - entity_str  = entity_id / domain / service / 各参数列合并成
      [{"entityId":..., "domain":..., "service":..., "service_data":{...}}, ...]
    - need_retrieval_tools = 本行全部正例 entityId + 从全量工具中随机抽取的负例，
      共 retrieval_tools_size 个，随机打乱（参照 add_need_retrieval_tools 逻辑）。
    """
    random.seed(seed)

    # ---------- 1. 读取源文件 ----------
    df = pd.read_excel(source_path, sheet_name=source_sheet_name)
    df = strip_df_strings(df)

    # ---------- 2. 检查目标新列是否已存在（避免覆盖） ----------
    new_cols = ["data_source", "user", "tools", "entity_str", "need_retrieval_tools"]
    existed = [c for c in new_cols if c in df.columns]
    if existed:
        raise ValueError(
            f"源 Excel 中已存在以下列，为避免覆盖请先删除或改名：{existed}"
        )

    # ---------- 3. dialog_id：有则沿用，无则用行号新造 ----------
    if "dialog_id" not in df.columns:
        df.insert(0, "dialog_id", range(1, len(df) + 1))

    # 固定标识列（非参数列）
    meta_cols = {"dialog_id", "query", "类别", "entity_id", "domain", "service"}
    param_cols = [c for c in df.columns if c not in meta_cols]

    # ---------- 4. 逐行转换 ----------
    # 全量工具 entityId，作为 need_retrieval_tools 的负例候选池
    all_entity_ids = list(load_tools(tools_file).keys())

    entity_str_list = []
    need_retrieval_tools_list = []
    for idx, row in df.iterrows():
        # 4.1 解析 entity_id / domain / service
        entity_ids = _parse_list_string(row["entity_id"], idx, "entity_id")
        domains = _parse_list_string(row["domain"], idx, "domain")
        services = _parse_list_string(row["service"], idx, "service")

        # 4.2 三列不为空且长度相等
        for name, lst in (
            ("entity_id", entity_ids),
            ("domain", domains),
            ("service", services),
        ):
            if lst is None or len(lst) == 0:
                raise ValueError(
                    f"第 {idx} 行列 {name!r} 为空：{row[name]!r}"
                )

        n_entities = len(entity_ids)
        if not (len(domains) == n_entities and len(services) == n_entities):
            raise ValueError(
                f"第 {idx} 行 entity_id/domain/service 长度不一致："
                f"entity_id={len(entity_ids)}, domain={len(domains)}, service={len(services)}"
            )

        # 4.3 每个元素都不为空字符串
        for name, lst in (
            ("entity_id", entity_ids),
            ("domain", domains),
            ("service", services),
        ):
            for i, item in enumerate(lst):
                if item is None or (isinstance(item, str) and not item.strip()):
                    raise ValueError(
                        f"第 {idx} 行列 {name!r} 第 {i} 个元素为空：{lst!r}"
                    )

        # 4.4 解析参数列：空值跳过；为列表字符串则校验长度与 entity_id 一致
        param_lists = {}
        for col in param_cols:
            v = row[col]
            if _is_empty_cell(v):
                continue
            lst = _parse_list_string(v, idx, col)
            if lst is None:
                continue
            if len(lst) != n_entities:
                raise ValueError(
                    f"第 {idx} 行列 {col!r} 长度 {len(lst)} 与 entity_id 长度 {n_entities} 不一致"
                )
            param_lists[col] = lst

        # 4.5 用 zip 按位置组装 entity_str
        entities = []
        for i in range(n_entities):
            service_data = {}
            for col, lst in param_lists.items():
                val = lst[i]
                if val is None:
                    continue
                if isinstance(val, str):
                    val = val.strip()
                service_data[col] = val
            entities.append({
                "entityId": entity_ids[i],
                "domain": domains[i],
                "service": services[i],
                "service_data": service_data,
            })
        entity_str_list.append(json.dumps(entities, ensure_ascii=False))

        # 生成 need_retrieval_tools：正例 entityId + 全量中随机抽取的负例，打乱
        labels = list(dict.fromkeys(entity_ids))
        labels_set = set(labels)
        remain = [eid for eid in all_entity_ids if eid not in labels_set]
        need_count = max(0, retrieval_tools_size - len(labels))
        selected = labels.copy()
        if need_count > 0 and remain:
            sampled = random.sample(remain, min(need_count, len(remain)))
            selected.extend(sampled)
        random.shuffle(selected)
        need_retrieval_tools_list.append(json.dumps(selected, ensure_ascii=False))

    # ---------- 5. 生成新列 ----------
    stem = os.path.splitext(os.path.basename(source_path))[0]
    data_source = f"{stem}-{source_sheet_name}"

    df["data_source"] = data_source
    df["user"] = df["query"]
    df["tools"] = df["entity_id"]
    df["entity_str"] = entity_str_list
    df["need_retrieval_tools"] = need_retrieval_tools_list

    # ---------- 6. 保存 ----------
    df.to_excel(target_path, index=False)
    print(f"转换完成：共处理 {len(df)} 行")
    print(f"  data_source: {data_source}")
    print(f"  输出文件: {target_path}")
    return df


def _find_service_name(func_def, service):
    """作用：在 function 定义中根据 service 值（enum[0]）找到对应的 service_name。"""
    props = func_def.get("parameters", {}).get("properties", {})
    for sn, sd in props.items():
        enum = sd.get("properties", {}).get("service", {}).get("enum", [])
        if enum and enum[0] == service:
            return sn
    return None


def _check_service_data(service_data, service_data_def, row_idx, entity_idx, entity_id, service):
    """作用：校验 service_data 参数是否符合定义（参数名合法 / 必填齐全 / 枚举值合法）。"""
    props = service_data_def.get("properties", {})
    required = service_data_def.get("required", [])

    # 参数名必须在定义中
    for pk in service_data:
        if pk not in props:
            raise ValueError(
                f"第 {row_idx} 行第 {entity_idx} 个实体参数不在定义中: {pk!r} "
                f"(entityId={entity_id!r}, service={service!r}, 定义参数={list(props.keys())})"
            )

    # 必填参数必须齐全
    for pk in required:
        if pk not in service_data:
            raise ValueError(
                f"第 {row_idx} 行第 {entity_idx} 个实体缺少必填参数: {pk!r} "
                f"(entityId={entity_id!r}, service={service!r})"
            )

    # 枚举参数的值必须在枚举中
    for pk, pv in service_data.items():
        param_def = props[pk]
        if "enum" in param_def:
            if pv not in param_def["enum"]:
                raise ValueError(
                    f"第 {row_idx} 行第 {entity_idx} 个实体参数 {pk!r} 值 {pv!r} 不在枚举中 "
                    f"(entityId={entity_id!r}, service={service!r}, 枚举={param_def['enum']})"
                )


def mgr_check_entity_str(
    excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr-多操作-2类-v1_converted.xlsx",
    tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    sheet_name=0,
):
    """
    作用：校验 mgr_convert_multi_entity_v1 输出 Excel 的 entity_str 是否符合工具定义。

    校验项：
    1. entityId 是否存在于工具定义（function.name）；
    2. domain 是否等于 entityId 按 '.' 分割的第一段；
    3. service 是否能匹配到对应 service_name（即存在某个 service 的 enum[0] == service）；
    4. service_data 中的参数名是否在参数定义中；
    5. 必填参数是否齐全；
    6. 若参数定义含 enum，参数值是否在枚举值中。
    """
    # 1. 加载工具定义
    tools_map = load_tools(tools_file)

    # 2. 读取 Excel
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    df = strip_df_strings(df)

    if "entity_str" not in df.columns:
        raise ValueError("Excel 中缺少 entity_str 列")

    # 3. 逐行、逐实体校验
    total_entities = 0
    for idx, row in df.iterrows():
        raw = row["entity_str"]
        try:
            entity_list = json.loads(raw)
        except Exception as e:
            raise ValueError(f"第 {idx} 行 entity_str 解析失败: {raw!r}, 错误: {e}")

        if not isinstance(entity_list, list):
            raise ValueError(f"第 {idx} 行 entity_str 不是列表: {raw!r}")

        for j, entity in enumerate(entity_list):
            total_entities += 1
            entity_id = entity.get("entityId")
            domain = entity.get("domain")
            service = entity.get("service")
            service_data = entity.get("service_data", {})

            # 3.1 entityId 在工具定义中
            if entity_id not in tools_map:
                raise ValueError(
                    f"第 {idx} 行第 {j} 个实体 entityId 不在工具定义中: {entity_id!r}"
                )

            func_def = tools_map[entity_id]["function"]

            # 3.2 domain 校验
            expected_domain = entity_id.split(".")[0] if isinstance(entity_id, str) and "." in entity_id else ""
            if domain != expected_domain:
                raise ValueError(
                    f"第 {idx} 行第 {j} 个实体 domain 不匹配: 实际 {domain!r}, 期望 {expected_domain!r} (entityId={entity_id!r})"
                )

            # 3.3 service 校验
            service_name = _find_service_name(func_def, service)
            if service_name is None:
                raise ValueError(
                    f"第 {idx} 行第 {j} 个实体 service 不在工具定义中: {service!r} (entityId={entity_id!r})"
                )

            # 3.4 service_data 校验
            service_def = func_def["parameters"]["properties"][service_name]
            service_data_def = service_def.get("properties", {}).get("service_data", {})
            _check_service_data(service_data, service_data_def, idx, j, entity_id, service)

    print(f"校验通过：共 {len(df)} 行、{total_entities} 个实体，全部符合工具定义")
    return True


if __name__ == "__main__":
    mgr_convert_multi_entity_v1(
        source_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/多实体语料from-mgr-260827.xlsx",
        target_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/多实体语料_converted_多设备-4类-v2.xlsx",
        source_sheet_name="多设备-4类-v2",
        tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
        retrieval_tools_size=20,
        seed=42,
    )
    mgr_convert_multi_entity_v1(
        source_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/多实体语料from-mgr-260827.xlsx",
        target_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/多实体语料_converted_多操作-2类-v3.xlsx",
        source_sheet_name="多操作-2类-v3",
        tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
        retrieval_tools_size=20,
        seed=42,
    )

    mgr_check_entity_str(
        excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/多实体语料_converted_多操作-2类-v3.xlsx",
        tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
        sheet_name=0,
    )
    mgr_check_entity_str(
        excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/多实体语料_converted_多设备-4类-v2.xlsx",
        tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
        sheet_name=0,
    )


    # mgr_convert_multi_entity_v1(
    #     source_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/多实体语料from-mgr-260827.xlsx",
    #     target_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/多实体语料_converted_同设备-补充.xlsx",
    #     source_sheet_name="同设备-补充",
    #     tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    #     retrieval_tools_size=20,
    #     seed=42,
    # )



    # mgr_check_entity_str(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/冰箱冷藏冷冻_格式转换_260827_转换后.xlsx",
    #     tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    #     sheet_name=0,
    # )

    # add_need_retrieval_tools(
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/训练集V8.xlsx", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json", 
    #     r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/冰箱冷藏冷冻_格式转换_260827.xlsx", 
    #     all_tools_count=20, 
    #     seed=42, 
    #     sheet_name="冰箱冷藏冷冻"
    # )
    # mgr_check_entity_str(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/冰箱冷藏冷冻_格式转换_260827.xlsx",
    #     tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    #     sheet_name=0,
    # )


    # mgr_check_entity_str(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/训练集V7_merged_260825.xlsx",
    #     tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    #     sheet_name="Sheet1",
    # )


    # mgr_convert_multi_entity_v1(
    #     source_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr.xlsx",
    #     target_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr-多设备-4类-v1_converted.xlsx",
    #     source_sheet_name="多设备-4类-v1",
    # )
    # mgr_convert_multi_entity_v1(
    #     source_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr.xlsx",
    #     target_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr-多操作-2类-v2_converted.xlsx",
    #     source_sheet_name="多操作-2类-v2",
    # )
    # mgr_check_entity_str(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr-多设备-4类-v1_converted.xlsx",
    #     tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    #     sheet_name=0,
    # )
    # mgr_check_entity_str(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr-多操作-2类-v2_converted.xlsx",
    #     tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    #     sheet_name=0,
    # )

    # mgr_convert_multi_entity_v1(
    #     source_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr-多操作-2类-v1.xlsx",
    #     target_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr-多操作-2类-v1_converted_3.xlsx",
    #     source_sheet_name="多操作-2类",
    # )
    # mgr_check_entity_str(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/多实体数据处理/多实体语料from-mgr-多操作-2类-v1_converted_3.xlsx",
    #     tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    #     sheet_name=0,
    # )