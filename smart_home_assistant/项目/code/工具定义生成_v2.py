import json
import os

import pandas as pd


def strip_strings(obj):
    """
    递归地对 JSON 数据中所有 string 类型做 strip()，并把连续空白压成单个空格
    """
    if isinstance(obj, str):
        return ' '.join(obj.split())
    elif isinstance(obj, list):
        return [strip_strings(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: strip_strings(v) for k, v in obj.items()}
    else:
        return obj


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


def find_common_fields(json_file_path):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        data = strip_strings(data)
    if not isinstance(data, list) or not data:
        return []
    common_fields = list(data[0].keys())
    for item in data[1:]:
        if isinstance(item, dict):
            common_fields = [key for key in common_fields if key in item]
    return common_fields


def get_top_level_fields(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        data = strip_strings(data)
    fields = []
    seen = set()

    def add_field(key):
        if key not in seen:
            seen.add(key)
            fields.append(key)

    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                for key in item.keys():
                    add_field(key)
    elif isinstance(data, dict):
        for key in data.keys():
            add_field(key)
    return fields


def attach_services_list(
        devices_file: str,
        services_file: str,
        output_file: str
):
    """
    根据 device.domain
    给每个设备挂载 tool_api
    """
    # 读取设备列表
    with open(devices_file, "r", encoding="utf-8") as f:
        devices = json.load(f)
        devices = strip_strings(devices)
    # 读取 service 配置
    with open(services_file, "r", encoding="utf-8") as f:
        services_map = json.load(f)
        services_map = strip_strings(services_map)
    # 关联
    for device in devices:
        entity_id = device["entityId"]
        domain = device["domain"]
        attributes = device.get("attributes", {})
        if not domain or not domain.strip():
            raise ValueError(f"设备缺少 domain: {device}")
        if domain not in services_map:
            raise ValueError(f"services 配置不存在 domain: {domain}")
        domain_services = services_map[domain]
        services = domain_services["services"]

        # 收集所有 service
        all_services_properties = {}

        for service in services:
            domain_service = service["service"]
            domain_description = service["description"]
            if not domain_service:
                raise ValueError(f"{domain} 存在空 service")
            if not domain_description:
                raise ValueError(f"{domain} 存在空 description")
            # 构造 service 和 service_data
            service_item = {
                "type": "string",
                "enum": [domain_service],
                "description": domain_description
            }
            # 补全：用于存储该 service 下的所有参数 properties
            domain_params_properties = {}
            # 补全：用于记录必填项
            required_params = []
            domain_params = service.get("params", [])
            if domain_params:
                for domain_param in domain_params:
                    # 前三个是每个都会有的，没有就应该报错
                    domain_param_name = domain_param["name"]
                    domain_param_description = domain_param["description"]
                    domain_param_kind = domain_param["kind"]
                    domain_param_required = domain_param.get("required", False)
                    domain_param_enum = domain_param.get("enum", [])
                    domain_param_enum_attr = domain_param.get("enumAttr", None)
                    domain_param_min = domain_param.get("min", None)
                    domain_param_max = domain_param.get("max", None)
                    domain_param_length = domain_param.get("length", None)
                    domain_param_items = domain_param.get("items", {})
                    # 处理 enumAttr：从设备 attributes 获取实际枚举值
                    if domain_param_enum_attr:
                        if domain_param_enum_attr not in attributes:
                            print(f"警告：设备 [{entity_id}] 的 attributes 中不存在 {domain_param_enum_attr}，使用默认 type")
                            # 不回退到 "enum"，保持原来的 kind 或设为 "string"
                            if domain_param_kind == "enum":
                                domain_param_kind = "string"
                        else:
                            actual_enum_list = attributes[domain_param_enum_attr]
                            if not isinstance(actual_enum_list, list):
                                raise ValueError(f"设备 [{entity_id}] 的 attributes.{domain_param_enum_attr} 不是列表")
                            # 根据枚举列表中的数据类型确定 type
                            if actual_enum_list:
                                first_elem = actual_enum_list[0]
                                if isinstance(first_elem, bool):
                                    domain_param_kind = "boolean"
                                elif isinstance(first_elem, int):
                                    domain_param_kind = "integer"
                                elif isinstance(first_elem, float):
                                    domain_param_kind = "number"
                                else:
                                    domain_param_kind = "string"
                                domain_param_enum = actual_enum_list
                            else:
                                # 空列表，保持原 kind 或设为 string
                                if domain_param_kind == "enum":
                                    domain_param_kind = "string"
                    # 处理直接 enum 列表：从 enum 列表元素类型推断 type（无 enumAttr 时）
                    elif domain_param_kind == "enum":
                        if domain_param_enum:
                            first_elem = domain_param_enum[0]
                            if isinstance(first_elem, bool):
                                domain_param_kind = "boolean"
                            elif isinstance(first_elem, int):
                                domain_param_kind = "integer"
                            elif isinstance(first_elem, float):
                                domain_param_kind = "number"
                            else:
                                domain_param_kind = "string"
                        else:
                            domain_param_kind = "string"
                    # 构造 final_description
                    final_description = domain_param_description
                    if domain_param_required:
                        final_description = final_description + "\n必填"
                        required_params.append(domain_param_name)  # 记录必填项
                    if domain_param_enum:
                        final_description = final_description + f"\n可选枚举值：{domain_param_enum}"
                    if domain_param_min is not None:
                        final_description = final_description + f"\n最小值：{domain_param_min}"
                    if domain_param_max is not None:
                        final_description = final_description + f"\n最大值：{domain_param_max}"
                    if domain_param_length is not None:
                        final_description = final_description + f"\n domain_param_length：{domain_param_length}"
                    if domain_param_items:
                        final_description = final_description + f"\n domain_param_items：{domain_param_items}"
                    # 构造参数 schema
                    domain_params_properties[domain_param_name] = {
                        "type": domain_param_kind,
                        "description": final_description,
                    }
                    if domain_param_enum:
                        domain_params_properties[domain_param_name]["enum"] = domain_param_enum
            service_data_item = {
                "type": "object",
                "properties": domain_params_properties,
                "required": required_params,
                "additionalProperties": False
            }
            # 构造 new_item，包含 type、properties、required、additionalProperties
            new_item = {
                "type": "object",
                "properties": {
                    "service": service_item,
                    "service_data": service_data_item
                },
                "additionalProperties": False
            }
            # 外层 required：service 始终必填，service_data 视内部是否有必填参数
            if required_params:
                new_item["required"] = ["service", "service_data"]
            else:
                new_item["required"] = ["service"]
            # 收集到字典中，key 为 {service_name}_service
            service_key = f"{domain_service}_service"
            all_services_properties[service_key] = new_item
        # 设备功能：功能概括 + 注意事项（labels 非空才保留）
        func_summary = {"功能概括": ' '.join(device['friendlyName'].split())}
        if device.get('labels'):
            func_summary["注意事项"] = device['labels']
        tool_description = (
                f"设备功能：" + str(func_summary) + "\n" +
                f"状态：{device['state'].strip() if device['state'] is not None and device['state'].strip() else '无'}\n"
                f"单位：{device['unit'].strip() if device['unit'] is not None and device['unit'].strip() else '无'}\n"
                f"领域：{device['domain'].strip() if device['domain'] is not None and device['domain'].strip() else '无'}\n"
                f"位置：{device['areaName'].strip() if device['areaName'] is not None and device['areaName'].strip() else '无'}\n"
                f"制造商：{device['manufactureName'].strip() if device['manufactureName'] is not None and device['manufactureName'].strip() else '无'}\n"
                f"设备类型：{device['deviceClass'].strip() if device['deviceClass'] is not None and device['deviceClass'].strip() else '无'}"
                + (f"\n预设模式：{device['presetModes']}" if device.get("presetModes") else "")
                + (f"\n可选项：{device['options']}" if device.get("options") else "")
                + (f"\n范围：{device['range']}" if device.get("range") else "")
                + (f"\n温度：{device['temperature']}" if device.get("temperature") is not None else "")
                + f"\n参考属性：" + str({"attributes": device['attributes']})
        )
        # 挂载 tool_api 到设备
        device["tool_api"] = {
            "type": "function",
            "function": {
                "name": entity_id,
                "description": tool_description,
                "parameters": {
                    "type": "object",
                    "properties": all_services_properties,
                    "additionalProperties": False
                }
            }
        }
    # 输出
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(devices, f, ensure_ascii=False, indent=2)
    print(f"已保存: {output_file}")
    print(f"共 {len(devices)} 个设备")


def split_function_to_jsonl(input_file_path, output_file_path):
    """
    将 JSON 文件中每个 function 的多个一级参数拆分成多个 JSON，
    每个 JSON 只保留一个一级参数，输出为 JSONL 格式
    参数:
        input_file_path (str): 输入 JSON 文件路径
        output_file_path (str): 输出 JSONL 文件路径
    """
    # 读取 JSON 文件
    with open(input_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        data = strip_strings(data)
    # 打开输出文件，逐行写入
    with open(output_file_path, 'w', encoding='utf-8') as out_f:
        for item in data:
            # 检查是否是有效的 function 结构
            if item.get('type') != 'function' or 'function' not in item:
                raise ValueError(f"非法的 function 结构")
            func = item['function']
            # 检查是否有 parameters 和 properties
            if 'parameters' not in func or 'properties' not in func['parameters']:
                raise ValueError(f"非法的 parameters 和 properties 结构")
            properties = func['parameters']['properties']
            # 遍历每个一级参数
            for key, value in properties.items():
                # 创建新的 function 对象，只保留当前一级参数
                new_func = {
                    'name': func['name'],
                    'description': func['description'],
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            key: value
                        },
                        'required': func['parameters'].get('required', []),
                        'additionalProperties': func['parameters']['additionalProperties']
                    }
                }
                # 创建新的顶层对象
                new_item = {
                    'type': 'function',
                    'function': new_func
                }
                # 写入 JSONL（每行一个 JSON 对象）
                out_f.write(json.dumps(new_item, ensure_ascii=False) + '\n')
    print(f"处理完成！结果已保存到: {output_file_path}")


def extract_tool_api(input_path, output_path=None):
    """
    从设备列表 JSON 中提取所有 tool_api。

    Args:
        input_path: 输入 JSON 路径（列表，每个元素含 tool_api 字段）
        output_path: 输出 JSON 路径，默认在输入同目录生成 smart_home_tool_api_*.json
    """
    with open(input_path, "r", encoding="utf-8") as f:
        devices = json.load(f)

    if not isinstance(devices, list):
        raise ValueError(f"输入不是列表: {type(devices).__name__}")

    tool_apis = []
    for i, device in enumerate(devices):
        if not isinstance(device, dict):
            raise ValueError(f"第 {i} 个元素不是 dict: {device!r}")
        if "tool_api" not in device:
            raise ValueError(f"第 {i} 个元素缺少 tool_api 字段: entityId={device.get('entityId')}")

        tool_api = device["tool_api"]
        # 校验 tool_api 基本结构
        if not isinstance(tool_api, dict) or "function" not in tool_api:
            raise ValueError(f"第 {i} 个元素 tool_api 结构异常: {tool_api!r}")
        name = tool_api["function"].get("name", "")
        if not name:
            raise ValueError(f"第 {i} 个元素 tool_api 缺少 function.name")

        tool_apis.append(tool_api)

    # 校验 function.name 无重复
    names = [t["function"]["name"] for t in tool_apis]
    dupes = [n for n in names if names.count(n) > 1]
    if dupes:
        raise ValueError(f"function.name 存在重复: {set(dupes)}")

    if output_path is None:
        # 从文件名里提取日期后缀（如 _261222），生成 smart_home_tool_api_<日期>.json
        stem = os.path.splitext(os.path.basename(input_path))[0]
        if "_with_services_" in stem:
            date = stem.rsplit("_with_services_", 1)[-1]
            output_name = f"smart_home_tool_api_{date}.json"
        else:
            output_name = "smart_home_tool_api.json"
        output_path = os.path.join(os.path.dirname(input_path), output_name)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tool_apis, f, ensure_ascii=False, indent=2)

    print(f"完成：共 {len(tool_apis)} 个 tool_api")
    print(f"输入: {input_path}")
    print(f"输出: {output_path}")
    return output_path


if __name__ == "__main__":
    # 1. 设备清单 + 领域服务配置 -> with_services
    with_services_path = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260730/with_services/yoyo-smart-home-devices-list_with_services_261222.json"
    attach_services_list(
        devices_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260730/yoyo-smart-home-devices-list.json",
        services_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260730/domain_260727.json",
        output_file=with_services_path,
    )

    # 2. with_services -> 纯 function 列表
    tool_api_path = extract_tool_api(with_services_path)

    # 3. 纯 function 列表 -> 拆分 jsonl（每行一个 service）
    split_function_to_jsonl(
        tool_api_path,
        os.path.splitext(tool_api_path)[0] + "_split.jsonl",
    )
