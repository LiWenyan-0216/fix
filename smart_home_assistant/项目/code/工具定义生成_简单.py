import json

import pandas as pd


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
        tool_description = (
                f"设备功能：" + str({"friendlyName": device['friendlyName'], "labels": device['labels']}) + "\n" +
                f"所需实体：" + str({"attributes": device['attributes']}) + "\n" +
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


if __name__ == "__main__":
    attach_services_list(
        devices_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260730/yoyo-smart-home-devices-list.json",
        services_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260730/domain_260727.json",
        output_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260730/with_services/yoyo-smart-home-devices-list_with_services_261222.json",
    )
