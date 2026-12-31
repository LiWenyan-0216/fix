import json
import re


def extract_attributes_params(text):
    # 1. 正则匹配：提取 attributes. 后的内容（包含斜杠）
    pattern = r'attributes\.([\w/]+)'
    raw_matches = re.findall(pattern, text)
    # 2. 展开所有参数（处理斜杠分割）
    all_params = []
    for item in raw_matches:
        if '/' in item:
            all_params.extend(item.split('/'))
        else:
            all_params.append(item)
    # 3. 去重处理
    # 使用 dict.fromkeys 可以在去重的同时保留参数在文本中出现的顺序
    unique_params = list(dict.fromkeys(all_params))
    return unique_params


def normalize_description(text):
    # 1. 正则匹配：提取 attributes. 后的内容（包含字母、数字、下划线和斜杠）
    pattern = r'attributes\.([\w/]+)'
    raw_matches = re.findall(pattern, text)
    # 2. 展开所有参数（处理斜杠分割）
    need_normalize_params = []
    for item in raw_matches:
        if '/' in item:
            need_normalize_params.append(item)
    # 去重
    need_normalize_params = list(dict.fromkeys(need_normalize_params))
    # 3. 构造替换字典
    need_normalize_params_dict = {}
    for need_normalize_param in need_normalize_params:
        # 键：attributes.min_temp/max_temp
        # 值：attributes.min_temp ~ attributes.max_temp
        need_normalize_params_dict[f"attributes.{need_normalize_param}"] = "~".join(
            [f"attributes.{split_param}" for split_param in need_normalize_param.split("/") if split_param]
        )
    # 4. 执行替换（核心补全）
    replace_text = text
    for old_key, new_value in need_normalize_params_dict.items():
        replace_text = replace_text.replace(old_key, new_value)
    return replace_text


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
        attributes = device["attributes"]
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
                    # 获取剩余字段
                    extra_fields = {
                        k: v for k, v in domain_param.items() if
                        k not in {"name", "description", "kind", "required", "enum", "enumAttr", "min", "max", "length", "items"}
                    }
                    print(f"{device} 的 {domain} 中剩余字段：{extra_fields}")
                    # 两个方向，从 description 中正则获取 或 从 剩余字段 中获取
                    # 1. 提取描述中的参数
                    description_params = extract_attributes_params(domain_param_description)
                    desc_set = set(description_params)
                    # 2. 提取并校验 extra_fields 的值
                    extra_fields_values = set()
                    for k, v in extra_fields.items():
                        if not isinstance(v, str):  # 确保 value 必须是字符串类型，否则报错
                            raise ValueError(f"校验失败！设备 [{device}] 的 [{domain}] 中 {k} 存在非str类型的value：{v}")
                        extra_fields_values.add(v)
                    # 3. 双向差集校验
                    missing_in_extra = desc_set - extra_fields_values  # 描述有但字段无
                    missing_in_desc = extra_fields_values - desc_set  # 字段有但描述无
                    if missing_in_extra or missing_in_desc:
                        err_msg = f"数据不一致！[{entity_id}] [{domain}] [{domain_service}] [{domain_param_name}] 校验失败："
                        if missing_in_extra: err_msg += f" [描述中多出: {missing_in_extra}]"
                        if missing_in_desc: err_msg += f" [字段中多出: {missing_in_desc}]"
                        raise ValueError(err_msg)
                    print(f"✅ 双向校验通过：{description_params}")
                    all_attribute_params = desc_set | extra_fields_values
                    miss_attribute_params = all_attribute_params - attributes.keys()
                    miss_list = list(miss_attribute_params)
                    if miss_list:
                        raise ValueError(f"[{entity_id}] [{domain}] [{domain_service}] [{domain_param_name}] 校验失败！以下属性在 attributes 中未定义: {miss_list}")
                    # 规范化 description
                    normalized_description = normalize_description(domain_param_description)
                    replaced_description = normalized_description
                    # 建议先按长度降序排序，防止短变量名（如 temp）误替换长变量名（如 min_temp）的一部分
                    sorted_params = sorted(list(all_attribute_params), key=len, reverse=True)
                    for param in sorted_params:
                        # 构造占位符字符串
                        placeholder = f"attributes.{param}"
                        # 从 attributes 字典中取出对应的真实值
                        real_value = attributes[param]
                        # 执行替换，注意将值转为字符串
                        replaced_description = replaced_description.replace(placeholder, str(real_value))
                    # 最终输出
                    print(f"替换完成后的描述：{replaced_description}")
                    final_description = replaced_description
                    if domain_param_required:
                        final_description = final_description + "\n必填"
                        required_params.append(domain_param_name)  # 记录必填项
                    if domain_param_enum:
                        final_description = final_description + f"\n可选枚举值：{domain_param_enum}"
                    if domain_param_min is not None:  # 修正：显式判断 None
                        final_description = final_description + f"\n最小值：{domain_param_min}"
                    if domain_param_max is not None:  # 修正：显式判断 None
                        final_description = final_description + f"\n最大值：{domain_param_max}"
                    if domain_param_length is not None:  # 修正：显式判断 None
                        final_description = final_description + f"\n domain_param_length：{domain_param_length}"
                    if domain_param_items:  # 修正：显式判断 None
                        final_description = final_description + f"\n domain_param_items：{domain_param_items}"

                    # 补全：将处理后的单个参数存入 properties 字典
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

        # 挂载 tool_api 到设备
        device["tool_api"] = {
            "type": "function",
            "function": {
                "name": entity_id,
                "description": f"设备 {entity_id} 的工具定义",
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
        output_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260730/yoyo-smart-home-devices-list_with_services.json",
    )
