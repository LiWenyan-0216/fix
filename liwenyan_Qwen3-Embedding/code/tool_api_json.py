import json
import os
import pandas as pd
import ast


def extract_enum_values(row, param_name):
    # 检查枚举值字段是否存在且不是 NaN
    if '枚举值' in row and not pd.isna(row['枚举值']):
        try:
            # 解析枚举值字段为 JSON
            enum_values = json.loads(row['枚举值'])
            # 检查所有枚举值是否为字符串类型
            if param_name in enum_values.keys():
                # return list(enum_values[param_name].values())
                return list(enum_values[param_name].keys())
            else:
                print(f"{param_name}没有枚举")
                return None
        except json.JSONDecodeError:
            print(f"识别错误：{param_name}:{row['枚举值']}")
            return None
    else:
        return None


def process_tool_api(file_path, sheet_name='工具api', exclude_tools=None):
    """
    'tools' <class 'str'>
    目标结果：
    {
        "name": "check_weather",
        "description": "天气查询接口，可通过天气类型、地点、时间、季节或应用查询天气、生活指数及异常预警等，支持结果播报。",
        "parameters": {
            "content_type": {
                "type": "enum",
                "enum_type": "string",
                "values": ["日出", "日落", "月升", "月落", "月相信息", "空气湿度", "气压指数", "穿衣指数", "洗车指数", "运动指数", "紫外线指数", "装备指数", "钓鱼指数", "异常天气", "空"],
                "description": "查询的天气类型，如日出、湿度、穿衣、异常天气等，一般天气、温度、雨雪雾风等使用空。"
            },
            "location": {
                "type": "string",
                "description": "查询天气地点。当原文中指定明确地名、模糊地名描述、指代性称呼时使用。"
            },
            "datetime": {
                "type": "string",
                "description": "查询天气时间，当原文指定具体、相对、模糊、明确的时间时使用，可合理微调，禁止相对时间转绝对时间。"
            },
            "season": {
                "type": "string",
                "description": "查询天气季节。当原文中提到季节相关词汇，包括自然季节、季度时使用。"
            },
            "app": {
                "type": "string",
                "description": "查询天气的应用名称。当原文中指定了查询天气应用时使用。"
            }
        },
        "required": ["content_type"]
    }
    """
    # 读取 Excel 文件
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    # 初始化一个空列表来存储转换后的工具数据
    converted_data = []
    # 遍历每一行数据
    for index, row in df.iterrows():
        tool_name = row['tool_en_name'].strip()
        if exclude_tools and tool_name in exclude_tools:
            continue
        tool_description = row['tool_description'].strip()
        parameters_str = row['parameters']
        # 将 parameters 字段解析为字典
        try:
            parameters = json.loads(parameters_str)
        except json.JSONDecodeError:
            print(f"Error parsing parameters for tool {tool_name}")
            continue
        # 解析 parameters 字段
        tool_obj = {}
        tool_obj["name"] = tool_name
        tool_obj["description"] = tool_description
        if parameters:
            required = []
            param_dict = {}
            if not isinstance(parameters, list):
                print(f"{tool_name} parameters 结构错误")
                continue
            for param in parameters:
                param_name = param.get('param_name')
                if not param_name:
                    continue
                param_desc = param.get('param_desc', '')
                param_require = param.get('param_require', '非必选')
                param_enum = extract_enum_values(row, param_name)
                param_type = 'string' if not param_enum else "enum"
                # 根据 param_require 字段确定是否将参数加入 required 列表
                if param_require == '必选':
                    required.append(param_name)

                param_dict[param_name] = {
                    "type": param_type,
                    "description": param_desc
                }
                if param_enum:
                    param_dict[param_name]["enum_type"] = "string"
                    param_dict[param_name]["values"] = param_enum
            tool_obj["parameters"] = param_dict if param_dict else {}
            tool_obj["required"] = required if required else []
        converted_data.append(tool_obj)

    # 将所有工具转换为 JSON 格式
    json_output = json.dumps(converted_data, ensure_ascii=False)
    # 打印结果
    print(json_output)
    return json_output


def get_tools_labels(
        input_path,
        sheet_names,
        domain_col="domain",
        tool_col="tool_en_name",
        dis_col="description",
        parameters_col="parameters",
        required_col="required",
        exclude_tools=None
):
    tools = []
    exclude_tools = set(exclude_tools or [])

    xls = pd.ExcelFile(input_path)

    for sheet_name in sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name)

        for _, row in df.iterrows():
            tool_name = str(row[tool_col]).strip()

            if tool_name in exclude_tools:
                continue

            # ✅ parameters 是 JSON 字符串 → dict
            raw_params = str(row[parameters_col]).strip()
            raw_required = str(row[required_col]).strip()
            # ✅ 统一解析 parameters
            if raw_params in ("", "nan", "None"):
                parameters = {}
            else:
                try:
                    # 优先按 JSON 解析
                    parameters = json.loads(raw_params)
                except Exception:
                    try:
                        # 兜底：Python dict 字符串
                        parameters = ast.literal_eval(raw_params)
                    except Exception:
                        raise ValueError(
                            f"工具 {tool_name} 的 parameters 无法解析：{raw_params}"
                        )

            if raw_required in ("", "nan", "None"):
                required = []
            else:
                try:
                    # 优先按 JSON 解析
                    required = json.loads(raw_required)
                except Exception:
                    try:
                        # 兜底：Python dict 字符串
                        required = ast.literal_eval(raw_required)
                    except Exception:
                        raise ValueError(
                            f"工具 {tool_name} 的 required 无法解析：{raw_required}"
                        )

            tool_info = {
                "name": tool_name,
                "description": str(row[dis_col]).strip(),
                "parameters": parameters,
                "required": required
            }
            tools.append(tool_info)

    return tools


def get_all_tools_labels(configs):
    """
    合并多个 configs 文件，保证工具定义一致性

    规则：
    - tool_name 全局唯一
    """
    all_tools = []
    seen = set()  # tool_en_name

    for config in configs:
        if len(config) == 2:
            input_path, sheet_names = config
            kwargs = {}
        elif len(config) == 3:
            input_path, sheet_names, kwargs = config
        else:
            raise ValueError(f"配置格式错误: {config}")

        # 读取单个 configs 文件
        tools = get_tools_labels(
            input_path=input_path,
            sheet_names=sheet_names,
            **kwargs
        )

        # 做强一致性校验
        for tool in tools:
            tool_name = tool["name"]

            if tool_name in seen:
                raise ValueError(
                    f"检测到重复工具 tool_name：{tool_name}"
                )

            seen.add(tool_name)
            all_tools.append(tool)

    json_output = json.dumps(all_tools, ensure_ascii=False)
    # 打印结果
    print(json_output)
    return json_output


# def tool_api_json(configs, output_file):
#     """
#     生成 jsonl 文件（一行一个 tool）
#     """
#     all_tool_labels = get_all_tools_labels(configs)
#
#     # 确保输出目录存在
#     os.makedirs(os.path.dirname(output_file), exist_ok=True)
#
#     with open(output_file, "w", encoding="utf-8") as f:
#         for tool in all_tool_labels:
#             record = {
#                 "name": tool["tool_name"],
#                 "description": tool["description"],
#                 "parameters": tool["parameters"]
#             }
#             f.write(json.dumps(record, ensure_ascii=False) + "\n")
#
#     print(f"✅ 已生成 jsonl 文件：{output_file}")
#     print(f"✅ 工具数量：{len(all_tool_labels)}")


# =====================================================
# 入口
# =====================================================
if __name__ == '__main__':
    reminder_tools = process_tool_api(r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/提醒垂域新工具api0112.xlsx",
                                      sheet_name='Sheet1', exclude_tools=["not_supported", "control_app"])

    configs = [
        (
            r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/新工具0109.xlsx",
            ["system_control"],
            {
                "domain_col": "domain",
                "tool_col": "tool_en_name",
                "dis_col": "description",
                "parameters_col": "parameters",
                "exclude_tools": ["not_supported", "control_app"]
            }
        )
    ]

    system_control_tools = get_all_tools_labels(configs)

    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/tool_api.jsonl"

    # =====================================================
    # ✅ 合并 + 保存
    # =====================================================

    # JSON 字符串 → Python list
    reminder_list = json.loads(reminder_tools)
    system_control_list = json.loads(system_control_tools)

    # 合并
    all_tools = reminder_list + system_control_list

    # 确保目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 写 jsonl（一行一个 tool）
    with open(output_path, "w", encoding="utf-8") as f:
        for tool in all_tools:
            f.write(json.dumps(tool, ensure_ascii=False) + "\n")

    print(f"✅ 已生成 jsonl 文件：{output_path}")
    print(f"✅ 工具总数：{len(all_tools)}")
