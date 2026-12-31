"""
数据检查脚本：检查 Excel 数据中的 service_name、service、service_data 是否与工具定义匹配

检查逻辑：
1. 检查 tool_name 是否存在于工具定义中
2. 检查 service_name 是否存在于该 tool_name 的 parameters.properties 中
3. 检查 service 是否与工具定义中 service_name.properties.service.enum[0] 一致
4. 解析 service_data（字符串转字典）
5. 检查 service_data 中的必填参数（required）是否都存在
6. 检查 service_data 中的参数是否都在工具定义的 service_data.properties 中

工具定义结构：
tools.json -> [tool] -> function -> name (tool_name)
                              -> parameters -> properties -> {service_name}
                                                          -> properties -> service -> enum -> [service]
                                                                     -> service_data -> properties -> {param1, param2, ...}
                                                                                  -> required -> [param1, ...]
"""
import json
import json5
import pandas as pd
from util import strip_strings, strip_df_strings


def load_tools(tools_file: str) -> dict:
    """加载工具定义，返回 {tool_name: tool_def} 字典"""
    with open(tools_file, "r", encoding="utf-8") as f:
        tools = json.load(f)
        tools = strip_strings(tools)
    return {t["function"]["name"]: t for t in tools}


def check_data(excel_file: str, tools_file: str,sheet_name="Sheet1"):
    """
    检查 Excel 数据中的 service_name、service、service_data 是否与工具定义匹配

    Args:
        excel_file: Excel 文件路径
        tools_file: 工具定义 JSON 文件路径
    """
    # 加载工具定义
    tools_map = load_tools(tools_file)
    print(f"加载工具定义: {len(tools_map)} 个工具")

    # 读取 Excel
    df = pd.read_excel(excel_file,sheet_name=sheet_name)
    df = strip_df_strings(df)
    print(f"读取 Excel: {len(df)} 行数据")
    print()

    errors = []
    warnings = []

    for idx, row in df.iterrows():
        tool_name = row["tool_name"]
        service_name = row["service_name"]
        service = row["service"]
        service_data_str = row["service_data"]
        query = row["query"]

        # 1. 检查 tool_name 是否存在
        if tool_name not in tools_map:
            errors.append(f"第 {idx} 行: tool_name '{tool_name}' 不存在于工具定义中")
            continue

        tool_def = tools_map[tool_name]
        properties = tool_def["function"]["parameters"]["properties"]

        # 2. 检查 service_name 是否存在
        if service_name not in properties:
            errors.append(f"第 {idx} 行: service_name '{service_name}' 不存在于 {tool_name} 中，可用: {list(properties.keys())}")
            continue

        service_def = properties[service_name]
        service_props = service_def["properties"]

        # 3. 检查 service 是否匹配
        expected_service = service_props["service"]["enum"][0]
        if service != expected_service:
            errors.append(f"第 {idx} 行: service 不匹配，期望 '{expected_service}'，实际 '{service}'")

        # 4. 解析 service_data
        try:
            service_data = json5.loads(service_data_str)
        except Exception as e:
            errors.append(f"第 {idx} 行: service_data 解析失败: {service_data_str}, 错误: {e}")
            continue

        # 5. 检查 service_data 参数
        service_data_def = service_props.get("service_data", {})
        service_data_properties = service_data_def.get("properties", {})
        required_params = service_data_def.get("required", [])

        # 5.1 检查必填参数
        for param in required_params:
            if param not in service_data:
                errors.append(f"第 {idx} 行: 必填参数 '{param}' 缺失，service_data: {service_data}")

        # 5.2 检查参数是否在定义中
        for param in service_data.keys():
            if param not in service_data_properties:
                errors.append(f"第 {idx} 行: 参数 '{param}' 不存在于 {tool_name}.{service_name}.service_data 中，可用: {list(service_data_properties.keys())}")

    # 输出结果
    print("=" * 60)
    if errors:
        print(f"发现 {len(errors)} 个错误:")
        for e in errors:
            print(f"  [ERROR] {e}")
    else:
        print("检查通过！所有数据与工具定义匹配。")

    if warnings:
        print(f"\n发现 {len(warnings)} 个警告:")
        for w in warnings:
            print(f"  [WARN] {w}")

    print("=" * 60)
    return len(errors) == 0


def check_entity_model_match(excel_file: str, output_file: str, sheet_name: str = "Sheet1"):
    """
    检查"实体"和"模型输出"两列的匹配情况

    Args:
        excel_file: 输入 Excel 文件路径
        output_file: 输出 Excel 文件路径
        sheet_name: 工作表名称
    """
    # 读取 Excel
    df = pd.read_excel(excel_file, sheet_name=sheet_name)
    df = strip_df_strings(df)
    print(f"读取 Excel: {len(df)} 行数据")

    def parse_entity_str(s):
        """解析实体字符串为字典"""
        try:
            # 使用 json5 解析（支持无引号的key）
            return json5.loads(s)
        except Exception as e:
            raise ValueError(f"解析失败: {s}, 错误: {e}")

    def compare_entities(expected_str, actual_str):
        """
        比较两个实体字符串，返回错误原因列表
        """
        # 先判断是否完全相等
        if expected_str.strip() == actual_str.strip():
            return "正确", []

        # 解析两个实体
        try:
            expected = parse_entity_str(expected_str)
            actual = parse_entity_str(actual_str)
        except Exception as e:
            return "解析错误", [str(e)]

        errors = []

        # 比较 entityId
        if expected.get("entityId") != actual.get("entityId"):
            errors.append(f"设备id错误: 期望 {expected.get('entityId')}, 实际 {actual.get('entityId')}")

        # 比较 domain
        if expected.get("domain") != actual.get("domain"):
            errors.append(f"设备类型错误: 期望 {expected.get('domain')}, 实际 {actual.get('domain')}")

        # 比较 service
        if expected.get("service") != actual.get("service"):
            errors.append(f"服务错误: 期望 {expected.get('service')}, 实际 {actual.get('service')}")

        # 比较 service_data
        expected_data = expected.get("service_data", {})
        actual_data = actual.get("service_data", {})

        if expected_data != actual_data:
            data_errors = []

            # 检查参数名称
            expected_keys = set(expected_data.keys())
            actual_keys = set(actual_data.keys())

            missing_keys = expected_keys - actual_keys
            extra_keys = actual_keys - expected_keys

            if missing_keys:
                data_errors.append(f"缺少参数: {missing_keys}")
            if extra_keys:
                data_errors.append(f"多余参数: {extra_keys}")

            # 检查共同参数的值
            common_keys = expected_keys & actual_keys
            for key in common_keys:
                if expected_data[key] != actual_data[key]:
                    data_errors.append(f"参数 {key} 的值错误: 期望 {expected_data[key]}, 实际 {actual_data[key]}")

            if data_errors:
                errors.append(f"参数错误: {'; '.join(data_errors)}")

        # 判断结果
        if errors:
            return "错误", errors
        else:
            return "正确", []

    # 添加错误原因列
    error_reasons = []
    error_details = []

    for idx, row in df.iterrows():
        entity_str = str(row.get("实体", ""))
        model_output = str(row.get("模型输出", ""))

        result, errors = compare_entities(entity_str, model_output)
        error_reasons.append(result)

        if errors:
            error_details.append("; ".join(errors))
        else:
            error_details.append("")

    df["错误原因"] = error_reasons
    df["错误详情"] = error_details

    # 保存结果
    df.to_excel(output_file, index=False)

    # 统计
    correct_count = sum(1 for r in error_reasons if r == "正确")
    error_count = sum(1 for r in error_reasons if r == "错误")
    parse_error_count = sum(1 for r in error_reasons if r == "解析错误")

    print(f"\n检查结果:")
    print(f"  正确: {correct_count} 行")
    print(f"  错误: {error_count} 行")
    print(f"  解析错误: {parse_error_count} 行")
    print(f"\n结果已保存到: {output_file}")

    return df


if __name__ == "__main__":
    excel_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/mgr数据-epoch3.xlsx"
    tools_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json"
    check_data(excel_file, tools_file, sheet_name="Sheet1")
    excel_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/service_data不为空-epoch3.xlsx"
    tools_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json"
    check_data(excel_file, tools_file, sheet_name="Sheet1")

    # excel_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/data_gen/smart_home_tool_api_260803_diff_data_12.xlsx"
    # tools_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json"
    # check_data(excel_file, tools_file, sheet_name="Sheet1")

    # 检查实体和模型输出匹配情况
    # input_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260804/mgr_data_check_result/实验记录-mgr数据-两个lora模型-mgr数据-epoch2.xlsx"
    # output_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260804/mgr_data_check_result/实验记录-mgr数据-两个lora模型-mgr数据-epoch2_checked.xlsx"
    # check_entity_model_match(input_file, output_file)