"""
数据检查脚本：对 Excel 中的 result 列进行转换和检查
使用 preprocess_tool_calls.py 中的转换逻辑
"""

import json
import pandas as pd
import sys


def convert_tool_calls(raw):
    """
    将标准 OpenAI tool_calls JSON 数组转为 HA JS 对象字面量列表。
    从 /opt/nas/s/cloud-llm/llj/code/preprocess_tool_calls.py 提取

    转换规则:
      function.name  → domain (第一个 "." 之前)  +  entityId ( "." 之后)
      function.arguments  → 解析 JSON，提取 service 和 service_data
    """
    results = []

    if not raw or not isinstance(raw, str):
        return ""

    try:
        calls = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw

    if not isinstance(calls, list):
        return raw

    for c in calls:
        func = c.get("function", {})
        name = func.get("name", "")
        args_str = func.get("arguments", "{}")

        try:
            args = json.loads(args_str) if isinstance(args_str, str) else args_str
        except (json.JSONDecodeError, TypeError):
            args = {}

        # 解析 name: domain.entityId
        parts = name.split(".", 1)
        domain = parts[0]
        entity_id = parts[1] if len(parts) > 1 else name

        # 提取 service 和 service_data
        for svc_key, svc_val in args.items():
            # 添加类型检查，确保 svc_val 是字典
            if not isinstance(svc_val, dict):
                continue

            service = svc_val.get("service", "")
            service_data = svc_val.get("service_data", {})

            if service_data:
                sd_str = json.dumps(service_data, ensure_ascii=False)
            else:
                sd_str = "{}"

            result = (
                '{ entityId:"%s", domain:"%s", service:"%s", service_data:%s }'
                % (entity_id, domain, service, sd_str)
            )
            results.append(result)

    return "\n".join(results) if results else ""


def process_excel(input_path, output_path=None):
    """
    处理 Excel 文件：
    1. 读取 result 列
    2. 应用转换逻辑
    3. 添加新列 result_converted
    4. 保存所有原始列
    """
    if output_path is None:
        output_path = input_path.replace(".xlsx", "_checked.xlsx")

    # 读取 Excel
    df = pd.read_excel(input_path)

    print(f"原始列名: {list(df.columns)}")
    print(f"共 {len(df)} 行数据\n")

    # 转换 result 列
    converted = []
    for idx, row in df.iterrows():
        result = row.get("result", "")
        converted_result = convert_tool_calls(result)
        converted.append(converted_result)

    # 添加新列（保留所有原始列）
    df["result_converted"] = converted

    # 保存（包含所有原始列 + result_converted）
    df.to_excel(output_path, index=False)

    print(f"已处理: {input_path}")
    print(f"输出到: {output_path}")
    print(f"输出列名: {list(df.columns)}")

    # 打印示例
    print("\n转换示例:")
    for idx, row in df.head(3).iterrows():
        print(f"\n--- 第{idx}行 ---")
        print(f"原始 result: {row.get('result', '')[:100]}...")
        print(f"转换后: {row.get('result_converted', '')}")

    return df


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python 数据检查.py <input.xlsx>")
        sys.exit(1)

    input_path = sys.argv[1]
    process_excel(input_path)
