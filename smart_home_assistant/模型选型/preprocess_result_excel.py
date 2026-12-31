"""
预处理 Excel 结果文件，将 result 列的 OpenAI tool_calls 格式转换为 JS 对象字面量格式
"""

import json
import pandas as pd
import sys


def convert_tool_calls(raw):
    """
    将标准 OpenAI tool_calls JSON 数组转为 HA JS 对象字面量列表。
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
    """处理 Excel 文件"""
    if output_path is None:
        output_path = input_path.replace(".xlsx", "_processed.xlsx")

    df = pd.read_excel(input_path)

    # 处理 result 列
    processed_results = []
    for idx, row in df.iterrows():
        result = row.get("result", "")
        converted = convert_tool_calls(result)
        processed_results.append(converted)

    # 添加转换后的列
    df["result_converted"] = processed_results

    # 保存
    df.to_excel(output_path, index=False)
    print(f"已处理: {input_path} → {output_path}")
    print(f"共 {len(df)} 行数据")

    # 打印前几行示例
    print("\n转换示例:")
    for idx, row in df.head(3).iterrows():
        print(f"\n--- 第{idx}行 ---")
        print(f"原始 result: {row.get('result', '')[:100]}...")
        print(f"转换后: {row.get('result_converted', '')}")

    return df


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python preprocess_result_excel.py <input.xlsx> [output.xlsx]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None

    process_excel(input_path, output_path)
