"""
工具函数：将 CSV 中 arguments 为 dict 的格式转换为 preprocess_tool_calls.py 需要的字符串格式

输入格式:
  [{"type": "function", "function": {"name": "switch.xxx", "arguments": {"turn_on_service": {"service": "turn_on", "service_data": {}}}}}]

输出格式:
  [{"type": "function", "function": {"name": "switch.xxx", "arguments": "{\"turn_on_service\":{\"service\":\"turn_on\",\"service_data\":{}}}"}}]
"""

import json
import csv
import sys


def convert_arguments_to_string(raw_json_str):
    """
    将 arguments 从 dict 转为 JSON 字符串。

    输入: '[{"type":"function","function":{"name":"switch.xxx","arguments":{"turn_on_service":{"service":"turn_on"}}}}]'
    输出: '[{"type":"function","function":{"name":"switch.xxx","arguments":"{\\"turn_on_service\\":{\\"service\\":\\"turn_on\\"}}"}}]'
    """
    try:
        tool_calls = json.loads(raw_json_str)
    except (json.JSONDecodeError, TypeError):
        return raw_json_str

    if not isinstance(tool_calls, list):
        return raw_json_str

    converted = []
    for tc in tool_calls:
        if "function" not in tc:
            converted.append(tc)
            continue

        func = tc["function"]
        name = func.get("name", "")
        arguments = func.get("arguments", {})

        # 如果 arguments 已经是字符串，保持不变
        if isinstance(arguments, str):
            converted.append(tc)
            continue

        # 如果 arguments 是 dict，转为 JSON 字符串
        if isinstance(arguments, dict):
            func["arguments"] = json.dumps(arguments, ensure_ascii=False)
            converted.append(tc)
            continue

        # 其他情况保持不变
        converted.append(tc)

    return json.dumps(converted, ensure_ascii=False)


def process_csv(input_path, output_path=None):
    """处理 CSV 文件，转换 arguments 格式"""
    if output_path is None:
        output_path = input_path.replace(".csv", "_fixed.csv")

    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        rows = list(reader)

    header = rows[0]
    data_rows = rows[1:]

    new_rows = [header]
    for row in data_rows:
        if not row or all(c.strip() == "" for c in row):
            continue

        new_row = list(row)
        for col_idx in range(len(row)):
            cell = row[col_idx].strip()
            if cell.startswith("["):
                try:
                    converted = convert_arguments_to_string(cell)
                    new_row[col_idx] = converted
                except Exception:
                    pass

        new_rows.append(new_row)

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(new_rows)

    print(f"已处理: {input_path} → {output_path}")
    print(f"共 {len(new_rows) - 1} 行有效数据")
    return output_path


if __name__ == "__main__":
    input_path = r"/opt/nas/p/liwenyan/0_HA_测试_260717/data/tool格式调用-部署后 - qwen3.6-27-不使用思维链-result.csv"
    process_csv(input_path)

    input_path = r"/opt/nas/p/liwenyan/0_HA_测试_260717/data/tool格式调用-部署后 - qwen3.6-35A-3B-不使用思维链-result.csv"
    process_csv(input_path)
