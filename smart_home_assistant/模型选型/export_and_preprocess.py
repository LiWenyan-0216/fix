"""
将 Excel 结果导出为 CSV，然后用 preprocess_tool_calls.py 处理
"""

import json
import csv
import pandas as pd
import sys
import os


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


def export_to_csv(excel_path, csv_path=None):
    """导出 Excel 为 CSV（双列格式：label + 模型输出）"""
    if csv_path is None:
        csv_path = excel_path.replace(".xlsx", ".csv")

    df = pd.read_excel(excel_path)

    # 构建双列 CSV：col0=entity_str(label), col1=result(模型输出)
    rows = []
    for idx, row in df.iterrows():
        entity_str = row.get("entity_str", "")
        result = row.get("result", "")

        rows.append([entity_str, result])

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "model_output"])
        writer.writerows(rows)

    print(f"已导出: {excel_path} → {csv_path}")
    print(f"共 {len(rows)} 行数据")
    return csv_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python export_and_preprocess.py <input.xlsx>")
        sys.exit(1)

    excel_path = sys.argv[1]

    # 步骤1: 导出为 CSV
    csv_path = export_to_csv(excel_path)

    # 步骤2: 用 preprocess_tool_calls.py 处理
    cmd = f"python /opt/nas/s/cloud-llm/llj/code/preprocess_tool_calls.py {csv_path}"
    print(f"\n执行: {cmd}")
    os.system(cmd)

    print(f"\n完成！处理后文件: {csv_path.replace('.csv', '_processed.csv')}")
