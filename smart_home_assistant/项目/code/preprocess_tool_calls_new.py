"""
数据前处理：将 OpenAI function calling 返回的 tool_calls JSON 数组
转换为 compare_tool_calls.py 可对比的 JS 对象字面量格式。

兼容两种 arguments 格式：
  格式1: {"turn_on_service": {"service": "turn_on", "service_data": {}}}
  格式2: {"service": "return_to_base"}

输入格式:
  [{"function": {"arguments": "{\"turn_on_service\":{\"service\":\"turn_on\"}}",
                  "name": "switch.cuco_cn_959368035_v3_on_p_2_1"},
    "id": "call_xxx", "type": "function"}]

输出格式（多个 tool_call 用换行分隔）:
  { entityId:"cuco_cn_959368035_v3_on_p_2_1", domain:"switch", service:"turn_on", service_data:{} }

用法:
  python preprocess_tool_calls.py <input.json>        # 单条，打印到 stdout
  python preprocess_tool_calls.py <input.csv>         # CSV 批量，输出同目录 *_processed.csv
"""

import json
import csv
import sys
import os


def convert_tool_calls(raw: list) -> list[str]:
    """
    将标准 OpenAI tool_calls JSON 数组转为 HA JS 对象字面量列表。

    转换规则:
      function.name  → domain (第一个 "." 之前)  +  entityId ( "." 之后)
      function.arguments  → 解析 JSON，提取 service 和 service_data
        - arguments 的 key 格式如 "turn_on_service"
        - service     = arguments[key]["service"]
        - service_data = arguments[key].get("service_data", {})
    """
    results = []
    calls = raw if isinstance(raw, list) else json.loads(raw)

    for c in calls:
        func = c["function"]
        name = func["name"]
        args_str = func["arguments"]

        # 如果 arguments 是字符串，先解析
        try:
            args = json.loads(args_str) if isinstance(args_str, str) else args_str
        except (json.JSONDecodeError, TypeError):
            continue

        parts = name.split(".", 1)
        domain = parts[0]
        entity_id = parts[1] if len(parts) > 1 else name

        # ── 宽松解析：兼容三种格式 ──
        # 格式1: {"turn_on_service": {"service": "turn_on", "service_data": {}}}
        # 格式2: {"service": "return_to_base"}
        # 格式3: 混合格式，既有格式1的key，又有格式2的直接service键

        # 先遍历所有 key，处理格式1（dict 值）
        for svc_key, svc_val in args.items():
            if isinstance(svc_val, dict):
                service = svc_val.get("service", "")
                service_data = svc_val.get("service_data", {})
                if service:
                    if service_data:
                        sd_str = json.dumps(service_data, ensure_ascii=False)
                    else:
                        sd_str = "{}"
                    result = (
                        '{ entityId:"%s", domain:"%s", service:"%s", service_data:%s }'
                        % (entity_id, domain, service, sd_str)
                    )
                    results.append(result)

        # 再检查是否有格式2（非 dict 值的 service 键）
        # 格式2: {"service": "return_to_base", "service_data": {...}}
        if "service" in args and not isinstance(args["service"], dict):
            service = args.get("service", "")
            service_data = args.get("service_data", {})
            if not isinstance(service_data, dict):
                service_data = {}
            if service:
                if service_data:
                    sd_str = json.dumps(service_data, ensure_ascii=False)
                else:
                    sd_str = "{}"
                result = (
                    '{ entityId:"%s", domain:"%s", service:"%s", service_data:%s }'
                    % (entity_id, domain, service, sd_str)
                )
                results.append(result)

    return results


def convert_label_json(raw: list) -> list[str]:
    """
    将 label 的 JSON 数组转为 JS 对象字面量列表。
    输入: [{"entityId": "switch.xxx", "domain": "switch", "service": "turn_on", "service_data": {}}]
    输出: { entityId:"xxx", domain:"switch", service:"turn_on", service_data:{} }

    注意: label JSON 中的 entityId 可能带有 domain 前缀，需去掉以匹配模型输出格式。
    """
    results = []
    items = raw if isinstance(raw, list) else json.loads(raw)

    for item in items:
        entity_id = item.get("entityId", "")
        domain = item.get("domain", "")
        service = item.get("service", "")
        service_data = item.get("service_data", {})

        # 去掉 entityId 中可能存在的 domain 前缀 (如 "switch.xxx" → "xxx")
        prefix = domain + "."
        if entity_id.startswith(prefix):
            entity_id = entity_id[len(prefix):]

        if service_data:
            sd_str = json.dumps(service_data, ensure_ascii=False)
        else:
            sd_str = "{}"

        result = (
            '{ entityId:"%s", domain:"%s", service:"%s", service_data:%s }'
            % (entity_id, domain, service, sd_str)
        )
        results.append(result)

    return results


# ── 命令行入口 ──
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python preprocess_tool_calls.py <input.json|csv>")
        print()
        # 自测
        example = (
            '[{"function": {"arguments": '
            '"{\\"turn_on_service\\":{\\"service\\":\\"turn_on\\"}}", '
            '"name": "switch.cuco_cn_959368035_v3_on_p_2_1"}, '
            '"id": "call_jP4rYWtONUVrj1NxQghj3IS8", "type": "function"}]'
        )
        raw = json.loads(example)
        print("示例输入:")
        print(json.dumps(raw, indent=2, ensure_ascii=False))
        print()
        print("转换输出:")
        for line in convert_tool_calls(raw):
            print(line)
        sys.exit(0)

    in_path = sys.argv[1]
    ext = os.path.splitext(in_path)[1].lower()

    if ext == ".json":
        with open(in_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for line in convert_tool_calls(raw):
            print(line)

    elif ext == ".csv":
        out_path = in_path.replace(".csv", "_processed.csv")
        with open(in_path, "r", encoding="utf-8-sig") as f:
            reader = csv.reader(f, dialect="excel")
            rows = list(reader)

        original_header = rows[0]
        data_rows = rows[1:]

        # 判断是否为双列格式（label + 待转换模型输出）
        is_dual_col = len(original_header) >= 2

        if is_dual_col:
            # 双列格式: col0=label(JSON数组), col1=模型输出(OpenAI格式)
            #   → col0 转 JS 字面量, col1 转 JS 字面量, col3=col1原始值
            new_header = ["实体", "模型输出", "", "原始模型输出"]
            new_rows = [new_header]

            for row in data_rows:
                if not row or all(c.strip() == "" for c in row):
                    continue

                # 补齐到 4 列
                new_row = [""] * 4

                # col0: label → convert_label_json
                raw_label = row[0].strip() if len(row) > 0 else ""
                if raw_label == "-1":
                    new_row[0] = ""
                elif raw_label.startswith("["):
                    try:
                        raw = json.loads(raw_label)
                        converted = convert_label_json(raw)
                        new_row[0] = "\n".join(converted)
                    except (json.JSONDecodeError, KeyError, TypeError):
                        new_row[0] = raw_label
                else:
                    new_row[0] = raw_label

                # col1: 模型输出 → convert_tool_calls
                raw_output = row[1].strip() if len(row) > 1 else ""
                if raw_output == "-1":
                    new_row[1] = ""
                elif raw_output.startswith("["):
                    try:
                        raw = json.loads(raw_output)
                        converted = convert_tool_calls(raw)
                        new_row[1] = "\n".join(converted)
                    except (json.JSONDecodeError, KeyError, TypeError):
                        new_row[1] = raw_output
                else:
                    new_row[1] = raw_output

                # col3: 原始模型输出备份
                new_row[3] = raw_output

                new_rows.append(new_row)

        else:
            # 单列格式: 只有模型输出，直接转换
            new_header = original_header
            new_rows = [new_header]

            for row in data_rows:
                if not row or all(c.strip() == "" for c in row):
                    continue

                new_row = list(row)
                for col_idx in range(len(row)):
                    cell = row[col_idx].strip()
                    if cell == "-1":
                        new_row[col_idx] = ""
                    elif cell.startswith("["):
                        try:
                            raw = json.loads(cell)
                            converted = convert_tool_calls(raw)
                            new_row[col_idx] = "\n".join(converted)
                        except (json.JSONDecodeError, KeyError, TypeError):
                            pass
                new_rows.append(new_row)

        with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, dialect="excel")
            writer.writerows(new_rows)

        print(f"已处理: {in_path} → {out_path}")
        print(f"共 {len(new_rows) - 1} 行有效数据")

    else:
        print(f"不支持的文件格式: {ext}")
        sys.exit(1)
