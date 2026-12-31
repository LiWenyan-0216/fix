"""
对比 label 与模型输出的 tool_call 字符串，输出错误类型（新版：不依赖顺序）。
错误类型（优先级从高到低）：
  模型无输出  — 模型没有输出任何内容
  未知错误   — label 为空
  设备ID错误  — output 为空 或 entityId 不一致
  设备数缺少  — label 中工具调用数量与模型输出数量不一致
  参数数量错误 — service_data 内参数个数/名称不一致
  参数值错误  — 参数名一致但值不一致
  仅格式错误  — 语义相同但格式不同（空格、引号等）
  正确       — 完全一致
"""

import re
import ast
import json
import json5

def _normalize_js_object(s: str) -> dict:
    """
    将类 JS 对象字符串（entityId:"xxx", key:val）转为 dict。
    支持三种格式：标准 JSON、JS 对象字面量、Python dict 的 str()
    """
    s = s.strip()

    # 1) 标准 JSON
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        pass

    # 2) 尝试 json5（更宽松的解析，支持注释、尾随逗号等）
    try:
        return json5.loads(s)
    except Exception:
        pass

    # 3) 去掉最外层花括号后，用状态机分割 key:value
    s = s.strip()
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1].strip()
    result = {}
    pairs = _split_top_level(s, ",")
    for pair in pairs:
        pair = pair.strip()
        if not pair:
            continue
        colon_idx = _find_top_level(pair, ":")
        if colon_idx == -1:
            continue
        key = pair[:colon_idx].strip().strip('"').strip("'")
        val_str = pair[colon_idx + 1:].strip()
        result[key] = _parse_value(val_str)
    return result


def _split_top_level(s: str, sep: str) -> list:
    """在顶层分割字符串，忽略嵌套 {} 和引号内的分隔符。"""
    parts = []
    depth = 0
    in_single = False
    in_double = False
    current = []

    for ch in s:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == '{' and not in_single and not in_double:
            depth += 1
        elif ch == '}' and not in_single and not in_double:
            depth -= 1
        elif ch == '[' and not in_single and not in_double:
            depth += 1
        elif ch == ']' and not in_single and not in_double:
            depth -= 1
        elif ch == sep and depth == 0 and not in_single and not in_double:
            parts.append("".join(current))
            current = []
            continue
        current.append(ch)
    parts.append("".join(current))
    return parts


def _find_top_level(s: str, target: str) -> int:
    """在顶层找 target 字符的位置，忽略嵌套结构和引号。"""
    depth = 0
    in_single = False
    in_double = False
    for i, ch in enumerate(s):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch in '{[' and not in_single and not in_double:
            depth += 1
        elif ch in '}]' and not in_single and not in_double:
            depth -= 1
        elif ch == target and depth == 0 and not in_single and not in_double:
            return i
    return -1


def _parse_value(s: str):
    """将 value 字符串转为 Python 对象。"""
    s = s.strip()
    if not s:
        return None
    if s.startswith("{"):
        return _normalize_js_object("{" + s + "}" if not s.endswith("}") else s)
    if s.startswith("["):
        try:
            return ast.literal_eval(s)
        except Exception:
            return s
    try:
        if '.' in s or 'e' in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        pass
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() == "null" or s.lower() == "none":
        return None
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    return s


def normalize_for_format_check(s: str) -> str:
    """标准化字符串用于格式对比：去除所有空格、统一引号为双引号。"""
    s = s.strip()
    compact = re.sub(r'\s+', '', s)
    compact = compact.replace("'", '"')
    return compact


def _to_comparable(v):
    """将值转为可比较的形式（处理 10 vs 10.0 等）。"""
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, bool):
        return v
    if isinstance(v, dict):
        return {k: _to_comparable(vv) for k, vv in sorted(v.items())}
    if isinstance(v, list):
        return [_to_comparable(x) for x in v]
    return str(v).strip()


def _extract_tool_calls(text: str) -> list:
    """
    从文本中提取所有顶层 { ... } tool_call 字符串。
    用状态机追踪花括号深度，正确处理 service_data: {} 等嵌套。
    """
    calls = []
    depth = 0
    in_single = False
    in_double = False
    start = -1

    for i, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == '{' and not in_single and not in_double:
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}' and not in_single and not in_double:
            depth -= 1
            if depth == 0 and start >= 0:
                calls.append(text[start:i + 1])
                start = -1

    return calls


def clean_model_output(s: str) -> str:
    """清洗模型输出：去掉 response 前缀、<think>..."""
    s = s.strip()
    if s.startswith("  response"):
        s = s[len("  response"):].strip()
    s = re.sub(r'<think>.*?</think>', '', s, flags=re.DOTALL)
    return s.strip()


def _deduplicate_tool_calls(calls: list) -> list:
    """
    对 tool_call 列表去重，移除完全相同的项。
    使用标准化后的字符串进行比较。
    """
    seen = set()
    unique_calls = []
    for call in calls:
        # 标准化后用于去重
        normalized = normalize_for_format_check(call)
        if normalized not in seen:
            seen.add(normalized)
            unique_calls.append(call)
    return unique_calls


def _check_params_match(label_call: str, output_call: str) -> str:
    """
    检查两个 tool_call 的参数是否匹配（假设 entityId 已经相同）。
    返回: "参数数量错误" | "参数值错误" | "仅格式错误" | "正确"
    """
    label = _normalize_js_object(label_call)
    output = _normalize_js_object(output_call)

    # 1. domain / service 比对
    if label.get("domain", "") != output.get("domain", ""):
        return "参数值错误"
    if label.get("service", "") != output.get("service", ""):
        return "参数值错误"

    # 2. service_data 参数数量比对
    label_sd = label.get("service_data", {}) or {}
    output_sd = output.get("service_data", {}) or {}
    if len(label_sd) != len(output_sd):
        return "参数数量错误"

    # 3. service_data 参数值比对
    for key in label_sd:
        if key not in output_sd:
            return "参数数量错误"
        if _to_comparable(label_sd[key]) != _to_comparable(output_sd[key]):
            return "参数值错误"
    for key in output_sd:
        if key not in label_sd:
            return "参数数量错误"

    # 4. 格式比对
    if normalize_for_format_check(label_call) != normalize_for_format_check(output_call):
        return "仅格式错误"

    return "正确"


def compare_best_match(label_str: str, output_str: str) -> str:
    """
    对比 label 与模型输出（支持多 tool_call，不依赖顺序）。
    从双方文本中提取所有 {...} tool_call，去重后，先比数量，再找最佳匹配。

    返回: "正确" | "设备数缺少" | "设备ID错误" | "参数数量错误" | "参数值错误" | "仅格式错误" | "未知错误"
    """
    output_str = clean_model_output(output_str)

    label_calls = _extract_tool_calls(label_str)
    output_calls = _extract_tool_calls(output_str)

    # 1. 去重（移除各自内部重复的）
    label_calls = _deduplicate_tool_calls(label_calls)
    output_calls = _deduplicate_tool_calls(output_calls)

    # 2. 数量检查
    if not label_calls:
        return "未知错误"
    if not output_calls:
        return "设备ID错误"

    # 3. 设备数量
    if len(label_calls) != len(output_calls):
        return "设备数缺少"

    # 4. 找完全匹配的（entityId + 所有参数都一样）
    matched_label_idx = set()
    matched_output_idx = set()

    for i, lc in enumerate(label_calls):
        for j, oc in enumerate(output_calls):
            if i in matched_label_idx or j in matched_output_idx:
                continue
            # 完全相同
            if normalize_for_format_check(lc) == normalize_for_format_check(oc):
                matched_label_idx.add(i)
                matched_output_idx.add(j)
                break

    # 5. 移除完全匹配的
    remaining_label = [lc for i, lc in enumerate(label_calls) if i not in matched_label_idx]
    remaining_output = [oc for j, oc in enumerate(output_calls) if j not in matched_output_idx]

    # 6. 如果没有剩余 → 正确
    if not remaining_label and not remaining_output:
        return "正确"

    # 7. 检查剩余的 label 中，有没有 id 一样的
    for i, lc in enumerate(remaining_label):
        lc_obj = _normalize_js_object(lc)
        lc_eid = lc_obj.get("entityId", "")

        # 在 remaining_output 中找相同 entityId 的
        for j, oc in enumerate(remaining_output):
            oc_obj = _normalize_js_object(oc)
            oc_eid = oc_obj.get("entityId", "")

            if lc_eid == oc_eid:
                # id 一样，检查参数
                param_error = _check_params_match(lc, oc)
                if param_error == "参数数量错误":
                    return "参数数量错误"
                elif param_error == "参数值错误":
                    return "参数值错误"
                elif param_error == "仅格式错误":
                    return "仅格式错误"
                else:
                    return "未知错误"

    # 8. 剩下的都是 id 不一样的
    return "设备ID错误"


# ── CSV 批量处理 ──
if __name__ == "__main__":
    import csv
    import os
    import sys
    import json as _json
    from collections import Counter

    if len(sys.argv) >= 2:
        csv_path = sys.argv[1]
    else:
        csv_path = os.path.join(os.path.dirname(__file__), "test_data_jiaju.csv")
    base = os.path.splitext(os.path.basename(csv_path))[0]
    out_path = os.path.join(os.path.dirname(csv_path) or os.path.dirname(__file__),
                            f"{base}_result.csv")

    # ── 步骤 1: 读取并预处理 ──
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f, dialect="excel")
        all_rows = list(reader)

    raw_header = all_rows[0]
    raw_data = all_rows[1:]

    rows = []  # 每条: [label_str, output_str, raw_output_str]
    for row in raw_data:
        if len(row) < 2:
            continue

        raw_label = row[0].strip()
        raw_output = row[1].strip()

        # 跳过双列为空的行
        if not raw_label and not raw_output:
            continue

        # 预处理 label (JSON数组 → JS字面量)
        if raw_label.startswith("["):
            try:
                items = _json.loads(raw_label)
                label_parts = []
                for item in items:
                    eid = item.get("entityId", "")
                    dom = item.get("domain", "")
                    svc = item.get("service", "")
                    sd = item.get("service_data", {})
                    prefix = dom + "."
                    if eid.startswith(prefix):
                        eid = eid[len(prefix):]
                    sd_str = _json.dumps(sd, ensure_ascii=False) if sd else "{}"
                    label_parts.append(
                        '{ entityId:"%s", domain:"%s", service:"%s", service_data:%s }'
                        % (eid, dom, svc, sd_str)
                    )
                label = "\n".join(label_parts)
            except Exception:
                label = raw_label
        else:
            label = raw_label

        # 预处理模型输出 (OpenAI tool_calls → JS字面量)
        if raw_output == "-1" or not raw_output:
            output = ""
        elif raw_output.startswith("["):
            try:
                calls = _json.loads(raw_output)
                output_parts = []
                for c in calls:
                    func = c["function"]
                    name = func["name"]
                    args = _json.loads(func["arguments"])
                    parts = name.split(".", 1)
                    dom = parts[0]
                    eid = parts[1] if len(parts) > 1 else name
                    for svc_key, svc_val in args.items():
                        svc = svc_val.get("service", "")
                        sd = svc_val.get("service_data", {})
                        sd_str = _json.dumps(sd, ensure_ascii=False) if sd else "{}"
                        output_parts.append(
                            '{ entityId:"%s", domain:"%s", service:"%s", service_data:%s }'
                            % (eid, dom, svc, sd_str)
                        )
                output = "\n".join(output_parts)
            except Exception:
                output = raw_output
        else:
            output = raw_output

        rows.append([label, output, raw_output])

    print(f"读取并预处理 {len(rows)} 条数据")

    # ── 步骤 2: 逐条比对 ──
    results = []
    for i, (label, output, raw_output) in enumerate(rows):
        if not output:
            error_type = "模型无输出"
        else:
            error_type = compare_best_match(label, output)
        results.append(error_type)
        print(f"  [{i+1}/{len(rows)}] {error_type}")

    # ── 步骤 3: 写入结果 ──
    new_header = ["实体", "模型输出", "", "原始模型输出", "错误类型"]
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, dialect="excel")
        writer.writerow(new_header)
        for (label, output, raw_output), err in zip(rows, results):
            writer.writerow([label, output, "", raw_output, err])

    # ── 步骤 4: 统计并追加到 CSV 末尾 ──
    stats = Counter(results)
    print(f"\n统计 ({len(results)} 条):")
    for k, v in stats.most_common():
        print(f"  {k}: {v} ({v/len(results)*100:.1f}%)")

    with open(out_path, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, dialect="excel")
        writer.writerow([])
        writer.writerow(["错误类型", "数量", "占比"])
        for k, v in stats.most_common():
            writer.writerow([k, v, f"{v/len(results)*100:.1f}%"])
        writer.writerow(["总计", len(results), "100%"])

    print(f"\n结果已保存: {out_path}")
