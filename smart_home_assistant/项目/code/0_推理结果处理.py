"""
检查模型输出的编排结果 result_entity_str 是否正确。

输入 Excel 需包含两列：
  - entity_str          : 编排 label（列表格式字符串）
  - result_entity_str   : 模型输出编排结果（列表格式字符串）

列表元素形如：
  {"entityId": "...", "domain": "...", "service": "...", "service_data": {...}}
支持标准 JSON（双引号）和 Python repr（单引号）两种格式。

输出：在原 Excel 的所有列基础上，追加两列
  - 错误类型      : 字符串
  - 错误详细报告  : 列表

错误类型：
  无标签 / 模型无输出 / 标签解析错误 / 模型输出解析错误 /
  设备数量不一致 / 参数数量不一致 / 参数值不一致 / 设备ID不一致 / 正确
"""

import os
import json
import ast
import math
from collections import Counter
import argparse
import pandas as pd
from util import *


# ───────────────────────── 解析 ─────────────────────────

def parse_list(value):
    """
    把单元格值解析成 list[dict]。

    返回 (status, data)：
      status: 'empty' | 'parse_fail' | 'ok'
      data  : 解析出的 list（仅 status == 'ok' 时有效）
    """
    
    # 空字符串 / 空容器
    if value is None:
        return "empty", []
    # 空值：None / NaN
    if isinstance(value, float) and math.isnan(value):
        return "empty", []
    if str(value).strip().replace(" ","") == "" or str(value).strip().replace(" ","") in ("[]", "{}", "()", "None", "null", "nan"):
        return "empty", []
    # 已经是 list
    if isinstance(value, list):
        if all(isinstance(x, dict) for x in value):
            return "ok", value
        return "parse_fail", []
    s = str(value).strip()
    obj = None
    # 先按标准 JSON，再按 Python 字面量（单引号）
    try:
        obj = json.loads(s)
    except Exception:
        try:
            obj = ast.literal_eval(s)
        except Exception:
            return "parse_fail", []
    if not isinstance(obj, list):
        return "parse_fail", []
    if not all(isinstance(x, dict) for x in obj):
        return "parse_fail", []
    return "ok", obj


# ───────────────────────── 规范化 ─────────────────────────

def _norm_val(v):
    if v is None:
        return None
    if isinstance(v, (int, float, bool)):
        return v
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, dict):
        return {str(k): _norm_val(vv) for k, vv in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, tuple):
        return [_norm_val(x) for x in v]
    if isinstance(v, list):
        return [_norm_val(x) for x in v]
    return v


def _to_sd_dict(sd):
    """service_data 统一转 dict；非法则返回 {}。"""
    if sd is None:
        return {}
    if isinstance(sd, dict):
        return sd
    if isinstance(sd, str):
        if sd.strip().replace(" ","") == "" or sd.strip().replace(" ","") in ("{}", "[]", "None", "null"):
            return {}
        s = sd.strip()
        try:
            o = json.loads(s)
        except Exception:
            try:
                o = ast.literal_eval(s)
            except Exception:
                return {}
        return o if isinstance(o, dict) else {}
    return {}


def sorted_service_data(sd):
    """service_data 键排序（保证比较与顺序无关）。"""
    d = _to_sd_dict(sd)
    return {k: d[k] for k in sorted(d, key=str)}


def normalize_call(d):
    """补齐 entityId/domain/service/service_data，缺失时补默认值。"""
    eid = d.get("entityId")
    dom = d.get("domain")
    svc = d.get("service")
    return {
        "entityId": "" if eid is None else str(eid).strip(),
        "domain": "" if dom is None else str(dom).strip(),
        "service": "" if svc is None else str(svc).strip(),
        "service_data": _to_sd_dict(d.get("service_data")),
    }


def canonical(c):
    """元素的规范化表示（用于完全相等判断与去重）。"""
    return json.dumps(
        [c["entityId"], c["domain"], c["service"], _norm_val(sorted_service_data(c["service_data"]))],
        sort_keys=True,
        ensure_ascii=False,
    )


def _short(c):
    sd = json.dumps(sorted_service_data(c["service_data"]), sort_keys=True, ensure_ascii=False)
    return f"entityId={c['entityId']}, domain={c['domain']}, service={c['service']}, service_data={sd}"


# ───────────────────────── 匹配辅助 ─────────────────────────

def dedup_calls(calls):
    """去重（完全相等的元素），保留首次出现顺序。"""
    seen = set()
    out = []
    for c in calls:
        k = canonical(c)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def greedy_match(rest_label, rest_result, key_fn):
    """按 key_fn 贪心配对，返回 (pairs, 剩余label, 剩余result)。"""
    used_l = set()
    used_r = set()
    pairs = []
    for j, rc in enumerate(rest_result):
        for i, lc in enumerate(rest_label):
            if i in used_l or j in used_r:
                continue
            if key_fn(lc) == key_fn(rc):
                used_l.add(i)
                used_r.add(j)
                pairs.append((lc, rc))
                break
    rest_l = [lc for i, lc in enumerate(rest_label) if i not in used_l]
    rest_r = [rc for j, rc in enumerate(rest_result) if j not in used_r]
    return pairs, rest_l, rest_r


def key_full(c):
    return canonical(c)


def key_l1(c):
    return (c["entityId"], c["domain"], c["service"])


def key_l2(c):
    return (c["entityId"], c["domain"])


def key_l3(c):
    return c["entityId"]


# def _cmp_service_data(label_sd, result_sd):
#     """entityId+domain+service 已相等，比较 service_data。返回 None 或错误类型。"""
#     ls = sorted_service_data(label_sd)
#     rs = sorted_service_data(result_sd)
#     if set(ls.keys()) != set(rs.keys()):
#         return "参数数量不一致"
#     for k in ls:
#         if _norm_val(ls[k]) != _norm_val(rs[k]):
#             return "参数值不一致"
#     return None

def _cmp_service_data(label_sd, result_sd):
    """entityId + domain + service 已相等，比较 service_data。
    返回：
        (None, None)：完全一致
        ("参数数量不一致", detail)：参数键不一致
        ("参数值不一致", detail)：参数值不一致
    """
    ls = sorted_service_data(label_sd)
    rs = sorted_service_data(result_sd)
    label_keys = set(ls.keys())
    result_keys = set(rs.keys())
    if label_keys != result_keys:
        missing = sorted(label_keys - result_keys, key=str)  # 标签有、输出没有
        extra = sorted(result_keys - label_keys, key=str)    # 输出有、标签没有
        parts = []
        if missing:
            parts.append(f"输出缺少参数: {missing}")
        if extra:
            parts.append(f"输出多余参数: {extra}")
        return "参数数量不一致", "；".join(parts)
    for k in ls:
        # if _norm_val(ls[k]) != _norm_val(rs[k]):
        #     return ("参数值不一致",f"参数 {k!r} 不一致：标签={ls[k]!r}，输出={rs[k]!r}",)
        if (
            type(_norm_val(ls[k])) is not type(_norm_val(rs[k]))
            or _norm_val(ls[k]) != _norm_val(rs[k])
        ):
            return (
                "参数值不一致",
                f"参数 {k!r} 不一致：标签={ls[k]!r}，输出={rs[k]!r}",
            )

    return None, None


# def _cmp_params_with_service(lc, rc):
#     """entityId+domain 已相等，把 service 与 service_data 里的参数统一比较。"""
#     lp = {"service": lc["service"]}
#     lp.update(sorted_service_data(lc["service_data"]))
#     rp = {"service": rc["service"]}
#     rp.update(sorted_service_data(rc["service_data"]))
#     if set(lp.keys()) != set(rp.keys()):
#         return "参数数量不一致"
#     for k in lp:
#         if _norm_val(lp[k]) != _norm_val(rp[k]):
#             return "参数值不一致"
#     return None

def _cmp_params_with_service(lc, rc):
    """entityId + domain 已相等时，比较 service 和 service_data。
    先单独判断 service，再检查 service_data 的参数数量与参数值。
    返回：
        (None, None)：完全一致
        ("参数值不一致", detail)：service 或参数值不一致
        ("参数数量不一致", detail)：参数键不一致
    """
    # 1. 先单独判断 service
    if lc["service"] != rc["service"]:
        return ("参数值不一致",
                f"参数 'service' 不一致：标签={lc['service']!r}，输出={rc['service']!r}")

    # 2. service 一致，再检查 service_data 的参数数量
    ls = sorted_service_data(lc["service_data"])
    rs = sorted_service_data(rc["service_data"])
    label_keys = set(ls.keys())
    result_keys = set(rs.keys())
    if label_keys != result_keys:
        missing = sorted(label_keys - result_keys, key=str)
        extra = sorted(result_keys - label_keys, key=str)
        parts = []
        if missing:
            parts.append(f"输出缺少参数: {missing}")
        if extra:
            parts.append(f"输出多余参数: {extra}")
        return "参数数量不一致", "；".join(parts)

    # 3. 检查 service_data 的参数值
    for k in ls:
        if (
            type(_norm_val(ls[k])) is not type(_norm_val(rs[k]))
            or _norm_val(ls[k]) != _norm_val(rs[k])
        ):
            return ("参数值不一致",
                    f"参数 {k!r} 不一致：标签={ls[k]!r}，输出={rs[k]!r}")
    return None, None


def _cmp_params_with_domain_service(lc, rc):
    """entityId 已相等时，先比较 domain，再比较 service，最后检查 service_data 的参数数量与参数值。
    返回：
        (None, None)：完全一致
        ("参数值不一致", detail)：domain、service 或参数值不一致
        ("参数数量不一致", detail)：参数键不一致
    """
    # 1. 先单独判断 domain
    if lc["domain"] != rc["domain"]:
        return ("参数值不一致",
                f"参数 'domain' 不一致：标签={lc['domain']!r}，输出={rc['domain']!r}")

    # 2. 再单独判断 service
    if lc["service"] != rc["service"]:
        return ("参数值不一致",
                f"参数 'service' 不一致：标签={lc['service']!r}，输出={rc['service']!r}")

    # 3. 检查 service_data 的参数数量
    ls = sorted_service_data(lc["service_data"])
    rs = sorted_service_data(rc["service_data"])
    label_keys = set(ls.keys())
    result_keys = set(rs.keys())
    if label_keys != result_keys:
        missing = sorted(label_keys - result_keys, key=str)
        extra = sorted(result_keys - label_keys, key=str)
        parts = []
        if missing:
            parts.append(f"输出缺少参数: {missing}")
        if extra:
            parts.append(f"输出多余参数: {extra}")
        return "参数数量不一致", "；".join(parts)

    # 4. 检查 service_data 的参数值
    for k in ls:
        if (
            type(_norm_val(ls[k])) is not type(_norm_val(rs[k]))
            or _norm_val(ls[k]) != _norm_val(rs[k])
        ):
            return ("参数值不一致",
                    f"参数 {k!r} 不一致：标签={ls[k]!r}，输出={rs[k]!r}")
    return None, None


# ───────────────────────── 主检查 ─────────────────────────

def check_row(entity_str, result_entity_str):
    """检查单行，返回 (错误类型, 错误详细报告列表)。"""
    # 1. 解析 label
    st_l, label = parse_list(entity_str)
    if st_l == "empty":
        return "无标签", ["无标签"]
    if st_l == "parse_fail":
        return "标签解析错误", ["标签解析错误"]

    # 2. 解析模型输出
    st_r, result = parse_list(result_entity_str)
    if st_r == "empty":
        return "模型无输出", ["模型无输出"]
    if st_r == "parse_fail":
        return "模型输出解析错误", ["模型输出解析错误"]

    # 3. 规范化（补齐缺失字段、service_data 排序）
    label = [normalize_call(x) for x in label]
    result = [normalize_call(x) for x in result]

    # # 4. entityId 多重集合检查（设备数量/身份）
    # lc_ids = Counter(x["entityId"] for x in label)
    # rc_ids = Counter(x["entityId"] for x in result)
    # if lc_ids != rc_ids:
    #     missing = list((lc_ids - rc_ids).elements())
    #     extra = list((rc_ids - lc_ids).elements())
    #     parts = []
    #     if missing:
    #         parts.append(f"缺少 entityId: {missing}")
    #     if extra:
    #         parts.append(f"多余 entityId: {extra}")
    #     return "设备数量不一致", ["；".join(parts)]

    # 5. 去重（不打乱顺序）
    label = dedup_calls(label)
    result = dedup_calls(result)

    if len(label) != len(result):
        lc_ids = Counter(x["entityId"] for x in label)
        rc_ids = Counter(x["entityId"] for x in result)
        missing = list((lc_ids - rc_ids).elements())
        extra = list((rc_ids - lc_ids).elements())
        parts = [
            f"标签调用数: {len(label)}",
            f"输出调用数: {len(result)}",
        ]
        if missing:
            parts.append(f"输出缺少 entityId: {missing}")
        if extra:
            parts.append(f"输出多余 entityId: {extra}")
        return "设备数量不一致", ["；".join(parts)]

    # 6. 第 0 层：完全相等（entityId + domain + service + service_data）
    pairs0, rest_l, rest_r = greedy_match(label, result, key_full)
    if not rest_l and not rest_r:
        return "正确", ["正确"]

    findings = []  # (err_type, desc)

    # 7. 第 1 层：entityId + domain + service 相等 → 检查 service_data
    pairs1, rest_l, rest_r = greedy_match(rest_l, rest_r, key_l1)
    for lc, rc in pairs1:
        err, detail = _cmp_service_data(lc["service_data"], rc["service_data"])
        if err:
            findings.append((err, f"{_short(lc)}  <-标签; {_short(rc)}  <-输出: service_data {detail}"))

    # 8. 第 2 层：entityId + domain 相等 → service 与 service_data 都作为参数检查
    pairs2, rest_l, rest_r = greedy_match(rest_l, rest_r, key_l2)
    for lc, rc in pairs2:
        err, detail = _cmp_params_with_service(lc, rc)
        if err:
            findings.append((err, f"{_short(lc)}  <-标签; {_short(rc)}  <-输出: service/service_data {detail}"))

    # 9. 第 3 层：entityId 相等 → 比较 domain、service 与 service_data 都作为参数检查
    pairs3, rest_l, rest_r = greedy_match(rest_l, rest_r, key_l3)
    for lc, rc in pairs3:
        err, detail = _cmp_params_with_domain_service(lc, rc)
        if err:
            findings.append((err, f"{_short(lc)} <-标签; " f"{_short(rc)} <-输出: " f"domain/service/service_data {detail}"))

    # 10. 第 4 层：剩余即 entityId 不一致
    for lc in rest_l:
        findings.append(("设备ID不一致", f"标签侧未匹配: {_short(lc)}"))
    for rc in rest_r:
        findings.append(("设备ID不一致", f"输出侧未匹配: {_short(rc)}"))

    if not findings:
        return "正确", ["正确"]

    # 错误类型按报错先后取第一个（findings 按检查层级 L1→L2→L3→L4 依次 append）
    error_type = findings[0][0]
    report = [f[1] for f in findings]
    return error_type, report


# ───────────────────────── 主流程 ─────────────────────────

def process_excel(input_path, output_path=None, sheet_name="Sheet1"):
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_检查结果{ext}"
    df = pd.read_excel(input_path, sheet_name=sheet_name)
    df = strip_df_strings(df)

    error_types = []
    error_reports = []
    for _, row in df.iterrows():
        et, er = check_row(row["entity_str"], row["result_entity_str"])
        error_types.append(et)
        error_reports.append(er)

    df["错误类型"] = error_types
    df["错误详细报告"] = error_reports

    total = len(df)
    stats = Counter(error_types)

    # 先写出主表（原列 + 错误类型 + 错误详细报告）
    df.to_excel(output_path, index=False)

    # 在错误详细报告列下方追加统计表（错误类型 | 数量 | 占比 | 总计）
    _append_stat_block(output_path, stats, total)

    print(f"共处理 {total} 行")
    print("错误类型统计：")
    for k, v in stats.most_common():
        print(f"  {k}: {v}")

    print(f"已保存到: {output_path}")
    return output_path


def _append_stat_block(output_path, stats, total):
    """在已写出的 Excel 中，主表数据区域右侧（空一列后）横向追加统计表。

    统计表表头与主表表头在同一行（第 1 行），数据从第 2 行往下，
    依次写 错误类型统计 | 数量 | 占比，最后一行「总计」。
    """
    from openpyxl import load_workbook

    wb = load_workbook(output_path)
    ws = wb.active

    # 找到主表最后一列「错误详细报告」的列号
    err_report_col = None
    for c in range(1, ws.max_column + 1):
        if ws.cell(row=1, column=c).value == "错误详细报告":
            err_report_col = c
            break
    if err_report_col is None:
        err_report_col = ws.max_column

    # 统计表起始列：主表末列之后空一列
    stat_start_col = err_report_col + 2

    # 表头（第 1 行，与主表表头同一行）
    ws.cell(row=1, column=stat_start_col, value="错误类型统计")
    ws.cell(row=1, column=stat_start_col + 1, value="数量")
    ws.cell(row=1, column=stat_start_col + 2, value="占比")

    # 数据从第 2 行往下
    r = 2
    for k, v in stats.most_common():
        ws.cell(row=r, column=stat_start_col, value=k)
        ws.cell(row=r, column=stat_start_col + 1, value=v)
        ws.cell(row=r, column=stat_start_col + 2, value=round(v / total * 100, 8))
        r += 1

    ws.cell(row=r, column=stat_start_col, value="总计")
    ws.cell(row=r, column=stat_start_col + 1, value=total)
    ws.cell(row=r, column=stat_start_col + 2, value=100.0)

    wb.save(output_path)


if __name__ == "__main__":
    default_input = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260828/Qwen3.6-35B-A3B-基模测试/测试集V6_mgr_删label错和模糊_inference_False_20tools_P4.xlsx"
    parser = argparse.ArgumentParser(description="检查 result_entity_str 编排结果是否正确")
    parser.add_argument("--input", type=str, default=default_input, help="输入 Excel 路径")
    parser.add_argument("--output", type=str, default=None, help="输出 Excel 路径（默认在输入同目录加 _检查结果 后缀）")
    args = parser.parse_args()

    process_excel(args.input, args.output)
