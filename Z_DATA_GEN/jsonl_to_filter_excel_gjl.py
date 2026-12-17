"""JSONL → Excel 转换脚本（供 data_filter.py 使用）。

把生成系统（data_gen.py）输出的 JSONL 转成过滤系统（data_filter.py）输入的 Excel。

字段处理：
  - query     → user   （改名，值不变）
  - tool_name → tools  （改名为列表字符串，如 '["weather_query"]'）
  - 其它字段（mode/stage/model_name/round_index/prompt_hash/created_at 等）原样保留

过滤系统每条 record 对应一个工具（生成系统 Record 中 tool_name 为单值），
转换后 tools 列为单元素列表，过滤时会走 single_tool 模式（P7 等）。

用法:
    修改 __main__ 中的路径后直接运行:
        python jsonl_to_filter_excel.py
    或在代码中调用:
        jsonl_to_filter_excel(jsonl_path, excel_path)
"""
import json
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def filter_unused_from_rewrite(output_jsonl: str, rewrite_jsonl: str, filtered_jsonl: str) -> int:
    """从 output JSONL 中筛出未被 rewrite 使用的记录（即 first_stage_ratio 之外的剩余部分）。

    原理：rewrite 输出中的 (parent_query, tool_name) 指向被改写的原始记录，
    在 output 中排除这些匹配项后，剩余的就是未参与改写的记录。

    Args:
        output_jsonl: 生成阶段输出的 JSONL（如 vlm_llm_output.jsonl）
        rewrite_jsonl: 改写阶段输出的 JSONL（如 vlm_llm_output_rewrite.jsonl）
        filtered_jsonl: 输出路径，未使用的记录写入此文件

    Returns:
        未使用记录的数量
    """
    used = set()
    with open(rewrite_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            pq = rec.get("parent_query", "")
            tn = rec.get("tool_name", "")
            if pq and tn:
                used.add((pq, tn))

    os.makedirs(os.path.dirname(filtered_jsonl) or ".", exist_ok=True)
    kept = 0
    total = 0
    with open(output_jsonl, "r", encoding="utf-8") as fin, \
         open(filtered_jsonl, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            rec = json.loads(line)
            if (rec.get("query", ""), rec.get("tool_name", "")) not in used:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1

    logger.info(f"过滤完成 | 总记录: {total} | 已被改写: {len(used)} | 未使用: {kept} → {filtered_jsonl}")
    return kept


def jsonl_to_filter_excel(jsonl_path: str, excel_path: str, stage_filter: str = None) -> int:
    """转换 JSONL 到过滤系统输入 Excel。

    字段映射：
      - query → user（值不变）
      - tool_name → tools（值转成 [tool_name] 的 JSON 字符串）
      - 其它字段原样保留

    Args:
        jsonl_path: 输入 JSONL 文件路径（生成系统输出）
        excel_path: 输出 Excel 文件路径（过滤系统输入）
        stage_filter: 可选，只转换指定 stage 的记录（如 "phase1_weighted"）；
                      None 表示转换全部记录

    Returns:
        转换的记录数
    """
    rows = []
    skipped = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"第 {lineno} 行 JSON 解析失败，跳过: {e}")
                skipped += 1
                continue

            if stage_filter and record.get("stage") != stage_filter:
                continue

            query = record.get("query", "")
            tool_name = record.get("tool_name", "")
            if not query or not tool_name:
                skipped += 1
                continue

            # 先放 user/tools（保证列在前面），再追加其它字段
            new_row = {
                "user": query,
                "tools": json.dumps([tool_name], ensure_ascii=False),
            }
            for k, v in record.items():
                if k in ("query", "tool_name"):
                    continue
                # list/dict 无法直接写 Excel 单元格，转成 JSON 字符串
                if isinstance(v, (list, dict)):
                    v = json.dumps(v, ensure_ascii=False)
                new_row[k] = v
            rows.append(new_row)

    # 让 pandas 自动合并所有 record 的所有字段（不写死列名）
    df = pd.DataFrame(rows)
    # 把 user/tools 移到最前面，其它字段保持自动推断的顺序
    if not df.empty:
        cols = list(df.columns)
        ordered = ["user", "tools"] + [c for c in cols if c not in ("user", "tools")]
        df = df[ordered]
        # 按工具名排序（tools 列存的是 JSON 字符串，按字符串排序即可）
        df = df.sort_values(by="tools", kind="stable").reset_index(drop=True)
    else:
        df = pd.DataFrame(columns=["user", "tools"])
    os.makedirs(os.path.dirname(excel_path) or ".", exist_ok=True)
    df.to_excel(excel_path, index=False, sheet_name="Sheet1")

    logger.info(f"转换完成 | 输入: {jsonl_path} | 输出: {excel_path} | 记录数: {len(rows)} | 跳过: {skipped}")
    if stage_filter:
        logger.info(f"  stage 过滤: {stage_filter}")
    return len(rows)


if __name__ == "__main__":
    input_dir = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/P5_改写"
    output_dir = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/result"

    # vlm&llm: 筛出未被 rewrite 使用的 35%
    vlm_llm_unused = os.path.join(output_dir, "vlm_llm_output_unused.jsonl")
    filter_unused_from_rewrite(
        os.path.join(input_dir, "8月新需求数据vlm&llm_output.jsonl"),
        os.path.join(input_dir, "8月新需求数据vlm&llm_output_rewrite.jsonl"),
        vlm_llm_unused,
    )
    jsonl_to_filter_excel(vlm_llm_unused, vlm_llm_unused.replace(".jsonl", ".xlsx"))

    # skill: 筛出未被 rewrite 使用的 35%
    skill_unused = os.path.join(output_dir, "skill_output_unused.jsonl")
    filter_unused_from_rewrite(
        os.path.join(input_dir, "8月新需求数据skill_output.jsonl"),
        os.path.join(input_dir, "8月新需求数据skill_output_rewrite.jsonl"),
        skill_unused,
    )
    jsonl_to_filter_excel(skill_unused, skill_unused.replace(".jsonl", ".xlsx"))

    # _output 和 _rewrite 直接转 xlsx
    for prefix in ["8月新需求数据vlm&llm", "8月新需求数据skill"]:
        for suffix in ["output", "output_rewrite"]:
            jsonl_path = os.path.join(input_dir, f"{prefix}_{suffix}.jsonl")
            if os.path.exists(jsonl_path):
                jsonl_to_filter_excel(jsonl_path, os.path.join(output_dir, f"{prefix}_{suffix}.xlsx"))

