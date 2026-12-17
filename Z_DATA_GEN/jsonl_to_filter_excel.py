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
    jsonl_to_filter_excel(
        r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/P5_改写/8月新需求数据skill_output.jsonl", 
        r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/8月新需求数据skill_output.xlsx"
    )
    jsonl_to_filter_excel(
        r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/P5_改写/8月新需求数据skill_output_rewrite.jsonl", 
        r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/8月新需求数据skill_output_rewrite.xlsx"
    )
    jsonl_to_filter_excel(
        r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/P5_改写/8月新需求数据vlm&llm_output.jsonl", 
        r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/8月新需求数据vlm&llm_output.xlsx"
    )
    jsonl_to_filter_excel(
        r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/P5_改写/8月新需求数据vlm&llm_output_rewrite.jsonl", 
        r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/8月新需求数据vlm&llm_output_rewrite.xlsx"
    )

    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260727/P5_改写/V1/7月badcase_260727_P5_output_rewrite.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260727/P5_改写/V1/7月badcase_260727_P5_output_rewrite.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260727/P6_改写/V1/7月badcase_260727_P6_output_rewrite.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260727/P6_改写/V1/7月badcase_260727_P6_output_rewrite.xlsx"
    # )



    # jsonl_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V1/工具定义抽样_260723_P3_output_example_rewrite.jsonl"
    # excel_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V1/工具定义抽样_260723_P3_output_example_rewrite.xlsx"
    # jsonl_to_filter_excel(jsonl_path, excel_path)

    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P1_抽样/V6/工具定义抽样_260723_P1_output.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P1_抽样/V6/工具定义抽样_260723_P1_output.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P1_抽样/V6/工具定义抽样_260723_P1_output_rewrite.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P1_抽样/V6/工具定义抽样_260723_P1_output_rewrite.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P1_抽样/V6/工具定义抽样_260723_P1_output_examples.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P1_抽样/V6/工具定义抽样_260723_P1_output_examples.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P1_抽样/V6/工具定义抽样_260723_P1_output_example_rewrite.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P1_抽样/V6/工具定义抽样_260723_P1_output_example_rewrite.xlsx"
    # )

    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P2_抽样/V2/工具定义抽样_260723_P2_output.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P2_抽样/V2/工具定义抽样_260723_P2_output.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P2_抽样/V2/工具定义抽样_260723_P2_output_rewrite.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P2_抽样/V2/工具定义抽样_260723_P2_output_rewrite.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P2_抽样/V2/工具定义抽样_260723_P2_output_examples.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P2_抽样/V2/工具定义抽样_260723_P2_output_examples.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P2_抽样/V2/工具定义抽样_260723_P2_output_example_rewrite.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P2_抽样/V2/工具定义抽样_260723_P2_output_example_rewrite.xlsx"
    # )

    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V2/工具定义抽样_260723_P3_output.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V2/工具定义抽样_260723_P3_output.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V2/工具定义抽样_260723_P3_output_rewrite.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V2/工具定义抽样_260723_P3_output_rewrite.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V2/工具定义抽样_260723_P3_output_examples.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V2/工具定义抽样_260723_P3_output_examples.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V2/工具定义抽样_260723_P3_output_example_rewrite.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V2/工具定义抽样_260723_P3_output_example_rewrite.xlsx"
    # )

    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V3/工具定义抽样_260723_P3_output.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V3/工具定义抽样_260723_P3_output.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V3/工具定义抽样_260723_P3_output_rewrite.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V3/工具定义抽样_260723_P3_output_rewrite.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V3/工具定义抽样_260723_P3_output_examples.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V3/工具定义抽样_260723_P3_output_examples.xlsx"
    # )
    # jsonl_to_filter_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V3/工具定义抽样_260723_P3_output_example_rewrite.jsonl", 
    #     r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260723/P3_抽样/V3/工具定义抽样_260723_P3_output_example_rewrite.xlsx"
    # )

