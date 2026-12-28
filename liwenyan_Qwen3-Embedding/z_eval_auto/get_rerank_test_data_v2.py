import ast
import argparse
import pandas as pd
from tqdm import tqdm


# ✅ 可选继承的列（存在才继承）
# OPTIONAL_COLS = ["dialog_id", "round_id", "split_id", "source"]
def get_rerank_test_data(
    emb_test_output_path,
    tool_api_path,
    output_path,
    topk_col="top10_tool_en_names",
    optional_cols=None,
    tools_col="tools",
    hit_col="命中位置",
    topk_tools_scores_col="top10_tool_scores",
    tool_api_sheet_name="Sheet1"
):
    self_optional_cols = optional_cols if optional_cols else ["dialog_id", "round_id", "split_id", "source"]
    # ========= 读取 tool 表（只读一次） =========
    df_tool = pd.read_excel(tool_api_path, sheet_name=tool_api_sheet_name, dtype=str)
    # ========= 构建 tool -> description 映射 =========
    tool2desc = dict(
        zip(df_tool["tool_en_name"], df_tool["tool_description"])
    )
    # ✅ 关键新增：读取所有 sheet
    xls = pd.ExcelFile(emb_test_output_path)
    # ✅ 输出：保持 sheet 名 & 个数不变
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name in xls.sheet_names:
            print(f"Processing sheet: {sheet_name}")
            # ========= 原来这一行：只读第一个 sheet =========
            # df_emb = pd.read_excel(emb_test_output_path, dtype=str)
            # ✅ 改成：读当前 sheet
            df_emb = pd.read_excel(xls, sheet_name=sheet_name, dtype=str)
            # V2: 过滤掉 top_k 准确率表并排写入导致溢出的空行（user 为空的幽灵行）
            df_emb = df_emb[df_emb["user"].notna()].reset_index(drop=True)
            results = []
            for idx, row in tqdm(
                df_emb.iterrows(),
                total=len(df_emb),
                desc=f"Build rerank test data [{sheet_name}]"
            ):
                user = row["user"]
                # hit = row[hit_col]
                hit = row.get(hit_col)
                # embed_score = row[topk_tools_scores_col]
                embed_score = row.get(topk_tools_scores_col)
                # ========= 严格解析 tools =========
                try:
                    tools = ast.literal_eval(row[tools_col])
                except Exception as e:
                    raise ValueError(
                        f"[{sheet_name} | Row {idx}] Failed to parse tools: {row[tools_col]}"
                    ) from e
                if not isinstance(tools, list):
                    raise TypeError(
                        f"[{sheet_name} | Row {idx}] tools is not a list: {tools}"
                    )
                # ========= 严格解析 topk =========
                try:
                    topk_tools = ast.literal_eval(row[topk_col])
                except Exception as e:
                    raise ValueError(
                        f"[{sheet_name} | Row {idx}] Failed to parse {topk_col}: {row[topk_col]}"
                    ) from e
                if not isinstance(topk_tools, list):
                    raise TypeError(
                        f"[{sheet_name} | Row {idx}] {topk_col} is not a list: {topk_tools}"
                    )
                # ========= tools -> tool_descriptions =========
                tool_descriptions = [
                    tool2desc.get(t, "")
                    for t in tools
                ]
                # ========= topk -> embed_tool_descriptions =========
                embed_tool_descriptions = [
                    tool2desc.get(t, "")
                    for t in topk_tools
                ]
                # ========= 强一致性断言 =========
                assert len(tools) == len(tool_descriptions)
                assert len(topk_tools) == len(embed_tool_descriptions)
                # ========= 构造输出行 =========
                row_result = {
                    "user": user,
                    "tools": tools,
                    "tool_descriptions": tool_descriptions,
                    "top10_tool_en_names": topk_tools,
                    "embed_score": embed_score,
                    "embed_tool_descriptions": embed_tool_descriptions,
                    "embed_命中位置": hit
                }
                # ✅ 可选继承原始列（存在才加）
                # for col in OPTIONAL_COLS:
                    # if col in row:
                for col in self_optional_cols:
                    if col in df_emb.columns:
                        row_result[col] = row[col]
                results.append(row_result)
            # ========= 写回当前 sheet =========
            out_df = pd.DataFrame(results)
            out_df.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False
            )
    print(f"✅ rerank test data generated: {output_path}")


# =========================
# ✅ 新增：命令行入口
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser("Build rerank test data")
    parser.add_argument("--optional_cols", type=str, default="dialog_id,round_id,split_id,source")
    parser.add_argument("--topk_tools_col", type=str, default="top10_tool_en_names")
    parser.add_argument("--tools_col", type=str, default="tools")
    parser.add_argument("--hit_col", type=str, default="命中位置")
    parser.add_argument("--topk_tools_scores_col", type=str, default="top10_tool_scores")
    parser.add_argument("--tool_api_sheet_name", type=str, default="Sheet1")
    parser.add_argument("--emb_test_output_path", required=True)
    parser.add_argument("--tool_api_path", required=True)
    parser.add_argument("--output_path", required=True)

    args = parser.parse_args()
    OPTIONAL_COLS = [col.strip() for col in args.optional_cols.split(",") if col.strip()]
    get_rerank_test_data(
        emb_test_output_path=args.emb_test_output_path,
        tool_api_path=args.tool_api_path,
        output_path=args.output_path,
        topk_col=args.topk_tools_col,
        optional_cols=OPTIONAL_COLS,
        tools_col=args.tools_col,
        hit_col=args.hit_col,
        topk_tools_scores_col=args.topk_tools_scores_col,
        tool_api_sheet_name=args.tool_api_sheet_name
    )




