import ast
import pandas as pd
from tqdm import tqdm


def get_rerank_test_data(
    emb_test_output_path,
    tool_api_path,
    output_path,
    topk_col="top10_tool_en_names"
):
    # ========= 读取数据 =========
    df_emb = pd.read_excel(emb_test_output_path, dtype=str)
    df_tool = pd.read_excel(tool_api_path, dtype=str)

    # ========= 构建 tool -> description 映射 =========
    tool2desc = dict(
        zip(df_tool["tool_en_name"], df_tool["tool_description"])
    )

    results = []

    for idx, row in tqdm(
        df_emb.iterrows(),
        total=len(df_emb),
        desc="Build rerank test data"
    ):
        user = row["user"]
        hit = row["命中位置"]
        embed_score = row["top10_tool_scores"]

        # ========= 严格解析 tools =========
        try:
            tools = ast.literal_eval(row["tools"])
        except Exception as e:
            raise ValueError(
                f"[Row {idx}] Failed to parse tools: {row['tools']}"
            ) from e

        if not isinstance(tools, list):
            raise TypeError(
                f"[Row {idx}] tools is not a list: {tools}"
            )

        # ========= 严格解析 topk =========
        try:
            topk_tools = ast.literal_eval(row[topk_col])
        except Exception as e:
            raise ValueError(
                f"[Row {idx}] Failed to parse {topk_col}: {row[topk_col]}"
            ) from e

        if not isinstance(topk_tools, list):
            raise TypeError(
                f"[Row {idx}] {topk_col} is not a list: {topk_tools}"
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
        
        results.append({
            "user": user,
            "tools": tools,
            "tool_descriptions": tool_descriptions,
            topk_col: topk_tools,
            "embed_score": embed_score,
            "embed_tool_descriptions": embed_tool_descriptions,
            "embed_命中位置": hit
        })

    # ========= 保存 =========
    out_df = pd.DataFrame(results)
    out_df.to_excel(output_path, index=False)



if __name__ == "__main__":
    r"""tool_api_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260120/embedding_retrieval_api_v4.xlsx"
    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/8_2_test_260120_20260120_162035.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/rerank_test_v1.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )

    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/基座emb_V4测试集_20260120_223923.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/基座rerank_test_v2.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )

    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/训练emb_V4测试集_20260120_224234.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/训练rerank_test_v2.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )"""

    
    r"""tool_api_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260122/embedding_retrieval_api_v5.xlsx"
    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练emb_8垂域_20260122_105449.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_8垂域_20260122_105449_训练集.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )

    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练emb_多轮_20260122_110258.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_多轮_20260122_110258_训练集.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )

    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练emb_多任务_20260122_110520.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_多任务_20260122_110520_训练集.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )"""









    r"""

    tool_api_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260122/embedding_retrieval_api_v5.xlsx"
    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练emb_8垂域_V2_20260122_123749.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_8垂域_V2_20260122_123749_测试集.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )

    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练emb_多轮_V2_20260122_122948.xlsx"

    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_多轮_V2_20260122_122948_测试集.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )

    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练emb_多任务_V2_20260122_122139.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_多任务_V2_20260122_122139_测试集.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )"""


    tool_api_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260122/embedding_retrieval_api_v5.xlsx"
    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练emb_8垂域_V3_20260122_164137.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V4_扩充测试集_top20/训练rerank_8垂域_V3_20260122_164137_测试集_2.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )

    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练emb_多轮_V3_20260122_163408.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V4_扩充测试集_top20/训练rerank_多轮_V3_20260122_163408_测试集_2.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )

    emb_test_output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练emb_多任务_V3_20260122_162442.xlsx"
    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V4_扩充测试集_top20/训练rerank_多任务_V3_20260122_162442_测试集_2.xlsx"
    
    get_rerank_test_data(
        emb_test_output_path=emb_test_output_path,
        tool_api_path=tool_api_path,
        output_path=output_path,
        topk_col="top10_tool_en_names"
    )











