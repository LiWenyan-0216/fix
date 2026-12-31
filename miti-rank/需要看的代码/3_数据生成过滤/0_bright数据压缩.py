import json

def convert_jsonl(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line in fin:
            data = json.loads(line)

            # 用 summary_text 覆盖 contents
            data["contents"] = data.get("summary_text", "")

            # 删除 summary_text
            if "summary_text" in data:
                del data["summary_text"]

            fout.write(json.dumps(data, ensure_ascii=False) + "\n")


# 使用示例
convert_jsonl(
    "/opt/nas/p/liwenyan/0_ReasonRank/data/bright/economics/corpus_optimized_summaries.jsonl",
    "/opt/nas/p/liwenyan/0_ReasonRank/data/bright/economics/corpus_new.jsonl"
)
