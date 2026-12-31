import json
from utils import strip_strings
from prompts import v1_system_prompt, v1_instruction, v1_output


def get_13k_sft_data(file_path, json_output_path):
    results = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            data = strip_strings(data)
            user = data["user"]
            docs = data["docs"]
            think = data["thinks"]["DeepSeek-R1"]
            final_num_str = data["final_num_str"]

            # passages
            passages_list = []
            for i, doc in enumerate(docs, start=1):
                passages_list.append(f"[{i}] {doc['contents'].strip()}")
            passages_text = "\n".join(passages_list)
            passages_num = len(docs)

            # $${PASSAGES_NUM}$$ $${QUERY}$$ $${PASSAGES}$$ / $${THINK}$$ $${ANSWER}$$
            instruction = (
                v1_instruction
                .replace("$${PASSAGES_NUM}$$", str(passages_num))
                .replace("$${QUERY}$$", user)
                .replace("$${PASSAGES}$$", passages_text)
            )
            think_text = think + "\n\nSo final order: " + final_num_str
            output = v1_output.replace("$${THINK}$$", think_text).replace("$${ANSWER}$$", final_num_str)

            sft_item = {
                "system": v1_system_prompt,
                "instruction": instruction,
                "output": output
            }
            results.append(sft_item)
    # 写入json
    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Total samples: {len(results)}")

if __name__ == '__main__':
    # 示例
    file_path = r"D:\PythonCode\PhoneAgent\0_reasonrank\260325\merged\training_data_all_trans_multi_think-DeepSeek-R1.jsonl"
    json_output_path = r"D:\PythonCode\PhoneAgent\0_reasonrank\260325\training_data_all_13k_sft_260325.json"
    data = get_13k_sft_data(file_path,json_output_path)

