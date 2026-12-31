import json
import random
import re
from collections import Counter
import os
from collections import defaultdict
import pandas as pd
from utils import strip_strings, parquet_to_jsonl
from prompts import system_prompt_pn, instruction_prompt_p2, instruction_prompt_p1


def process_jsonl_tfrank(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as fin:
        new_data_list = []
        for idx, line in enumerate(fin):
            data = json.loads(line)
            data = strip_strings(data)
            messages = data["messages"]
            user = None
            for message in messages:
                if message["role"].strip() == "user":
                    user = message["content"].strip()
                    break
            if not user:
                continue
            user_list = [part.strip() for part in user.split("<Documents>:")]
            part1 = user_list[0]
            part2 = user_list[1].replace(" /think", "")
            query = part1.split("<Query>:")[1].strip()
            passages_list = re.split(r"\[\d+\]", part2)
            passages_list = [p.strip() for p in passages_list if p.strip() and p.strip() != "."]
            if not query:
                continue
            data["query"] = query
            if not passages_list:
                continue
            data["passages"] = passages_list
            solution = data["solution"].strip()
            if not solution:
                continue
            answer = solution.split('</think>')[1].strip().replace('=', '>')
            if not answer:
                continue
            answer_list = [i.strip().strip("[]").strip() for i in answer.split(">") if i.strip().strip("[]").strip()]
            if len(answer_list) != len(passages_list):
                # raise ValueError(f"{idx + 1}行，结果与文档个数不符合 {len(answer_list)} {len(passages_list)} ")
                print(f"{idx + 1}行，结果与文档个数不符合 {len(answer_list)} {len(passages_list)} ")
                continue
            output = f"<think>OK</think><answer>{answer}</answer>"
            data["output"] = output
            new_data_list.append(data)
    with open(output_path, "w", encoding="utf-8") as fout:
        json.dump(new_data_list, fout, ensure_ascii=False, indent=2)


def count_search_query_distribution_json(json_path):
    counter = Counter()
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data:
        instruction = item["instruction"]
        count = instruction.count("Search Query:")
        counter[count] += 1
    return dict(sorted(counter.items()))


def count_search_query_distribution(jsonl_path):
    counter = Counter()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            instruction = data.get("prompt", [])[1]["content"]
            count = instruction.count("Search Query:")
            counter[count] += 1
    return dict(sorted(counter.items()))


def count_bracket_numbers_json(json_path):
    pattern = re.compile(r"\[\d+\]")
    counter = Counter()
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data:
        instruction = item["instruction"]
        count = len(pattern.findall(instruction))
        counter[count] += 1
    return dict(sorted(counter.items()))


def count_bracket_numbers(jsonl_path):
    pattern = re.compile(r"\[\d+\]")
    counter = Counter()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            instruction = data["prompt"][1]["content"]
            count = len(pattern.findall(instruction))
            counter[count] += 1
    return dict(sorted(counter.items()))


def get_query_and_passages(text: str):
    pattern1 = r"I will provide you with \d+ passages, each indicated by a numerical identifier \[\]. Rank the passages based on their relevance to the search query:"
    pattern2 = r"Rank the \d+ passages above based on their relevance to the search query\. All the passages should be included and listed using identifiers, in descending order of relevance\. The format of the answer should be \[\] > \[\], e\.g\., \[2\] > \[1\]\."
    text = re.sub(pattern1, "", text)
    text = re.sub(pattern2, "", text)
    text = text.strip()
    text_list = [i.strip() for i in text.split("Search Query:", 1)]
    query = text_list[1].strip()
    if query.endswith("."):
        query = query[:-1].strip()
    passages = text_list[0]
    passages_list = re.split(r"\[\d+\]", passages)
    passages_list = [p.strip() for p in passages_list if p.strip() and p.strip() != "."][1:]
    return query, passages_list


def process_jsonl(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            data = json.loads(line)
            text = data["prompt"][1]["content"]
            query, passages = get_query_and_passages(text)
            data["query"] = query
            data["passages"] = passages
            fout.write(json.dumps(data, ensure_ascii=False) + "\n")


def process_json(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as fin:
        data_list = json.load(fin)
    new_data_list = []
    for data in data_list:
        text = data["instruction"]
        query, passages = get_query_and_passages(text)
        data["query"] = query
        data["passages"] = passages
        new_data_list.append(data)
    with open(output_path, "w", encoding="utf-8") as fout:
        json.dump(new_data_list, fout, ensure_ascii=False, indent=2)


def count_bracket_numbers_json_v2(json_path):
    pattern = re.compile(r"\[\d+\]")
    bracket_counter = Counter()
    passage_len_counter = Counter()
    empty_query_count = 0
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data:
        instruction = item.get("instruction", "")
        passages = item.get("passages", [])
        query = item.get("query", "")
        count = len(pattern.findall(instruction))
        bracket_counter[count - 2] += 1
        passage_len_counter[len(passages)] += 1
        if not query or not str(query).strip():
            empty_query_count += 1
    return {
        "bracket_count": dict(sorted(bracket_counter.items())),
        "passage_len": dict(sorted(passage_len_counter.items())),
        "empty_query_count": empty_query_count
    }


def count_bracket_numbers_jsonl_v2(jsonl_path):
    pattern = re.compile(r"\[\d+\]")
    bracket_counter = Counter()
    passage_len_counter = Counter()
    empty_query_count = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            instruction = data["prompt"][1]["content"]
            passages = data.get("passages", [])
            query = data.get("query", "")
            count = len(pattern.findall(instruction))
            bracket_counter[count - 2] += 1
            passage_len_counter[len(passages)] += 1
            if not query or not str(query).strip():
                empty_query_count += 1
    return {
        "bracket_count": dict(sorted(bracket_counter.items())),
        "passage_len": dict(sorted(passage_len_counter.items())),
        "empty_query_count": empty_query_count
    }


def extract_think_answer(text):
    t1 = "<" + "think>"
    t2 = "</" + "think>"
    a1 = "<" + "answer>"
    a2 = "</" + "answer>"
    think_pattern = re.compile(f"{re.escape(t1)}(.*?){re.escape(t2)}", re.S)
    answer_pattern = re.compile(f"{re.escape(a1)}(.*?){re.escape(a2)}", re.S)
    think_match = think_pattern.search(text)
    answer_match = answer_pattern.search(text)
    think_text = think_match.group(1).strip() if think_match else ""
    answer_text = answer_match.group(1).strip() if answer_match else ""
    return think_text, answer_text


def sft_6k_multi_think_build_framework_260330(json_path, jsonl_output_path):
    """
    搭建框架
    {
        "qid": "math_1001",
        "step": 0, // 默认0
        "user": "", // 连文件可以连到
        "label": ["", ""], // 就是 relevant_docids
        "docs": [{}, {}, {}], // docid 在 initial_list 中，rank 根据 initial_list 的顺序来，score训练集中没有默认为0，contents可以从文件连到
        "prompt": "" // 查看结果用，可以设置为空
        "thinks": {} //思考过程，默认为空
        "dataset": "math-qa",
    }
    """
    data_list = []
    with open(json_path, "r", encoding="utf-8") as fin:
        data_list = json.load(fin)
    new_data_list = []
    for idx, item in enumerate(data_list):
        query = item["query"].strip()
        passages = item["passages"]
        output = item["output"]
        qid = f"lwy_{idx + 1}"
        user = query
        docs = [{"docid": f"[{i + 1}]", "rank": i + 1, "score": 0.0, "contents": passage} for i, passage in
                enumerate(passages)]
        think_text, answer_text = "", ""
        try:
            think_text, answer_text = extract_think_answer(output)
        except Exception:
            print('格式不对！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！')
        if not think_text:
            think_text = output.replace("<think>", "").replace("</think>", "").replace("<answer>", "").replace(
                "</answer>", "").replace("\n", " ").strip()
        if not answer_text:
            if '<answer>' in output:
                answer_text = output.split('<answer>')[-1].replace("<think>", "").replace("</think>", "").replace(
                    "<answer>", "").replace(
                    "</answer>", "").replace("\n", " ").strip()
        thinks = {"DeepSeek-R1": think_text}
        dataset = "LWY_260330"
        final_num_str = answer_text

        output_item = {
            "qid": qid,
            "step": 0,
            "user": user,
            "label": [],
            "docs": docs,
            "prompt": "",
            "thinks": thinks,
            "dataset": dataset,
            "final_num_str": final_num_str,
        }
        new_data_list.append(output_item)
    with open(jsonl_output_path, "w", encoding="utf-8") as fout:
        for item in new_data_list:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")


def rl_6k_multi_think_build_framework_260330(jsonl_path, jsonl_output_path):
    data_list = []
    with open(jsonl_path, "r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                data_list.append(json.loads(line))
    new_data_list = []
    for idx, item in enumerate(data_list):
        query = item["query"].strip()
        passages = item["passages"]
        initial_list = item["initial_list"]
        qid = f"lwy2_{idx + 1}"
        user = query
        docs = [{"docid": initial_list[i], "rank": i + 1, "score": 0.0, "contents": passage} for i, passage in
                enumerate(passages)]
        dataset = item["dataset"]
        label = item["label"]
        relevant_docids = item["relevant_docids"]

        output_item = {
            "qid": qid,
            "step": 0,
            "user": user,
            "label": relevant_docids,
            "docs": docs,
            "prompt": "",
            "thinks": {},
            "dataset": dataset,
            "final_num_str": label,
        }
        new_data_list.append(output_item)
    with open(jsonl_output_path, "w", encoding="utf-8") as fout:
        for item in new_data_list:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")


def split_jsonl_by_passage_len(input_path, output_dir):
    groups = defaultdict(list)
    with open(input_path, "r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                item = json.loads(line)
                p_len = len(item.get("docs", []))
                groups[p_len].append(item)
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    for num, items in groups.items():
        output_path = os.path.join(
            output_dir,
            f"{base_name}_{num}.jsonl"
        )
        with open(output_path, "w", encoding="utf-8") as fout:
            for item in items:
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")


def sample_jsonl(input_path, k, output_path=None):
    """
    从 jsonl 文件随机抽取 k 条数据
    input_path: 输入 jsonl 文件
    k: 抽取条数
    output_path: 若提供则保存为新的 jsonl
    """
    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    if k > len(lines):
        raise ValueError("k 大于文件总行数")
    sampled = random.sample(lines, k)
    data = [json.loads(line) for line in sampled]
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return data


def get_6k_sft_data(file_path, json_output_path, system_prompt_template, instruction_prompt_template):
    results = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            data = strip_strings(data)
            user = data["user"]
            docs = data["docs"]
            think = data["think"]
            # passages
            passages_list = []
            for i, doc in enumerate(docs, start=1):
                passages_list.append(f"[{i}] {doc['contents'].strip()}")
            passages_text = "\n".join(passages_list)
            passages_num = len(docs)
            # $${PASSAGES_NUM}$$ $${QUERY}$$ $${PASSAGES}$$
            instruction = (
                instruction_prompt_template
                .replace("$${PASSAGES_NUM}$$", str(passages_num))
                .replace("$${QUERY}$$", user)
                .replace("$${PASSAGES}$$", passages_text)
            )
            sft_item = {
                "system": system_prompt_template,
                "instruction": instruction,
                "output": think
            }
            results.append(sft_item)
    # 写入json
    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Total samples: {len(results)}")


def get_6k_rl_data(file_path, jsonl_output_path, parquet_output_path, system_prompt_template,
                   instruction_prompt_template):
    results = []
    with open(file_path, "r", encoding="utf-8") as f, \
            open(jsonl_output_path, "w", encoding="utf-8") as out:
        for idx, line in enumerate(f):
            data = json.loads(line)
            data = strip_strings(data)
            # qid = data["qid"].strip()
            # step = data["step"]
            user = data["user"].strip()
            label = data["label"]
            docs = data["docs"]
            dataset = data["dataset"].strip()
            final_num_str = data["final_num_str"].strip()
            passages_text = "\n".join([f"[{i + 1}] {doc['contents'].strip()}" for i, doc in enumerate(docs)])
            passages_num = len(docs)
            # $${PASSAGES_NUM}$$ $${QUERY}$$ $${PASSAGES}$$
            instruction = (
                instruction_prompt_template
                .replace("$${PASSAGES_NUM}$$", str(passages_num))
                .replace("$${QUERY}$$", user)
                .replace("$${PASSAGES}$$", passages_text)
            ).strip()
            prompt = [
                {"role": "system", "content": system_prompt_template},
                {"role": "user", "content": instruction}
            ]
            real_label = final_num_str
            initial_list = [doc["docid"] for doc in docs]
            num_list = [int(final_num.strip().strip("[]").strip()) for final_num in final_num_str.split(">") if
                        final_num.strip().strip("[]").strip()]
            if len(docs) != len(num_list):
                raise ValueError(f"docs length {len(docs)} != num_list length {len(num_list)}")
            final_list = [docs[num - 1]["docid"] for num in num_list]
            relevant_docids = label

            reward_model = {"ground_truth": final_num_str, "style": "rule"}
            extra_info = {"final_list": final_list, "index": idx, "initial_list": initial_list,
                          "relevant_docids": relevant_docids, "split": "train"}

            result_data = {
                "prompt": prompt, "label": real_label, "initial_list": initial_list, "final_list": final_list,
                "relevant_docids": relevant_docids, "dataset": dataset, "data_source": "ranking", "ability": "ranking",
                "reward_model": reward_model, "extra_info": extra_info
            }
            # 写 jsonl
            out.write(json.dumps(result_data, ensure_ascii=False) + "\n")
            # 收集用于 parquet
            results.append(result_data)
    # 保存 parquet
    df = pd.DataFrame(results)
    df.to_parquet(parquet_output_path, index=False)


if __name__ == '__main__':
    sft_6k_multi_think_build_framework_260330(
    r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\tfrank_qp.json",
    r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\tfrank_build.jsonl"
    )

    # process_jsonl_tfrank(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\tfrank-msmarco-id-only-think-listwise-qwen3.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\tfrank_qp.json"
    # )

    r"""
    input_file = r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\train.parquet"
    output_file = r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\train.jsonl"
    parquet_to_jsonl(input_file, output_file)
    input_file = r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\val.parquet"
    output_file = r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\val.jsonl"
    parquet_to_jsonl(input_file, output_file)"""

    # process_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\train.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\formed\train_formed.jsonl"
    # )
    # process_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\val.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\formed\val_formed.jsonl"
    # )
    r"""
    rl_6k_multi_think_build_framework_260330(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\formed\train_formed.jsonl",
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\build\train_build.jsonl"
    )
    rl_6k_multi_think_build_framework_260330(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\formed\val_formed.jsonl",
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\build\val_build.jsonl"
    )"""
    # get_6k_rl_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\build\train_build.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\output_data_p1\train_p1.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\output_data_p1\train_p1.parquet",
    #     system_prompt_pn,
    #     instruction_prompt_p1
    # )
    # get_6k_rl_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\build\val_build.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\output_data_p1\val_p1.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\output_data_p1\val_p1.parquet",
    #     system_prompt_pn,
    #     instruction_prompt_p1
    # )
    #
    # get_6k_rl_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\build\train_build.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\output_data_p2\train_p2.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\output_data_p2\train_p2.parquet",
    #     system_prompt_pn,
    #     instruction_prompt_p2
    # )
    # get_6k_rl_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\build\val_build.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\output_data_p2\val_p2.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402\output_data_p2\val_p2.parquet",
    #     system_prompt_pn,
    #     instruction_prompt_p2
    # )

    # get_6k_sft_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401\merged\reasonrank_sft-data_p1_DeepSeek_V3_2.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401\final\reasonrank_sft-data_p1_DeepSeek_V3_final.json",
    #     system_prompt_pn,
    #     instruction_prompt_p1
    # )
    # get_6k_sft_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401\merged\reasonrank_sft-data_p2_DeepSeek_V3_2.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401\final\reasonrank_sft-data_p2_DeepSeek_V3_final.json",
    #     system_prompt_pn,
    #     instruction_prompt_p2
    # )

    r"""I will provide you with $${PASSAGES_NUM}$$ passages, each indicated by a numerical identifier []. Rank the passages based on their relevance to the search query: $${QUERY}$$.

    $${PASSAGES}$$

    Search Query: $${QUERY}$$.

    Rank the $${PASSAGES_NUM}$$ passages above based on their relevance to the search query. All the passages should be included and listed using identifiers, in descending order of relevance. The format of the answer should be [] > [], e.g., [2] > [1]."""

    # sample_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\output_data_p1\train_with_qp_build_framework.jsonl",
    #     100,
    #     output_path=r"D:\PythonCode\PhoneAgent\0_reasonrank\260331-2\train_with_qp_build_framework_sample_100.jsonl"
    # )

    # sample_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\output_data_p1\reasonrank_sft-data_qp_build_framework.jsonl",
    #     20,
    #     output_path=r"D:\PythonCode\PhoneAgent\0_reasonrank\260331\reasonrank_sft-data_qp_build_framework_sample_20.jsonl"
    # )
    # sample_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\output_data_p1\train_with_qp_build_framework.jsonl",
    #     20,
    #     output_path=r"D:\PythonCode\PhoneAgent\0_reasonrank\260331\train_with_qp_build_framework_sample_20.jsonl"
    # )
    # sample_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260331-2\sft_rl_data_sample_40.jsonl",
    #     2,
    #     output_path=r"D:\PythonCode\PhoneAgent\0_reasonrank\260331-2\sft_rl_data_sample_2.jsonl"
    # )

    # split_jsonl_by_passage_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\output_data_p1\reasonrank_sft-data_qp_build_framework.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\sft-p1")
    # split_jsonl_by_passage_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\output_data_p1\train_with_qp_build_framework.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\rl"
    # )

    # rl_6k_multi_think_build_framework_260330(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\train_with_qp.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\output_data_p1\train_with_qp_build_framework.jsonl"
    # )
    # sft_6k_multi_think_build_framework_260330(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\reasonrank_sft-data_qp.json",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\output_data_p1\reasonrank_sft-data_qp_build_framework.jsonl"
    # )

    # print(count_bracket_numbers_json_v2(r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\reasonrank_sft-data_qp.json"))
    # print(count_bracket_numbers_jsonl_v2(r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\train_with_qp.jsonl"))

    # process_json(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\reasonrank_sft-data.json",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\reasonrank_sft-data_qp.json"
    # )
    # 调用
    # process_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\train.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\train_with_qp.jsonl"
    # )

    # print(count_search_query_distribution_json(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\reasonrank_sft-data.json"
    # ))
    #
    # print(count_search_query_distribution(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\train.jsonl"
    # ))
    #
    # print(count_bracket_numbers(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\train.jsonl"
    # ))
    # print(count_bracket_numbers_json(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260330\reasonrank_sft-data.json"
    # ))
    # print(get_query_and_passages(
    #     """I will provide you with 20 passages, each indicated by a numerical identifier []. Rank the passages based on their relevance to the search query: where is a elephant habitat.\n\n[1] Elephant Habitat. 1  Elephants make home in a variety of habitats including tropical and subtropical zones. 2  Their habitat ranges from dry deciduous forests, savannas (such as mixed woodland and grassland mosaics), semi-deserts, and evergreen rainforests.lephant Habitat. 1  Elephants make home in a variety of habitats including tropical and subtropical zones. 2  Elephants are normally mixed feeders as they feed on many different plants\n[2] Elephant Natural Habitat. Elephants are able to survive in a variety of different locations because of the huge variety of food sources that they consume. Many people assume that elephants that are in the wild only live in the grasslands.While that is one of their main habitats, they can also be found in the desert of the Savannah, forest areas, where there are swamps, and everything in between.hen elephants can freely roam though in their natural habitat they actually do lots of good for the environment.\n[3] This is because they elephant is well known to being intelligent and capable of experiencing the same emotions as humans. Humans are the only real predators of elephants. The fact that we continue to destroy the natural habitat where these animals live is upsetting.Thanks to the efforts of many conservation groups pressure is being placed on governments and on society to stop these changes.his is because they elephant is well known to being intelligent and capable of experiencing the same emotions as humans. Humans are the only real predators of elephants. The\n[4] Elephant Natural Habitat. Elephants are able to survive in a variety of different locations because of the huge variety of food sources that they consume. Many people assume that elephants that are in the wild only live in the grasslands.While that is one of their main habitats, they can also be found in the desert of the Savannah, forest areas, where there are swamps, and everything in between.he habitat for elephants in captivity is a far cry from what they experience in the wild. Most zoos\n[5] Elephant Natural Habitat. Elephants are able to survive in a variety of different locations because of the huge variety of food sources that they consume. Many people assume that elephants that are in the wild only live in the grasslands. While that is one of their main habitats, they can also be found in the desert of the Savannah, forest areas, where there are swamps, and everything in between.\n[6] Elephant Natural Habitat. Elephants are able to survive in a variety of different locations because of the huge variety of food sources that they consume. Many people assume that elephants that are in the wild only live in the grasslands.While that is one of their main habitats, they can also be found in the desert of the Savannah, forest areas, where there are swamps, and everything in between.he habitat for elephants in captivity is a far cry from what they experience in the wild. Most zoos\n[7] Elephant Natural Habitat. Elephants are able to survive in a variety of different locations because of the huge variety of food sources that they consume. Many people assume that elephants that are in the wild only live in the grasslands.While that is one of their main habitats, they can also be found in the desert of the Savannah, forest areas, where there are swamps, and everything in between.They form emigrational paths that they continue to follow year after year. This allows them to take advantage\n[8] In Elephants. Elephants are found in large numbers in Africa and South Asia. They inhabit the Savannahs of Africa and the dense rain forests of South Asia. Their natural habitat usually sur … rounds abundant water sources like lakes and rivers.frican Bush Elephants are herbivorus so they need a habitat where there is lots of vegetation. They typically ingest an average of 225 kg of vegetable matter daily.\n[9] Elephant Natural Habitat. Elephants are able to survive in a variety of different locations because of the huge variety of food sources that they consume. Many people assume that elephants that are in the wild only live in the grasslands. While that is one of their main habitats, they can also be found in the desert of the Savannah, forest areas, where there are swamps, and everything in between. They form emigrational paths that they continue to follow year after year.\n[10] Elephants are one of those species of animals that can adapt to almost any habitat. Forests, woodlands, grassy plains, savanna, swamps and deserts are some of the ecosystems where they easily survive.he African Bush elephant or the African Savanna elephant, commonly recognized as the Bush elephant, is the largest of the two species of the elephants that exist in Africa. These elephants are characterized by a short neck, huge head, two large ears that keep the body cool, and have\n[11] Elephants live in a fairly wide range of habitats. The African Bush Elephant for example lives mostly in grassland habitats known as savannah.However, there is an isolated population living in the Namib desert. The African Forest Elephant as its name suggests lives in rainforests of Western Africa.lephants live in a fairly wide range of habitats. The African Bush Elephant for example lives mostly in grassland habitats known as savannah.\n[12] The African Bush elephant or the African Savanna elephant, commonly recognized as the Bush elephant, is the largest of the two species of the elephants that exist in Africa. These elephants are characterized by a short neck, huge head, two large ears that keep the body cool, and have a rotund body.lephants are one of those species of animals that can adapt to almost any habitat. Forests, woodlands, grassy plains, savanna, swamps and deserts are some of the ecosystems\n[13] A Quick Look Into The Elephant's Habitat. In studying an elephant's habitat, the first thing one encounters is the fact that there are several species of elephant, and the habitat of one species can be different from that of another, though the differences are not normally all that great.\n[14] Relation Between Elephants and Humans. The relationship between humans and elephants has had its ups and downs. Some people are out to destroy them, thinking that hunting of these massive animals is the ultimate thrill.his is because they elephant is well known to being intelligent and capable of experiencing the same emotions as humans. Humans are the only real predators of elephants. The fact that we continue to destroy the natural habitat where these animals live is upsetting.\n[15] Unfortunately, because of massive poaching for ivory and the destruction of much of the elephant's natural habitat, most African Elephants are now restricted to the protection of national parks. Not so long ago, however, they freely followed age-old seasonal migration routes from one habitat to another.nfortunately, because of massive poaching for ivory and the destruction of much of the elephant's natural habitat, most African Elephants are now restricted to the protection of national parks. Not so long ago, however, they freely\n[16] Elephant Habitat. 1  Elephants make home in a variety of habitats including tropical and subtropical zones. 2  Their habitat ranges from dry deciduous forests, savannas (such as mixed woodland and grassland mosaics), semi-deserts, and evergreen rainforests.he elephants (Elephantidae) are the largest living land mammals on earth and we have gathered interesting elephants facts for kids. They are powerful enough to knock down whole trees. Elephants are recognized\n[17] Asian elephants are found in Ind … ia, Sri Lanka, China, and Southeast  Asia.   Elephants are currently an endangered species because of the  hunting of their ivory tusks. Furthermore, due to the hunting,  their habitat area is decreasing by a large amount.nfortunately, because of massive poaching for ivory and the destruction of much of the elephant's natural habitat, most African Elephants are now restricted to the protection of national parks. Not so long ago, however, they freely\n[18] They are adapted to living where the summers are long and hot, rain is sparse and winters are cold and quite dry. Many species are also herbivores. Some animals graze on grass such as sheep, mice and Grouse.   THE ELEPHANT   The African Elephant for example lives mostly in grassland habitats.\n[19] Elephants are found in a variety of habitats-from the Kalahari Desert in Africa to the Rainforests of India and Indonesia. They are also common in the African Savanna, Sri Lankan Forests and Congo Basin.The Savanna Elephant is also called the African Elaphant, and is the largest land animal alive today.lephants live in a fairly wide range of habitats. The African Bush Elephant for example lives mostly in grassland habitats known as savannah.\n[20] Elephant Habitat. 1  Elephants make home in a variety of habitats including tropical and subtropical zones. 2  Their habitat ranges from dry deciduous forests, savannas (such as mixed woodland and grassland mosaics), semi-deserts, and evergreen rainforests.\nSearch Query: where is a elephant habitat.\nRank the 20 passages above based on their relevance to the search query. All the passages should be included and listed using identifiers, in descending order of relevance. The format of the answer should be [] > [], e.g., [2] > [1]."""
    # ))
