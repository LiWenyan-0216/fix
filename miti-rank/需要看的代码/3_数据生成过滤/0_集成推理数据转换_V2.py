import json
import os
import random
import re

import pandas as pd

from prompts import multi_thinks_system_prompt, multi_thinks_instruction, multi_thinks_output
from collections import defaultdict
from utils import strip_strings


def build_fixed_think(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as fin, \
            open(output_path, "w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            final_num_str = obj["final_num_str"].strip()
            think = obj["thinks"]["DeepSeek-R1"].strip()
            new_think = (
                    "<think>" + think + "\n\nSo final order: " + final_num_str + f"</think> <answer> {final_num_str} </answer>")
            if "thinks" not in obj:
                obj["thinks"] = {}
            obj["thinks"]["DeepSeek-R1-new"] = new_think
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print("✅ 处理完成，输出文件:", output_path)


def split_jsonl_by_think(input_dir, empty_output_path, done_output_path):
    """
    input_dir: 存放多个jsonl的目录
    empty_output_path: think为空的数据输出文件
    done_output_path: think不为空的数据输出文件
    """
    empty_count = 0
    done_count = 0
    with open(empty_output_path, "w", encoding="utf-8") as fout_empty, \
            open(done_output_path, "w", encoding="utf-8") as fout_done:
        for file in sorted(os.listdir(input_dir)):
            if not file.endswith(".jsonl"):
                continue
            file_path = os.path.join(input_dir, file)
            print("处理文件:", file_path)
            with open(file_path, "r", encoding="utf-8") as fin:
                for line_no, line in enumerate(fin, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        print(f"JSON解析失败 {file_path}:{line_no}")
                        continue
                    think = obj.get("think", "")
                    if not think or think is None or think.strip() == "":
                        fout_empty.write(json.dumps(obj, ensure_ascii=False) + "\n")
                        empty_count += 1
                    else:
                        fout_done.write(json.dumps(obj, ensure_ascii=False) + "\n")
                        done_count += 1

    print("✅ 处理完成")
    print("think为空:", empty_count)
    print("think不为空:", done_count)


def merge_thinks(main_jsonl, folder_path, output_path, is_need_main_think=True):
    """
    main_jsonl: 主jsonl路径
    folder_path: 存放多个jsonl文件的文件夹（包含主文件）
    output_path: 合并后的输出文件
    """
    keep_fields = ["dataset", "qid", "step", "user", "label", "docs", "final_num_str"]
    file_data = {}
    # 读取所有jsonl建立 qid 索引
    for file in os.listdir(folder_path):
        if not file.endswith(".jsonl"):
            continue
        file_path = os.path.join(folder_path, file)
        file_name = os.path.splitext(file)[0]
        qid_map = {}
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                qid = obj.get("qid")
                if qid is not None:
                    qid_map[qid] = obj
        file_data[file_name] = qid_map
    main_name = os.path.splitext(os.path.basename(main_jsonl))[0]
    miss_qid_count = 0
    empty_think_count = 0
    empty_answer_count = 0
    with open(main_jsonl, "r", encoding="utf-8") as fin, \
            open(output_path, "w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, 1):
            main_data = json.loads(line)
            qid = main_data.get("qid")
            # 只保留指定字段
            new_obj = {k: main_data.get(k) for k in keep_fields}
            thinks = {}
            for file_name, qid_map in file_data.items():
                obj = qid_map.get(qid)
                if not obj:
                    if file_name != main_name:
                        print(f"⚠️ qid {qid} 在文件 {file_name} 中未找到")
                        miss_qid_count += 1
                    continue
                if file_name == main_name:
                    if is_need_main_think:
                        think = obj.get("thinks", {}).get("DeepSeek-R1-new", "")
                        answer = obj.get("final_num_str", "")
                    else:
                        think, answer = "", ""
                else:
                    think = obj.get("think", "")
                    answer = obj.get("answer", "")
                    if not think or str(think).strip() == "":
                        print(f"⚠️ qid {qid} 在文件 {file_name} 中 think 为空")
                        empty_think_count += 1
                    if not answer or str(answer).strip() == "":
                        print(f"⚠️ qid {qid} 在文件 {file_name} 中 answer 为空")
                        empty_answer_count += 1
                if think and answer:
                    thinks[file_name] = {
                        "think": think,
                        "answer": answer
                    }
            new_obj["thinks"] = thinks
            fout.write(json.dumps(new_obj, ensure_ascii=False) + "\n")
    print("✅ 合并完成:", output_path)
    print("缺失qid数量:", miss_qid_count)
    print("think为空数量:", empty_think_count)
    print("answer为空数量:", empty_answer_count)


think_pattern = re.compile(r"<think>(.*?)</think>", re.S)
answer_pattern = re.compile(r"<answer>(.*?)</answer>", re.S)


# rank_pattern = re.compile(r"\[\d+\]\s*>\s*\[\d+\]")


def normalize_thinks_jsonl(in_file, out_file):
    with open(in_file, "r", encoding="utf-8") as fin, \
            open(out_file, "w", encoding="utf-8") as fout:
        for line_id, line in enumerate(fin):
            data = json.loads(line)
            thinks = data.get("thinks", {})
            new_thinks = {}
            for model_name, obj in thinks.items():
                raw_think = obj.get("think", "") or ""
                if raw_think is None:
                    raw_think = ""
                raw_think = raw_think.strip()
                if raw_think:
                    field_answer = obj.get("answer", "") or ""
                    has_think_l = "<think>" in raw_think
                    has_think_r = "</think>" in raw_think
                    has_ans_l = "<answer>" in raw_think
                    has_ans_r = "</answer>" in raw_think
                    # print(line_id, model_name, "think:", has_think_l, has_think_r, "answer:", has_ans_l, has_ans_r)
                    answer = ""
                    m = answer_pattern.search(raw_think)
                    if m:
                        # 先尝试使用 answer_pattern 匹配
                        answer = m.group(1).replace("<answer>", "").replace("</answer>", "").strip()
                    elif has_ans_l and has_ans_r:
                        print("elif has_ans_l and has_ans_r:")
                        answer = raw_think.split("<answer>")[1].split("</answer>")[0].replace("<answer>", "").replace(
                            "</answer>", "").strip()
                    elif has_ans_l:
                        print("elif has_ans_l:")
                        answer = raw_think.split("<answer>")[1].replace("<answer>", "").replace("</answer>", "").strip()
                    if not answer:
                        if field_answer:
                            print("if not answer: if field_answer:")
                            answer = field_answer.replace("<answer>", "").replace("</answer>", "").strip()
                    raw_think = re.sub(r"<answer>.*?</answer>", "", raw_think, flags=re.S)
                    raw_think = raw_think.split("<answer>")[0]
                    raw_think = raw_think.replace("<answer>", "").replace("</answer>", "").strip()
                    if not answer:
                        if "So final order" not in raw_think:
                            print("if not answer: if \"So final order\" not in raw_think:")
                            continue
                    m = think_pattern.search(raw_think)
                    if m:
                        think = m.group(1).replace("<think>", "").replace("</think>", "").strip()
                    elif has_think_l and has_think_r:
                        print("elif has_think_l and has_think_r:")
                        think = raw_think.split("<think>")[1].split("</think>")[0].replace("<think>", "").replace(
                            "</think>", "").strip()
                    elif has_think_l:
                        print("elif has_think_l:")
                        think = raw_think.split("<think>")[1].replace("<think>", "").replace("</think>", "").strip()
                    elif has_think_r:
                        print("elif has_think_r:")
                        think = raw_think.split("</think>")[0].replace("<think>", "").replace("</think>", "").strip()
                    else:
                        print("else:")
                        print(raw_think)
                        print("=============================================")
                        think = raw_think.replace("<think>", "").replace("</think>", "").strip()
                    think = think.replace("So_final_order", "So final order")
                    if "So final order" not in think and answer:
                        print("if \"So final order\" not in think and answer:")
                        print(think)
                        print(answer)
                        print("=============================================")
                        think = think.rstrip() + "\n\nSo final order: " + answer.strip()
                    new_thinks[model_name] = {
                        "think": think
                    }
            data["thinks"] = new_thinks
            fout.write(json.dumps(data, ensure_ascii=False) + "\n")


def gen_multi_thinks_sft_data(
        input_path,
        multi_thinks_system_prompt,
        multi_thinks_instruction,
        multi_thinks_output,
        output_path
):
    # multi_thinks_instruction:$${PASSAGES_NUM}$$ $${REASON_NUM}$$ $${START}$$ $${END}$$ $${QUERY}$$ $${PASSAGES}$$ $${REASONS}$$ multi_thinks_output:$${ANSWER}$$
    with open(input_path, "r", encoding="utf-8") as fin, \
            open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            data = json.loads(line)
            query = data.get("user", "")
            answer = data.get("final_num_str", "")
            docs = data.get("docs", [])
            thinks = data.get("thinks", {})
            passages_num = len(docs)
            start = 1
            end = passages_num
            # passages
            passages_list = []
            for i, doc in enumerate(docs, start=1):
                passages_list.append(f"[{i}] {doc['contents'].strip()}")
            passages_text = "\n".join(passages_list)
            # 只保留非空 think
            valid_thinks = []
            for v in thinks.values():
                t = v.get("think", "").strip()
                if t:
                    valid_thinks.append(t)
            # reasoning traces
            # 随机选两个
            selected = random.sample(valid_thinks, 2)
            reasons = []
            for i, t in enumerate(selected):
                label = chr(ord("A") + i)
                reasons.append(f"[{label}] <think>{t}</think>")
            reasons_text = "\n".join(reasons)
            instruction = (
                multi_thinks_instruction
                .replace("$${PASSAGES_NUM}$$", str(passages_num))
                .replace("$${REASON_NUM}$$", str(len(reasons)))
                .replace("$${START}$$", str(start))
                .replace("$${END}$$", str(end))
                .replace("$${QUERY}$$", query)
                .replace("$${PASSAGES}$$", passages_text)
                .replace("$${REASONS}$$", reasons_text)
            )
            output = multi_thinks_output.replace("$${ANSWER}$$", answer)
            sft_item = {
                "system": multi_thinks_system_prompt,
                "instruction": instruction,
                "output": output
            }
            fout.write(json.dumps(sft_item, ensure_ascii=False) + "\n")


def stat_thinks_len(file_path):
    stat = defaultdict(list)
    total = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            qid = data.get("qid")
            thinks = data.get("thinks", {})
            l = len(thinks)
            stat[l].append(qid)
            total += 1
    print("total samples:", total)
    print("\nthink长度 -> 样本数")
    for k in sorted(stat):
        print(f"{k}: {len(stat[k])}")
    print("\n示例qid:")
    for k in sorted(stat):
        if k != 4:
            print(f"\nthink长度 {k} 的 qid 示例:")
            print(stat[k])


def jsonl_to_json(jsonl_path, json_path):
    data_list = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data_list.append(json.loads(line))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data_list, f, ensure_ascii=False, indent=2)
    print(f"转换完成，共 {len(data_list)} 条数据")


def gen_multi_thinks_rl_data(
        input_path,
        multi_thinks_system_prompt,
        multi_thinks_instruction,
        jsonl_output_path,
        parquet_output_path
):
    results = []
    with open(input_path, "r", encoding="utf-8") as fin, \
            open(jsonl_output_path, "w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            data = json.loads(line)
            data = strip_strings(data)
            dataset = data["dataset"].strip()
            qid = data["qid"].strip()
            step = data["step"]
            user = data["user"].strip()
            label = data["label"]
            docs = data["docs"]
            final_num_str = data["final_num_str"].strip()
            thinks = data["thinks"]
            passages_text = "\n".join([f"[{i + 1}] {doc['contents'].strip()}" for i, doc in enumerate(docs)])
            passages_num = len(docs)

            # 只保留非空 think
            valid_thinks = []
            for v in thinks.values():
                t = v.get("think", "").strip()
                if t:
                    valid_thinks.append(t)

            # reasoning traces
            # 随机选两个
            selected = random.sample(valid_thinks, min(2, len(valid_thinks)))
            reasons = []
            for i, t in enumerate(selected):
                en_num = chr(ord("A") + i)
                reasons.append(f"[{en_num}] <think>{t}</think>")
            reasons_text = "\n".join(reasons)

            instruction = (
                multi_thinks_instruction
                .replace("$${PASSAGES_NUM}$$", str(passages_num))
                .replace("$${REASON_NUM}$$", str(len(reasons)))
                .replace("$${START}$$", str(1))
                .replace("$${END}$$", str(passages_num))
                .replace("$${QUERY}$$", user)
                .replace("$${PASSAGES}$$", passages_text)
                .replace("$${REASONS}$$", reasons_text)
            ).strip()

            prompt = [
                {"role": "system", "content": multi_thinks_system_prompt},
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
            fout.write(json.dumps(result_data, ensure_ascii=False) + "\n")
            # 收集用于 parquet
            results.append(result_data)
    # 保存 parquet
    df = pd.DataFrame(results)
    df.to_parquet(parquet_output_path, index=False)


def merge_thinks_V2(base_file, other_files, output_file):
    files = [base_file] + other_files
    data_map = {}
    file_keys = []
    # 读取所有文件
    for file in files:
        key = os.path.basename(file).replace(".jsonl", "")
        file_keys.append(key)
        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                qid = item["qid"]
                if qid not in data_map:
                    data_map[qid] = {
                        "qid": item.get("qid"),
                        "step": item.get("step"),
                        "user": item.get("user"),
                        "dataset": item.get("dataset"),
                        "final_num_str": item.get("final_num_str"),
                        "label": item.get("label"),
                        "docs": item.get("docs"),
                        "thinks": {}
                    }
                data_map[qid]["thinks"][key] = {"think": item.get("think"), "answer": item.get("answer")}
    # 写入新文件
    with open(output_file, "w", encoding="utf-8") as f:
        for item in data_map.values():
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"完成，共写入 {len(data_map)} 条数据")


def modify_parquet_fields(input_path, output_path, rank_type="ranking_2"):
    df = pd.read_parquet(input_path)
    df["data_source"] = rank_type
    df["ability"] = rank_type
    df.to_parquet(output_path, index=False)
    print("修改完成并保存到:", output_path)


if __name__ == '__main__':
    modify_parquet_fields(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260428-无推理视角-与22日区别是-train经过label迁移\output_data\train_merged_15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt.parquet",
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260430-无推理视角-与28日区别是-ranking_mpt_0427\train_merged_15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260430_v1_ranking_mpt_0427.parquet",
        rank_type="ranking_multi_perspective_thinks_0427"
    )
    modify_parquet_fields(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260428-无推理视角-与22日区别是-train经过label迁移\output_data\val_p1p2_multi_perspective_thinks_rl_fixed_260417_lwycheck0428_v1_ranking_mpt.parquet",
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260430-无推理视角-与28日区别是-ranking_mpt_0427\val_p1p2_multi_perspective_thinks_rl_fixed_260417_lwycheck_260430_v1_ranking_mpt_0427.parquet",
        rank_type="ranking_multi_perspective_thinks_0427"
    )


    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260428-无推理视角-与22日区别是-train经过label迁移\output_data\train_merged_15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mix.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260428-无推理视角-与22日区别是-train经过label迁移\output_data\train_merged_15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260428-无推理视角-与22日区别是-train经过label迁移\output_data\val_p1p2_multi_perspective_thinks_rl_fixed_260417_lwycheck0428_v1.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260428-无推理视角-与22日区别是-train经过label迁移\output_data\val_p1p2_multi_perspective_thinks_rl_fixed_260417_lwycheck0428_v1_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-2\fixed\train_p1p2_multi_perspective_thinks_rl_fixed_260417_ranking_mpt.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260427\train_p1p2_multi_perspective_thinks_rl_fixed_260417_ranking_mpt_0427.parquet",
    #     rank_type="ranking_multi_perspective_thinks_0427"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-2\fixed\val_p1p2_multi_perspective_thinks_rl_fixed_260417_ranking_mpt.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260427\val_p1p2_multi_perspective_thinks_rl_fixed_260417_ranking_mpt_0427.parquet",
    #     rank_type="ranking_multi_perspective_thinks_0427"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\数据处理train-00000-of-00001\rl_无推理视角\train-00000-of-00001_with_ground_truth_rl_v1_260422.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\数据处理train-00000-of-00001\rl_无推理视角\train-00000-of-00001_with_ground_truth_rl_v1_260422_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260422\tfrank\tfrank_p1p2_multi_perspective_thinks_260422_right_rl_ge_p80.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260422\tfrank\tfrank_p1p2_multi_perspective_thinks_260422_right_rl_ge_p80_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260422\rl\train-00000-of-00001_no_ground_truth_and_final_list_rl.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260422\rl\train-00000-of-00001_no_ground_truth_and_final_list_rl_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # "[5] > [17] > [18] > [6] > [3] > [20] > [12] > [1] > [8] > [14] > [2] > [19] > [16] > [9] > [10] > [4] > [7] > [13] > [11] > [15]"
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260422\multi_perspective_thinks\train_rl_p1p2_multi_perspective_thinks_260421.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260422\multi_perspective_thinks\train_rl_p1p2_multi_perspective_thinks_260421_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260422\multi_perspective_thinks\val_rl_p1p2_multi_perspective_thinks_260421.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260422\multi_perspective_thinks\val_rl_p1p2_multi_perspective_thinks_260421_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\数据处理train-00000-of-00001\rl\train-00000-of-00001_no_ground_truth_rl.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\数据处理train-00000-of-00001\rl\train-00000-of-00001_no_ground_truth_rl_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\数据处理train-00000-of-00001\rl\train-00000-of-00001_with_ground_truth_rl.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\数据处理train-00000-of-00001\rl\train-00000-of-00001_with_ground_truth_rl_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )

    # normalize_thinks_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421-2\p1p2_multi_thinks\tfrank_p1p2_multi_thinks_260421.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421-2\p1p2_multi_thinks\tfrank_p1p2_multi_thinks_normalized_260421.jsonl"
    # )

    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421-2\tfrank_build_DeepSeek_V3_p1_final_fixed.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260421-2\tfrank_build_DeepSeek_V3_p1_final_fixed.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260421-2\tfrank_build_DeepSeek_V3_p2_final_fixed.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421-2\p1p2_multi_thinks\tfrank_p1p2_multi_thinks_260421.jsonl"
    # )

    # normalize_thinks_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\normalized\train_rl_p1p2_multi_thinks_260421.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\normalized\train_rl_p1p2_multi_thinks_normalized_260421.jsonl"
    # )
    # normalize_thinks_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\normalized\val_rl_p1p2_multi_thinks_260421.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\normalized\val_rl_p1p2_multi_thinks_normalized_260421.jsonl"
    # )


    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\fixed\val_DeepSeek_V3_p1_final_fixed.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\fixed\val_DeepSeek_V3_p1_final_fixed.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\fixed\val_DeepSeek_V3_p2_final_fixed.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\normalized\val_rl_p1p2_multi_thinks_260421.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\fixed\train_DeepSeek_V3_p1_final_fixed.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\fixed\train_DeepSeek_V3_p1_final_fixed.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\fixed\train_DeepSeek_V3_p2_final_fixed.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\normalized\train_rl_p1p2_multi_thinks_260421.jsonl"
    # )
    #
    # print(stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\normalized\val_rl_p1p2_multi_thinks_260421.jsonl"))
    # print(stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260421\normalized\train_rl_p1p2_multi_thinks_260421.jsonl"))

    # normalize_thinks_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260420\multi_thinks\reasonrank_sft_p1p2_multi_thinks_260420_2.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260420\multi_thinks\reasonrank_sft_p1p2_multi_thinks_normalized_260420_2.jsonl",
    # )

    # print(stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260420\multi_thinks\reasonrank_sft_p1p2_multi_thinks_normalized_260420_2.jsonl"))

    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260420\reasonrank_sft-data_p1_DeepSeek_V3_2_fixed_260420.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260420\reasonrank_sft-data_p1_DeepSeek_V3_2_fixed_260420.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260420\reasonrank_sft-data_p2_DeepSeek_V3_2_fixed_260420.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260420\multi_thinks\reasonrank_sft_p1p2_multi_thinks_260420_2.jsonl"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-3\train_p1p2_multi_perspective_thinks_rl_data_high_ndcg_260417.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-3\train_p1p2_multi_perspective_thinks_rl_data_high_ndcg_260417_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-3\val_p1p2_multi_perspective_thinks_rl_high_ndcg_260417.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-3\val_p1p2_multi_perspective_thinks_rl_high_ndcg_260417_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-2\fixed\train_p1p2_multi_perspective_thinks_rl_fixed_260417.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-2\fixed\train_p1p2_multi_perspective_thinks_rl_fixed_260417_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-2\fixed\train_p1p2_multi_perspective_thinks_rl_fixed_260417.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-2\fixed\train_p1p2_multi_perspective_thinks_rl_fixed_260417_ranking_2.parquet",
    #     rank_type="ranking_2"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-2\fixed\val_p1p2_multi_perspective_thinks_rl_fixed_260417.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-2\fixed\val_p1p2_multi_perspective_thinks_rl_fixed_260417_ranking_mpt.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-2\fixed\val_p1p2_multi_perspective_thinks_rl_fixed_260417.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417-2\fixed\val_p1p2_multi_perspective_thinks_rl_fixed_260417_ranking_2.parquet",
    #     rank_type="ranking_2"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417\train_fixed_260417.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417\train_fixed_260417_ranking_multi_perspective_thinks.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417\train_fixed_260417.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260417\train_fixed_260417_ranking_2.parquet",
    #     rank_type="ranking_2"
    # )

    # import pandas as pd
    #
    # files = [
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\train_tfrank_p1p2_multi_perspective_thinks_rl_data_260416.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\train_tfrank_p1p2_multi_perspective_thinks_rl_data_260416_change_ranking.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\train_tfrank_p1p2_multi_perspective_thinks_rl_data_260416_ranking_2.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\train_tfrank_p1p2_multi_perspective_thinks_rl_data_260416_ranking_multi_perspective_thinks.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\val_p1p2_multi_perspective_thinks_rl_260414_ranking_multi_perspective_thinks.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\val_p1p2_multi_perspective_thinks_rl_260414_ranking_ranking_2.parquet"
    # ]
    #
    # for path in files:
    #     print(f"\n{'=' * 80}")
    #     print("文件:", path)
    #
    #     df = pd.read_parquet(path)
    #
    #     print("\n【data_source 统计】")
    #     print(df["data_source"].value_counts(dropna=False))
    #
    #     print("\n【ability 统计】")
    #     print(df["ability"].value_counts(dropna=False))
    #
    #     print("\n【总样本数】", len(df))

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\train_tfrank_p1p2_multi_perspective_thinks_rl_data_260416.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\train_tfrank_p1p2_multi_perspective_thinks_rl_data_260416_ranking_multi_perspective_thinks.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\train_tfrank_p1p2_multi_perspective_thinks_rl_data_260416.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\train_tfrank_p1p2_multi_perspective_thinks_rl_data_260416_ranking_2.parquet",
    #     rank_type="ranking_2"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260414\output\val_p1p2_multi_perspective_thinks_rl_260414.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\val_p1p2_multi_perspective_thinks_rl_260414_ranking_multi_perspective_thinks.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260414\output\val_p1p2_multi_perspective_thinks_rl_260414.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260416-2\final\val_p1p2_multi_perspective_thinks_rl_260414_ranking_ranking_2.parquet",
    #     rank_type="ranking_2"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260414\output\train_p1p2_multi_perspective_thinks_rl_data_260414.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260414\output\train_p1p2_multi_perspective_thinks_rl_data_260414_change_ranking.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260414\output\val_p1p2_multi_perspective_thinks_rl_260414.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260414\output\val_p1p2_multi_perspective_thinks_rl_260414_change_ranking.parquet",
    #     rank_type="ranking_multi_perspective_thinks"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval\val_p1p2_multi_thinks_rl_260403.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260410-2\val_p1p2_multi_thinks_rl_ranking2_260410.parquet"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train\train_p1p2_multi_thinks_rl_260403.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260410-2\train_p1p2_multi_thinks_rl_ranking2_260410.parquet"
    # )

    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval\val_p1p2_multi_thinks_rl_260403.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260410-2\val_p1p2_multi_thinks_rl_ranking2_260410.parquet"
    # )
    # modify_parquet_fields(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train\train_p1p2_multi_thinks_rl_260403.parquet",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260410-2\train_p1p2_multi_thinks_rl_ranking2_260410.parquet"
    # )

    # stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260410\reasonrank_sft-data_multi_thinks_final_think_DS_260410.jsonl")
    # stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260410\tfrank_build_p1p2_multi_thinks_final_think_DS_260410.jsonl")
    #
    # stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260410\pre_data\reasonrank_sft-data_multi_thinks_final_think_DS_260410_pre.jsonl")
    # stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260410\pre_data\tfrank_build_p1p2_multi_thinks_final_think_DS_260410_pre.jsonl")

    r"""merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\aops_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\aops_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\aops_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\aops_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\biology_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\biology_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\biology_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\biology_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\earth_science_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\earth_science_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\earth_science_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\earth_science_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\economics_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\economics_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\economics_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\economics_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\leetcode_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\leetcode_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\leetcode_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\leetcode_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\pony_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\pony_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\pony_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\pony_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\psychology_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\psychology_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\psychology_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\psychology_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\robotics_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\robotics_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\robotics_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\robotics_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\stackoverflow_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\stackoverflow_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\stackoverflow_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\stackoverflow_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\sustainable_living_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\sustainable_living_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\sustainable_living_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\sustainable_living_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\theoremqa_questions_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\theoremqa_questions_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\theoremqa_questions_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\theoremqa_questions_merge_thinks.jsonl"
    )
    merge_thinks_V2(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\theoremqa_theorems_p1_final.jsonl",
        [
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p1\theoremqa_theorems_p1_final.jsonl",
            r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\output_data_p2\theoremqa_theorems_p2_final.jsonl"
        ],
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260409\merge_thinks\theoremqa_theorems_merge_thinks.jsonl"
    )"""

    # jsonl_to_json(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_sft_260407.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_sft_260407.json"
    # )

    # gen_multi_thinks_sft_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_normalized_260407.jsonl",
    #     multi_thinks_system_prompt,
    #     multi_thinks_instruction,
    #     multi_thinks_output,
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_sft_260407.jsonl"
    # )

    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\aops_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\aops_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\aops_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\aops_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\biology_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\biology_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\biology_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\biology_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\earth_science_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\earth_science_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\earth_science_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\earth_science_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\economics_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\economics_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\economics_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\economics_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\leetcode_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\leetcode_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\leetcode_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\leetcode_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\pony_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\pony_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\pony_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\pony_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\psychology_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\psychology_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\psychology_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\psychology_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\robotics_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\robotics_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\robotics_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\robotics_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\stackoverflow_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\stackoverflow_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\stackoverflow_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\stackoverflow_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\sustainable_living_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\sustainable_living_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\sustainable_living_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\sustainable_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\theoremqa_questions_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\theoremqa_questions_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\theoremqa_questions_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\theoremqa_questions_multi_thinks_test_final_260407.jsonl"
    # )
    # merge_thinks_V2(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\theoremqa_theorems_p1_final.jsonl",
    #     [
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p1\theoremqa_theorems_p1_final.jsonl",
    #         r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\output_data_p2\theoremqa_theorems_p2_final.jsonl"
    #     ],
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260407\final\multi_thinks\theoremqa_theorems_multi_thinks_test_final_260407.jsonl"
    # )

    r""""""
    # merge_thinks(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_260407.jsonl",
    #     is_need_main_think=False
    # )
    # print(stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_260407.jsonl"))
    # normalize_thinks_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_260407.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_normalized_260407.jsonl",
    # )
    # print(stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_normalized_260407.jsonl"))
    # gen_multi_thinks_rl_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_normalized_260407.jsonl",
    #     multi_thinks_system_prompt,
    #     multi_thinks_instruction,
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_rl_260407.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260404\merge_thinks\tfrank_build_p1p2_multi_thinks_rl_260407.parquet"
    # )

    # gen_multi_thinks_rl_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval\val_p1p2_multi_thinks_normalized_260403.jsonl",
    #     multi_thinks_system_prompt,
    #     multi_thinks_instruction,
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval\val_p1p2_multi_thinks_rl_260403.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval\val_p1p2_multi_thinks_rl_260403.parquet"
    # )

    # gen_multi_thinks_rl_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train\train_p1p2_multi_thinks_normalized_260403.jsonl",
    #     multi_thinks_system_prompt,
    #     multi_thinks_instruction,
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train\train_p1p2_multi_thinks_rl_260403.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train\train_p1p2_multi_thinks_rl_260403.parquet"
    # )

    # merge_thinks(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train\train_build.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train\train_p1p2_multi_thinks_260403.jsonl"
    # )
    # merge_thinks(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval\val_build.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval\val_p1p2_multi_thinks_260403.jsonl"
    # )
    # print(stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train\train_p1p2_multi_thinks_260403.jsonl"))
    # print(stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval\val_p1p2_multi_thinks_260403.jsonl"))
    #
    # normalize_thinks_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train\train_p1p2_multi_thinks_260403.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\train\train_p1p2_multi_thinks_normalized_260403.jsonl",
    # )
    # normalize_thinks_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval\val_p1p2_multi_thinks_260403.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260403\eval\val_p1p2_multi_thinks_normalized_260403.jsonl",
    # )

    # merge_thinks(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data\reasonrank_sft-data_qp_build_framework_order.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data\merged\reasonrank_sft-data_7B_8B_DS_multi_thinks_260401.jsonl"
    # )
    # normalize_thinks_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data\merged\reasonrank_sft-data_7B_8B_DS_multi_thinks_260401.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data\merged\reasonrank_sft-data_7B_8B_DS_multi_thinks_normalized_260401.jsonl",
    # )
    # gen_multi_thinks_sft_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data\merged\reasonrank_sft-data_7B_8B_DS_multi_thinks_normalized_260401.jsonl",
    #     multi_thinks_system_prompt,
    #     multi_thinks_instruction,
    #     multi_thinks_output,
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data\merged\reasonrank_sft-data_7B_8B_DS_multi_thinks_sft_260401.jsonl"
    # )
    # print(stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data\merged\reasonrank_sft-data_7B_8B_DS_multi_thinks_normalized_260401.jsonl"))
    # print(stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data\merged\reasonrank_sft-data_7B_8B_DS_multi_thinks_260401.jsonl"))

    # jsonl_to_json(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data\merged\reasonrank_sft-data_7B_8B_DS_multi_thinks_sft_260401.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260402-2\output_data\merged\reasonrank_sft-data_7B_8B_DS_multi_thinks_sft_260401.json"
    # )

    r"""
    # input_path = r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\reasonrank_sft-data_qp_build_framework.jsonl"
    # output_path = r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\So_final_order\reasonrank_sft-data_qp_build_framework_order.jsonl"
    # build_fixed_think(input_path, output_path)

    # merge_thinks(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\merge\reasonrank_sft-data_qp_build_framework_order.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\merge",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\merge\output_data_p1\reasonrank_sft-data_multi_thinks_260401.jsonl"
    # )

    # normalize_thinks_jsonl(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\merge\output_data_p1\reasonrank_sft-data_multi_thinks_260401.jsonl",
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\merge\output_data_p1\reasonrank_sft-data_multi_thinks_normalized_260401.jsonl",
    # )

    # gen_multi_thinks_sft_data(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\merge\output_data_p1\reasonrank_sft-data_multi_thinks_normalized_260401.jsonl",
    #     multi_thinks_system_prompt,
    #     multi_thinks_instruction,
    #     multi_thinks_output,
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\merge\output_data_p1\reasonrank_sft-data_multi_thinks_sft_260401.jsonl"
    # )
    # print(stat_thinks_len(
    #     r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\merge\output_data_p1\reasonrank_sft-data_multi_thinks_normalized_260401.jsonl"))
    jsonl_to_json(
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\merge\output_data\reasonrank_sft-data_multi_thinks_sft_260401.jsonl",
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260401-2\merge\output_data\reasonrank_sft-data_multi_thinks_sft_260401.json"
    )
    """
