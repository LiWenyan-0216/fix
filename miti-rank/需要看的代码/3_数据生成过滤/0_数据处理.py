import json
import os
import pandas as pd
from collections import defaultdict
import numpy as np
from utils import strip_df_strings, strip_strings
from tqdm import tqdm
from transformers import AutoTokenizer


def merge_bright(base_dir, model_names, output_file):
    print("开始收集 dataset 文件...")
    dataset_files = set()
    for model in model_names:
        bright_dir = os.path.join(base_dir, model, "eval", "bright")
        print(f"扫描目录: {bright_dir}")
        if not os.path.exists(bright_dir):
            print(f"目录不存在，跳过: {bright_dir}")
            continue
        for f in os.listdir(bright_dir):
            if f.endswith(".jsonl"):
                dataset_files.add(f)
    dataset_files = sorted(dataset_files)
    print(f"共发现 {len(dataset_files)} 个 dataset 文件")
    with open(output_file, "w") as fout:
        for file in dataset_files:
            dataset = file.replace(".jsonl", "")
            print(f"\n开始处理 dataset: {dataset}")
            grouped = defaultdict(list)
            qid_order = []
            for model in model_names:
                path = os.path.join(base_dir, model, "eval", "bright", file)
                if not os.path.exists(path):
                    print(f"  {model} 没有 {file}，跳过")
                    continue
                print(f"  读取 {model}/{file}")
                line_count = 0
                with open(path) as f:
                    for line in f:
                        data = json.loads(line)
                        data["dataset"] = dataset
                        data["model_name"] = model

                        qid = data.get("qid")
                        new_qid = f"{dataset}_{qid}"
                        data["qid"] = new_qid
                        data["old_qid"] = qid
                        if new_qid not in grouped:
                            qid_order.append(new_qid)
                        grouped[new_qid].append(data)

                        # qid = data.get("qid")
                        # if qid not in grouped:
                        #     qid_order.append(qid)
                        # grouped[qid].append(data)

                        line_count += 1
                print(f"  读取完成: {line_count} 行")
            write_count = 0
            for qid in qid_order:
                for row in grouped[qid]:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    write_count += 1
            print(f"写入完成 dataset={dataset} 共 {write_count} 行")
    print(f"\n全部完成，输出文件: {output_file}")


def count_excel_rows(folder_path):
    total_rows = 0
    for file in os.listdir(folder_path):
        if file.endswith(".xlsx") or file.endswith(".xls"):
            file_path = os.path.join(folder_path, file)
            df = pd.read_excel(file_path)
            rows = max(len(df) - 0, 0)  # pandas默认不把表头算作数据行
            print(f"{file}: {rows} 行")
            total_rows += rows
    print(f"\n总行数（不含表头）：{total_rows}")
    return total_rows


def load_trec(trec_path):
    doc_info = {}
    if not os.path.exists(trec_path):
        raise FileNotFoundError(f"TREC 文件不存在: {trec_path}")
    with open(trec_path) as f:
        for i, line in enumerate(f, 1):
            line = line.rstrip("\n")
            parts = line.split()
            if len(parts) < 6:
                raise ValueError(f"TREC 格式错误: {trec_path} 第{i}行 -> {line}")
            qid = parts[0]
            rank = int(parts[-3])
            score = float(parts[-2])
            # 去掉前两个字段
            rest = line.split(" ", 2)[2]
            # 去掉最后三个字段
            docid = rest.rsplit(" ", 3)[0].strip()
            doc_info[(qid, docid)] = {
                "rank": rank,
                "score": score
            }
    return doc_info
    # def load_trec(trec_path):
    #     doc_info = {}
    #     if not os.path.exists(trec_path):
    #         raise FileNotFoundError(f"TREC 文件不存在: {trec_path}")
    #     with open(trec_path) as f:
    #         for i, line in enumerate(f, 1):
    #             parts = line.strip().split()
    #             if len(parts) < 6:
    #                 raise ValueError(f"TREC 格式错误: {trec_path} 第{i}行 -> {line}")
    #             # 0 Q0 insects_attracted_to_light/Phototaxis_3.txt 1 0.45895862579345703 reasonir
    #             qid = parts[0]
    #             rank = int(parts[-3])
    #             score = float(parts[-2])
    #             # docid 可能含空格
    #             docid = " ".join(parts[2:-3]).strip()
    #             doc_info[(qid, docid)] = {
    #                 "rank": rank,
    #                 "score": score
    #             }
    #     # print(doc_info)
    #     return doc_info


def process_jsonl(input_jsonl, output_jsonl, runs_dir,
                  trec_filename="reasonir_gpt4cot_top100.txt"):
    if not os.path.exists(input_jsonl):
        raise FileNotFoundError(f"输入 jsonl 不存在: {input_jsonl}")
    trec_cache = {}
    with open(input_jsonl) as fin, open(output_jsonl, "w") as fout:
        for line_num, line in enumerate(fin, 1):
            try:
                data = json.loads(line.strip())
            except Exception:
                raise ValueError(f"JSON 解析失败: 第{line_num}行")
            if "dataset" not in data:
                raise KeyError(f"缺少 dataset 字段: 第{line_num}行")
            if "qid" not in data:
                raise KeyError(f"缺少 qid 字段: 第{line_num}行")
            if "old_qid" not in data:
                raise KeyError(f"缺少 old_qid 字段: 第{line_num}行")
            dataset = data["dataset"]
            # qid = str(data["qid"])
            qid = str(data["old_qid"])
            if dataset not in trec_cache:
                dataset_dir = os.path.join(runs_dir, dataset)
                if not os.path.isdir(dataset_dir):
                    raise FileNotFoundError(f"dataset 文件夹不存在: {dataset_dir}")
                trec_path = os.path.join(dataset_dir, trec_filename)
                trec_cache[dataset] = load_trec(trec_path)
            doc_info = trec_cache[dataset]
            docs = data.get("docs")
            if not isinstance(docs, list):
                raise ValueError(f"docs 不是 list: 第{line_num}行")
            new_docs = []
            for doc in docs:
                docid = doc.get("docid", "").strip()
                if not docid:
                    raise ValueError(f"docid 缺失: 第{line_num}行 -> {doc}")
                key = (qid, docid)
                if key not in doc_info:
                    print("missing key:", key)
                    print("example trec key:", next(iter(doc_info)))
                    raise KeyError(
                        f"docid 在 TREC 中不存在: dataset={dataset}, qid={qid}, docid={docid}, 第{line_num}行"
                    )
                new_doc = {
                    "docid": docid,
                    "score": doc_info[key]["score"],
                    "rank": doc_info[key]["rank"],
                    "contents": doc.get("contents", "")
                }
                new_docs.append(new_doc)
            if not new_docs:
                raise ValueError(f"docs 为空: 第{line_num}行")
            new_docs.sort(key=lambda x: x["score"], reverse=True)
            data["docs"] = new_docs
            fout.write(json.dumps(data, ensure_ascii=False) + "\n")


def merge_thinks_by_qid(input_jsonl, output_jsonl):
    qid_data = {}
    with open(input_jsonl) as fin:
        for line_num, line in enumerate(fin, 1):
            data = json.loads(line.strip())
            # 先删除 answer
            data.pop("answer", None)
            if "qid" not in data:
                raise KeyError(f"缺少 qid 字段: 第{line_num}行")
            qid = str(data["qid"])
            model_name = data.pop("model_name", None)
            think = data.pop("think", "")
            if qid not in qid_data:
                data["thinks"] = {}
                qid_data[qid] = data
            if model_name:
                qid_data[qid]["thinks"][model_name] = think
    with open(output_jsonl, "w") as fout:
        for item in qid_data.values():
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")


def merge_bright_v2(base_dir, model_names, output_file):
    output_dir = os.path.dirname(output_file)
    output_suffix = os.path.basename(output_file)
    print("开始收集 dataset 文件...")
    dataset_files = set()
    for model in model_names:
        bright_dir = os.path.join(base_dir, model, "eval", "bright")
        print(f"扫描目录: {bright_dir}")
        if not os.path.exists(bright_dir):
            print(f"目录不存在，跳过: {bright_dir}")
            continue
        for f in os.listdir(bright_dir):
            if f.endswith(".jsonl"):
                dataset_files.add(f)
    dataset_files = sorted(dataset_files)
    print(f"共发现 {len(dataset_files)} 个 dataset 文件")
    os.makedirs(output_dir, exist_ok=True)
    for file in dataset_files:
        dataset = file.replace(".jsonl", "")
        output_path = os.path.join(output_dir, f"{dataset}_{output_suffix}")
        print(f"\n开始处理 dataset: {dataset}")
        grouped = defaultdict(list)
        qid_order = []
        for model in model_names:
            path = os.path.join(base_dir, model, "eval", "bright", file)
            if not os.path.exists(path):
                print(f"  {model} 没有 {file}，跳过")
                continue
            print(f"  读取 {model}/{file}")
            line_count = 0
            with open(path) as f:
                for line in f:
                    data = json.loads(line)
                    data["dataset"] = dataset
                    data["model_name"] = model
                    qid = data.get("qid")

                    if qid not in grouped:
                        qid_order.append(qid)
                    grouped[qid].append(data)
                    line_count += 1
            print(f"  读取完成: {line_count} 行")
        write_count = 0
        with open(output_path, "w") as fout:
            for qid in qid_order:
                for row in grouped[qid]:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    write_count += 1
        print(f"写入完成 dataset={dataset} 共 {write_count} 行")
        print(f"输出文件: {output_path}")
    print("\n全部完成")


def process_jsonl_v2(input_jsonl, output_jsonl, runs_dir,
                  trec_filename="reasonir_gpt4cot_top100.txt"):
    if not os.path.exists(input_jsonl):
        raise FileNotFoundError(f"输入 jsonl 不存在: {input_jsonl}")
    trec_cache = {}
    with open(input_jsonl) as fin, open(output_jsonl, "w") as fout:
        for line_num, line in enumerate(fin, 1):
            try:
                data = json.loads(line.strip())
            except Exception:
                raise ValueError(f"JSON 解析失败: 第{line_num}行")
            if "dataset" not in data:
                raise KeyError(f"缺少 dataset 字段: 第{line_num}行")
            if "qid" not in data:
                raise KeyError(f"缺少 qid 字段: 第{line_num}行")
            dataset = data["dataset"]
            qid = str(data["qid"])
            if dataset not in trec_cache:
                dataset_dir = os.path.join(runs_dir, dataset)
                if not os.path.isdir(dataset_dir):
                    raise FileNotFoundError(f"dataset 文件夹不存在: {dataset_dir}")
                trec_path = os.path.join(dataset_dir, trec_filename)
                trec_cache[dataset] = load_trec(trec_path)
            doc_info = trec_cache[dataset]
            docs = data.get("docs")
            if not isinstance(docs, list):
                raise ValueError(f"docs 不是 list: 第{line_num}行")
            new_docs = []
            for doc in docs:
                docid = doc.get("docid", "").strip()
                if not docid:
                    raise ValueError(f"docid 缺失: 第{line_num}行 -> {doc}")
                key = (qid, docid)
                if key not in doc_info:
                    print("missing key:", key)
                    print("example trec key:", next(iter(doc_info)))
                    raise KeyError(
                        f"docid 在 TREC 中不存在: dataset={dataset}, qid={qid}, docid={docid}, 第{line_num}行"
                    )
                new_doc = {
                    "docid": docid,
                    "score": doc_info[key]["score"],
                    "rank": doc_info[key]["rank"],
                    "contents": doc.get("contents", "")
                }
                new_docs.append(new_doc)
            if not new_docs:
                raise ValueError(f"docs 为空: 第{line_num}行")
            new_docs.sort(key=lambda x: x["score"], reverse=True)
            data["docs"] = new_docs
            fout.write(json.dumps(data, ensure_ascii=False) + "\n")


def process_directory(input_dir, output_dir, runs_dir,
                      trec_filename="reasonir_gpt4cot_top100.txt"):
    if not os.path.isdir(input_dir):
        raise ValueError(f"输入目录不存在: {input_dir}")
    os.makedirs(output_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(input_dir) if f.endswith(".jsonl"))
    print(f"发现 {len(files)} 个 jsonl 文件")
    for file in files:
        input_path = os.path.join(input_dir, file)
        name = file.replace(".jsonl", "")
        output_file = f"{name}_right_score_and_num.jsonl"
        output_path = os.path.join(output_dir, output_file)
        print("\n============================")
        print("处理文件:", input_path)
        print("输出文件:", output_path)
        process_jsonl_v2(
            input_jsonl=input_path,
            output_jsonl=output_path,
            runs_dir=runs_dir,
            trec_filename=trec_filename
        )


def process_directory_merge(input_dir, output_dir):
    if not os.path.isdir(input_dir):
        raise ValueError(f"输入目录不存在: {input_dir}")
    os.makedirs(output_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(input_dir) if f.endswith(".jsonl"))
    print(f"发现 {len(files)} 个 jsonl 文件")
    for file in files:
        input_path = os.path.join(input_dir, file)
        name = file.replace(".jsonl", "")
        output_file = f"{name}_merge.jsonl"
        output_path = os.path.join(output_dir, output_file)
        print("\n============================")
        print("处理文件:", input_path)
        print("输出文件:", output_path)
        merge_thinks_by_qid(
            input_jsonl=input_path,
            output_jsonl=output_path
        )


def print_jsonl_paths(dir_path):
    if not os.path.isdir(dir_path):
        raise ValueError(f"目录不存在: {dir_path}")
    files = sorted(f for f in os.listdir(dir_path) if f.endswith(".jsonl"))
    print(f"发现 {len(files)} 个 jsonl 文件\n")
    for f in files:
        full_path = os.path.join(dir_path, f)
        print(full_path)


def trans_sft_data_all_data_multi_think_build_framework_260320(all_data_jsonl_path, id_doc_path, id_query_path,
                                                               output_path):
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

         # 原数据结构
        "dataset": "math-qa",
	    "qid": "math_1001",
        "initial_list": ["math_test_intermediate_algebra_808", "math_train_intermediate_algebra_1471", "math_test_intermediate_algebra_1678", "math_test_intermediate_algebra_645", "math_test_intermediate_algebra_1422", "math_train_intermediate_algebra_175", "math_test_intermediate_algebra_878", "math_test_intermediate_algebra_1617", "math_test_intermediate_algebra_928", "math_train_intermediate_algebra_136", "math_test_intermediate_algebra_1626", "math_train_intermediate_algebra_932", "math_test_intermediate_algebra_1132", "math_train_intermediate_algebra_358", "math_test_intermediate_algebra_105", "math_train_intermediate_algebra_1505", "camel_42574", "math_train_intermediate_algebra_1960", "math_test_intermediate_algebra_1073", "math_train_intermediate_algebra_993"],
        "final_list": ["math_test_intermediate_algebra_808", "math_test_intermediate_algebra_1678", "math_test_intermediate_algebra_645", "math_test_intermediate_algebra_878", "math_train_intermediate_algebra_993", "math_train_intermediate_algebra_1471", "math_train_intermediate_algebra_175", "math_train_intermediate_algebra_1505", "camel_42574", "math_train_intermediate_algebra_1960", "math_test_intermediate_algebra_1422", "math_test_intermediate_algebra_1617", "math_train_intermediate_algebra_932", "math_test_intermediate_algebra_105", "math_train_intermediate_algebra_358", "math_test_intermediate_algebra_1073", "math_test_intermediate_algebra_928", "math_train_intermediate_algebra_136", "math_test_intermediate_algebra_1132", "math_test_intermediate_algebra_1626"],
        "reasoning": "",
        "relevant_docids": ["math_test_intermediate_algebra_808", "math_train_intermediate_algebra_1471", "math_train_intermediate_algebra_993"]
    }
    """
    processed_data = []
    query_cache = {}
    doc_cache = {}
    # 读取 原数据
    with open(all_data_jsonl_path, 'r', encoding='utf-8') as f_in:
        for line_idx, line in enumerate(f_in):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item = strip_strings(item)
            dataset = item["dataset"].strip()
            qid = item["qid"].strip()
            initial_list = item["initial_list"]
            final_list = item["final_list"]
            reasoning = item["reasoning"].strip()
            relevant_docids = item["relevant_docids"]

            # initial_list -> 编号 映射
            initial2num = {docid: f"[{i + 1}]" for i, docid in enumerate(initial_list)}
            final_num_list = [initial2num[i] for i in final_list]
            final_num_str = " > ".join(final_num_list)

            # 如果 dataset 没加载过，就读取一次并缓存
            # -------- load query --------
            if dataset not in query_cache:
                query_path = os.path.join(id_query_path, dataset + ".json")
                if not os.path.exists(query_path):
                    raise ValueError(f"dataset '{dataset}' query file not found")
                with open(query_path, "r", encoding="utf-8") as f:
                    query_cache[dataset] = json.load(f)
            # -------- load doc --------
            if dataset not in doc_cache:
                doc_path = os.path.join(id_doc_path, dataset + ".json")
                if not os.path.exists(doc_path):
                    raise ValueError(f"dataset '{dataset}' doc file not found")
                with open(doc_path, "r", encoding="utf-8") as f:
                    doc_cache[dataset] = json.load(f)
            doc_data = doc_cache[dataset]

            user = query_cache[dataset][qid].strip()
            docs = [{"docid": docid, "rank": i + 1, "score": float(0.0), "contents": doc_data[docid].strip()} for
                    i, docid in
                    enumerate(initial_list)]
            docs_len = len(docs)
            label = relevant_docids
            step = 0
            prompt = ""
            thinks = dict()
            thinks["DeepSeek-R1"] = reasoning

            new_qid = f"{dataset}__{qid}"
            processed_data.append({
                "qid": new_qid,
                "old_qid": qid,
                "step": step,
                "user": user,
                "label": label,
                "docs": docs,
                "prompt": prompt,
                "thinks": thinks,
                "dataset": "trans_sft_data_all_data_multi_think_build_framework_260320",
                "old_dataset": dataset,
                "final_num_str": final_num_str,
                "docs_len": docs_len
            })

    with open(output_path, "w", encoding="utf-8") as f_out:
        for item in processed_data:
            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")


def split_jsonl_by_docs_len(input_path, output_eq20_path, output_neq20_path):
    eq20_count = 0
    neq20_count = 0
    with open(input_path, "r", encoding="utf-8") as f_in, \
         open(output_eq20_path, "w", encoding="utf-8") as f_eq20, \
         open(output_neq20_path, "w", encoding="utf-8") as f_neq20:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            docs_len = item.get("docs_len")
            if docs_len == 20:
                f_eq20.write(json.dumps(item, ensure_ascii=False) + "\n")
                eq20_count += 1
            else:
                f_neq20.write(json.dumps(item, ensure_ascii=False) + "\n")
                neq20_count += 1
    print("======= Split Summary =======")
    print(f"Input file: {input_path}")
    print(f"docs_len == 20 : {eq20_count} -> {output_eq20_path}")
    print(f"docs_len != 20 : {neq20_count} -> {output_neq20_path}")
    print(f"Total: {eq20_count + neq20_count}")
    print("=============================")


def split_by_p90_length(input_parquet, output_le_p90, output_gt_p90, model_path,pn=90):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    df = pd.read_parquet(input_parquet)
    total_lens = []
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        messages = row.get("prompt", [])
        response = row.get("output", "")
        # 拼接 prompt（与你原逻辑一致）
        prompt_text = ""
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            prompt_text += f"{role}: {content}\n"
        prompt_tokens = tokenizer(
            prompt_text,
            add_special_tokens=False
        )["input_ids"]
        response_tokens = tokenizer(
            response,
            add_special_tokens=False
        )["input_ids"]
        total_len = len(prompt_tokens) + len(response_tokens)
        total_lens.append(total_len)
        rows.append((row, total_len))
    # 计算 p90
    # p90 = np.percentile(total_lens, 90)
    p90 = np.percentile(total_lens, pn)
    # print(f"p90 total length: {int(p90)}")
    print(f"p{pn} total length: {int(p90)}")
    le_rows = []
    gt_rows = []
    for r, l in rows:
        if l <= p90:
            le_rows.append(r)
        else:
            gt_rows.append(r)
    print(f"<=p90 size: {len(le_rows)}")
    print(f">p90 size: {len(gt_rows)}")
    pd.DataFrame(le_rows).to_parquet(output_le_p90, index=False)
    pd.DataFrame(gt_rows).to_parquet(output_gt_p90, index=False)
    print(f"saved: {output_le_p90}")
    print(f"saved: {output_gt_p90}")


def split_jsonl_by_p80(jsonl_path, model_path, small_out, large_out):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    records = []
    total_lens = []
    # 先计算长度
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            data = json.loads(line)
            messages = data.get("prompt", [])
            response = data.get("output", "")
            prompt_text = ""
            for m in messages:
                role = m.get("role", "")
                content = m.get("content", "")
                prompt_text += f"{role}: {content}\n"
            prompt_tokens = tokenizer(
                prompt_text,
                add_special_tokens=False
            )["input_ids"]
            response_tokens = tokenizer(
                response,
                add_special_tokens=False
            )["input_ids"]
            total_len = len(prompt_tokens) + len(response_tokens)
            records.append((line, total_len))
            total_lens.append(total_len)
    # 计算p80
    threshold = int(np.percentile(total_lens, 80))
    print(f"p80 threshold: {threshold}")
    # 切分
    small_cnt = 0
    large_cnt = 0
    with open(small_out, "w", encoding="utf-8") as f_small, \
         open(large_out, "w", encoding="utf-8") as f_large:
        for line, total_len in records:
            if total_len < threshold:
                f_small.write(line)
                small_cnt += 1
            else:
                f_large.write(line)
                large_cnt += 1
    print(f"< p80: {small_cnt}")
    print(f">= p80: {large_cnt}")


def split_by_pn_length(json_path, output_le_pn, output_gt_pn, model_path, pn=90):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    with open(json_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)
    total_lens = []
    rows = []
    for data in tqdm(data_list):
        system = data.get("system", "")
        instruction = data.get("instruction", "")
        output = data.get("output", "")
        prompt_text = system + instruction
        prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_tokens = tokenizer(output, add_special_tokens=False)["input_ids"]
        total_len = len(prompt_tokens) + len(response_tokens)
        total_lens.append(total_len)
        rows.append((data, total_len))
    threshold = np.percentile(total_lens, pn)
    print(f"p{pn} total length: {int(threshold)}")
    le_rows = []
    gt_rows = []
    for data, l in rows:
        if l <= threshold:
            le_rows.append(data)
        else:
            gt_rows.append(data)
    print(f"<=p{pn} size: {len(le_rows)}")
    print(f">p{pn} size: {len(gt_rows)}")
    with open(output_le_pn, "w", encoding="utf-8") as f:
        json.dump(le_rows, f, ensure_ascii=False, indent=2)
    with open(output_gt_pn, "w", encoding="utf-8") as f:
        json.dump(gt_rows, f, ensure_ascii=False, indent=2)
    print(f"saved: {output_le_pn}")
    print(f"saved: {output_gt_pn}")


def split_by_pn_length_with_prompt(json_path, output_le_pn, output_gt_pn, model_path, pn=90):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    with open(json_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)
    prompt_lens = []
    rows = []
    for data in tqdm(data_list):
        system = data.get("system", "")
        instruction = data.get("instruction", "")
        output = data.get("output", "")
        prompt_text = system + instruction
        prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        prompt_len = len(prompt_tokens)
        prompt_lens.append(prompt_len)
        rows.append((data, prompt_len))
    threshold = np.percentile(prompt_lens, pn)
    print(f"p{pn} prompt length: {int(threshold)}")
    le_rows = []
    gt_rows = []
    for data, l in rows:
        if l <= threshold:
            le_rows.append(data)
        else:
            gt_rows.append(data)
    print(f"<=p{pn} size: {len(le_rows)}")
    print(f">p{pn} size: {len(gt_rows)}")
    with open(output_le_pn, "w", encoding="utf-8") as f:
        json.dump(le_rows, f, ensure_ascii=False, indent=2)
    with open(output_gt_pn, "w", encoding="utf-8") as f:
        json.dump(gt_rows, f, ensure_ascii=False, indent=2)
    print(f"saved: {output_le_pn}")
    print(f"saved: {output_gt_pn}")


if __name__ == "__main__":
    split_jsonl_by_p80(
        jsonl_path=r"/opt/nas/p/liwenyan/0_ReasonRank/data/260422-2/tfrank_p1p2_multi_perspective_thinks_260422_right_rl.jsonl",
        model_path=r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28",
        small_out=r"/opt/nas/p/liwenyan/0_ReasonRank/data/260422-2/tfrank_p1p2_multi_perspective_thinks_260422_right_rl_lt_p80.jsonl",
        large_out=r"/opt/nas/p/liwenyan/0_ReasonRank/data/260422-2/tfrank_p1p2_multi_perspective_thinks_260422_right_rl_ge_p80.jsonl"
    )

    # split_jsonl_by_p80(
    #     jsonl_path=r"/opt/nas/p/liwenyan/0_ReasonRank/data/260416-2/tfrank_p1p2_multi_perspective_thinks_rl_data_260416.jsonl",
    #     model_path=r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28",
    #     small_out=r"/opt/nas/p/liwenyan/0_ReasonRank/data/260416-2/split/tfrank_p1p2_multi_perspective_thinks_rl_data_lt_p80_260416.jsonl",
    #     large_out=r"/opt/nas/p/liwenyan/0_ReasonRank/data/260416-2/split/tfrank_p1p2_multi_perspective_thinks_rl_data_ge_p80_260416.jsonl"
    # )

    # split_by_pn_length(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/tfrank_sft_multi_perspective_thinks_260413.json",
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/tfrank_sft_multi_perspective_thinks_260413_le_p80.json",
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/tfrank_sft_multi_perspective_thinks_260413_gt_p80.json",
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28",
    #     pn=80
    # )

    # split_by_pn_length_with_prompt(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260410/final/tfrank_build_p1p2_multi_thinks_final_think_DS_260410_sft.json", 
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260410/output_data/tfrank_build_p1p2_multi_thinks_final_think_DS_260410_sft_le_p80.json", 
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260410/output_data/tfrank_build_p1p2_multi_thinks_final_think_DS_260410_sft_gt_p80.json", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28", 
    #     pn=80
    # )


    # merge_bright_v2(
    #     "/opt/nas/p/liwenyan/0_ReasonRank/output_data/260408_2116",
    #     ["get_user_docs"],
    #     "/opt/nas/p/liwenyan/0_ReasonRank/output_data/260408_2116/output_data/.jsonl"
    # )

    # process_directory(
    #     input_dir="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260408_2116/output_data",
    #     output_dir="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260408_2116/get_user_docs_right_score_and_num",
    #     runs_dir="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank/runs",
    #     trec_filename="lwy_top1000.txt"
    # )


    # split_by_pn_length(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260407-2/merge_thinks/tfrank_build_p1p2_multi_thinks_sft_260407.json", 
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260407-4/tfrank_build_p1p2_multi_thinks_sft_260407_le_p80.json", 
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260407-4/tfrank_build_p1p2_multi_thinks_sft_260407_gt_p80.json", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28", 
    #     pn=80
    # )

    # split_jsonl_by_p80(
    #     jsonl_path="/opt/nas/p/liwenyan/0_ReasonRank/data/260407-2/merge_thinks/tfrank_build_p1p2_multi_thinks_rl_260407.jsonl",
    #     model_path="/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28",
    #     small_out="/opt/nas/p/liwenyan/0_ReasonRank/data/260407-2/split/tfrank_build_p1p2_multi_thinks_rl_lt_p80_260407.jsonl",
    #     large_out="/opt/nas/p/liwenyan/0_ReasonRank/data/260407-2/split/tfrank_build_p1p2_multi_thinks_rl_ge_p80_260407.jsonl"
    # )

    # split_by_p90_length(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260318/output_data/training_data_all_trans_test.parquet", 
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260318/split/training_data_all_trans_test_le_p90.parquet", 
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260318/split/training_data_all_trans_test_gt_p90.parquet", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # split_by_p90_length(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260326/output_data/training_data_all_13k_multi_thinks_rl_260326_eval.parquet", 
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260326/split/training_data_all_13k_multi_thinks_rl_260326_eval_le_p90.parquet", 
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260326/split/training_data_all_13k_multi_thinks_rl_260326_eval_gt_p90.parquet", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # trans_sft_data_all_data_multi_think_build_framework_260320(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_13k/training_data_all.jsonl",
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_13k/id_doc",
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_13k/id_query",
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260320/training_data_all_trans_multi_think_2.jsonl"
    # )
    # split_jsonl_by_docs_len(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260320/training_data_all_trans_multi_think_2.jsonl",
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260320/training_data_all_trans_multi_think_eq20.jsonl",
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260320/training_data_all_trans_multi_think_neq20.jsonl"
    # )


    # RL Qwen2.5-7B-Instruct(基模为 SFT Qwen2.5-7B-Instruct)
    # RL Qwen3-8B-base(基模为 SFT Qwen3-8B-base)
    # /opt/nas/p/liwenyan/0_ReasonRank/output_data/260318_1924/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL
    # /opt/nas/p/liwenyan/0_ReasonRank/output_data/260318_1924/Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144_RL
    # base_dir = "/opt/nas/p/liwenyan/0_ReasonRank/output_data/260318_1924"
    # model_names = [
    #     "Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL",
    #     "Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144_RL"
    # ]
    # merge_bright_v2(base_dir,model_names,"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260320_1223/output_data/Qwen2.5-7B-Instruct-RL_Qwen3-8B-base-RL.jsonl")
    # process_directory(
    #     input_dir="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260320_1223/output_data",
    #     output_dir="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260320_1223/output_data_right_score_and_num",
    #     runs_dir="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank/runs",
    #     trec_filename="reasonir_gpt4cot_top100.txt"
    # )
    # process_directory_merge(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260320_1223/output_data_right_score_and_num", 
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260320_1223/output_data_right_score_and_num_merge"
    # )
    # print_jsonl_paths(
    #     "/opt/nas/p/liwenyan/0_ReasonRank/output_data/260320_1223/output_data_right_score_and_num_merge"
    # )


    # folder = "/opt/nas/p/liwenyan/0_ReasonRank/data/bright/xlangai_bright_output"
    # count_excel_rows(folder)
    # merge_thinks_by_qid(
    #     input_jsonl="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260319_1602/merged_bright_all_right_score_and_num.jsonl",
    #     output_jsonl="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260319_1602/merged_bright_all_right_score_and_num_merged.jsonl"
    # )
    # process_jsonl(
    #     input_jsonl="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260319_1602/merged_bright_all.jsonl",
    #     output_jsonl="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260319_1602/merged_bright_all_right_score_and_num.jsonl",
    #     runs_dir="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank/runs",
    #     trec_filename="reasonir_gpt4cot_top100.txt"
    # )
    # base_dir = "/opt/nas/p/liwenyan/0_ReasonRank/output_data/260318_1924"
    # model_names = [
    #     "Qwen2.5-7B-Instruct",
    #     "Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927",
    #     "Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL"
    # ]
    # merge_bright(base_dir,model_names,"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260319_1602/merged_bright_all.jsonl")
    # merge_thinks_by_qid(
    #     input_jsonl="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260318_1924/output_data/merged_bright_all_right_score_and_num_2.jsonl",
    #     output_jsonl="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260318_1924/output_data/merged_bright_all_right_score_and_num_merged.jsonl"
    # )
    # process_jsonl(
    #     input_jsonl="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260318_1924/output_data/merged_bright_all.jsonl",
    #     output_jsonl="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260318_1924/output_data/merged_bright_all_right_score_and_num_2.jsonl",
    #     runs_dir="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank/runs",
    #     trec_filename="reasonir_gpt4cot_top100.txt"
    # )
    # base_dir = "/opt/nas/p/liwenyan/0_ReasonRank/output_data/260318_1924"
    # model_names = [
    #     "Qwen2.5-7B-Instruct",
    #     "Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927",
    #     "Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL"
    # ]
    # merge_bright(base_dir,model_names,"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260318_1924/output_data/merged_bright_all.jsonl")