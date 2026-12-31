import json
import pytrec_eval


def split_jsonl_by_ndcg(input_path, good_path, bad_path, threshold=0.4):
    runs = {}
    qrels = {}
    data = []
    # ---------- 读取数据 ----------
    with open(input_path, "r", encoding="utf-8") as f:
        for qid, line in enumerate(f):
            item = json.loads(line)
            data.append(item)
            final_list = item["final_list"]
            relevant = set(item["relevant_docids"])
            qid_str = str(qid)
            # runs：用 ranking score 保留 final_list 顺序
            runs[qid_str] = {}
            for rank, docid in enumerate(final_list):
                runs[qid_str][docid] = (len(final_list) - rank) / len(final_list)
            # qrels：只标 relevant
            qrels[qid_str] = {}
            for docid in relevant:
                qrels[qid_str][docid] = 1
    # ---------- 计算 NDCG ----------
    # print(runs)
    # print(qrels)
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    res = evaluator.evaluate(runs)
    good_cnt = 0
    bad_cnt = 0
    ndcg_sum = 0
    # ---------- 写入文件 ----------
    with open(good_path, "w", encoding="utf-8") as good_f, \
         open(bad_path, "w", encoding="utf-8") as bad_f:
        for qid, item in enumerate(data):
            qid_str = str(qid)
            score = res.get(qid_str, {}).get("ndcg_cut_10", 0)
            # print(score)
            ndcg_sum += score
            if score >= threshold:
                good_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                good_cnt += 1
            else:
                bad_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                bad_cnt += 1
    total = good_cnt + bad_cnt
    print("===== Split Result =====")
    print("threshold:", threshold)
    print("total:", total)
    print("good:", good_cnt)
    print("bad:", bad_cnt)
    if total > 0:
        print("good ratio:", round(good_cnt / total, 4))
        print("avg ndcg@10:", round(ndcg_sum / total, 4))


if __name__ == "__main__":
    split_jsonl_by_ndcg(
        input_path="/opt/nas/p/liwenyan/0_ReasonRank/data/260414/output/val_p1p2_multi_perspective_thinks_rl_260414.jsonl",
        good_path="/opt/nas/p/liwenyan/0_ReasonRank/data/260417/split/val_p1p2_multi_perspective_thinks_rl_260414_high_ndcg.jsonl",
        bad_path="/opt/nas/p/liwenyan/0_ReasonRank/data/260417/split/val_p1p2_multi_perspective_thinks_rl_260414_low_ndcg.jsonl",
        threshold=0.7
    )
    
    # split_jsonl_by_ndcg(
    #     input_path="/opt/nas/p/liwenyan/0_ReasonRank/data/260414/output/train_p1p2_multi_perspective_thinks_rl_data_260414.jsonl",
    #     good_path="/opt/nas/p/liwenyan/0_ReasonRank/data/260417/split/train_p1p2_multi_perspective_thinks_rl_data_260414_high_ndcg.jsonl",
    #     bad_path="/opt/nas/p/liwenyan/0_ReasonRank/data/260417/split/train_p1p2_multi_perspective_thinks_rl_data_260414_low_ndcg.jsonl",
    #     threshold=0.7
    # )
