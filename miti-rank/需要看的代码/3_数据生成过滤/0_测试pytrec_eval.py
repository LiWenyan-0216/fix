import json
import numpy as np
import pytrec_eval

def Eval_debug(runs, qrels_ndcg):

    # ---------- 统计 qrels 中但 runs 中没有的文档 ----------
    missing_stats = {}

    total_rel = 0
    total_missing = 0

    for qid in qrels_ndcg:

        rel_docs = set(qrels_ndcg[qid].keys())
        run_docs = set(runs.get(qid, {}).keys())

        missing = rel_docs - run_docs

        missing_stats[qid] = {
            "total_rel": len(rel_docs),
            "missing_rel": len(missing),
            "missing_docids": list(missing)
        }

        total_rel += len(rel_docs)
        total_missing += len(missing)

    print("===== Missing Relevant Docs =====")
    print("total relevant:", total_rel)
    print("missing relevant:", total_missing)
    print("missing ratio:", total_missing / max(total_rel,1))
    print()

    # ---------- 计算 NDCG ----------
    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels_ndcg,
        {'ndcg_cut.1,5,10'}
    )

    res = evaluator.evaluate(runs)

    ndcg_1_list = [v['ndcg_cut_1'] for v in res.values()]
    ndcg_5_list = [v['ndcg_cut_5'] for v in res.values()]
    ndcg_10_list = [v['ndcg_cut_10'] for v in res.values()]

    
    print("=======case NDCG==========")
    print("ndcg_1_list:", ndcg_1_list)
    print("ndcg_5_list:", ndcg_5_list)
    print("ndcg_10_list:", ndcg_10_list)

    result = {
        "NDCG@1": round(np.average(ndcg_1_list) * 100, 2),
        "NDCG@5": round(np.average(ndcg_5_list) * 100, 2),
        "NDCG@10": round(np.average(ndcg_10_list) * 100, 2),
    }

    return result, missing_stats


if __name__ == "__main__":
    runs = {
        "q1": {
            "d1": 0.1,
            "d4": 0.1,
            "d2": 0.1,
            "d3": 0.1,
            "d6": 0.1,
            "d7": 0.1,
            "d5": 0.2
        },
        "q2": {
            "d3": 0.1,
            "d9": 0.1
        }
    }

    qrels = {
        "q1": {
            "d1": 1,
            "d9": 1
        },
        "q2": {
            "d2": 1,
            "d9": 1
        }
    }
    qrels_2 = {
        "q1": {
            "d7": 1,
        },
        "q2": {
            "d9": 1
        }
    }


    res, missing = Eval_debug(runs, qrels)

    print("===== NDCG Result =====")
    print(res)

    print()
    print("===== Missing Detail =====")
    for qid, v in missing.items():
        print(qid, v)

    
    # res, missing = Eval_debug(runs, qrels_2)

    # print("===== NDCG Result =====")
    # print(res)

    # print()
    # print("===== Missing Detail =====")
    # for qid, v in missing.items():
    #     print(qid, v)
