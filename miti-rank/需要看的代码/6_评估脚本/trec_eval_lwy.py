import json  # 处理json文件
import os  # 文件路径操作
import re  # 正则表达式（这里其实没有用到）
import subprocess  # 用于执行系统命令
import sys  # 系统相关操作
import platform  # 获取操作系统类型
import pandas as pd  # 数据处理库
import tempfile  # 生成临时文件
import pytrec_eval  # IR评估库（计算NDCG、MAP等）
from pyserini.search import get_qrels_file  # 获取标准qrels文件
from pyserini.util import download_evaluation_script  # 下载trec_eval评估脚本
import numpy as np  # 数值计算库


r"""
aops_1959_IMO_Problems/Problem_1 Q0 math_train_number_theory_7003 1 0.581313 reasonir
aops_1959_IMO_Problems/Problem_1 Q0 aqua_rat_1028 2 0.571939 reasonir
aops_1959_IMO_Problems/Problem_1 Q0 aqua_rat_66490 3 0.569253 reasonir

{
  qid1: {
      docid1: 1,
      docid2: 1
  },
  qid2: {
      docid3: 1,
      docid4: 1
  }
}
runs = {
    "q1": {
        "d3": 12.3,
        "d7": 11.5,
        "d1": 9.8
    },
    "q2": {
        "d5": 15.2,
        "d9": 13.4
    }
}
qrels_ndcg = {
  qid1: {
      docid1: 1,
      docid2: 1
  },
  qid2: {
      docid3: 1,
      docid4: 1
  }
}
"""

def Eval(run_trec_file, qrel_trec_file, result_path=None, rel_threshold=None):
    # ----------- 处理 run 文件（检索结果）-----------
    # 如果输入已经是dict格式
    if isinstance(run_trec_file, dict):
        runs = run_trec_file
    else:
        # 读取run文件
        with open(run_trec_file, 'r', encoding='utf-8') as f:
            run_data = f.readlines()
        runs = {}  # 保存最终run结果
        # 逐行解析 run 文件
        for line in run_data:
            line = line.split(" ")  # 按空格分割
            sample_id = line[0]  # query id
            doc_id = line[2]  # 文档id
            score = float(line[4])  # 排序得分
            # 初始化query
            if sample_id not in runs:
                runs[sample_id] = {}
            # 保存 doc_id -> score
            runs[sample_id][doc_id] = score

    # ----------- 处理 qrel 文件（相关性标签）-----------
    # 如果输入已经是dict
    if isinstance(qrel_trec_file, dict):
        qrels_ndcg = qrel_trec_file
    else:
        # 如果是json格式
        if qrel_trec_file.endswith('.json'):
            with open(qrel_trec_file, 'r') as f:
                qrels_ndcg = json.load(f)
            # 将相关性转换为int
            for qid, docs in qrels_ndcg.items():
                qrels_ndcg[qid] = {key: int(val) for key, val in docs.items()}
        else:   # 如果是trec格式
            with open(qrel_trec_file, 'r') as f:
                qrel_data = f.readlines()
            qrels_ndcg = {}
            # 逐行解析 qrels
            for line in qrel_data:
                line = line.strip().split("\t")  # 按tab分割
                # 标准trec格式
                if len(line) == 4:  # qid _ docid rel
                    query = line[0]
                    doc_id = line[2]
                    rel = int(line[3])
                # 简化格式
                elif len(line) == 3:  # qid docid rel
                    query = line[0]
                    doc_id = line[1]
                    rel = int(line[2])
                # 如果query不存在则初始化
                if query not in qrels_ndcg:
                    qrels_ndcg[query] = {}

                # 保存相关性
                qrels_ndcg[query][doc_id] = rel

                # 以下代码是MAP/MRR用的（二值相关性），目前注释掉
                # if rel >= rel_threshold:
                #     rel = 1
                # else:
                #     rel = 0
                # qrels[query][doc_id] = rel
    # ----------- 使用 pytrec_eval 计算评估指标 -----------

    # 定义 evaluator
    evaluator = pytrec_eval.RelevanceEvaluator(qrels_ndcg, {'ndcg_cut.1,5,10,20,50'})
    # 执行评估
    res = evaluator.evaluate(runs)
    # 提取每个query的结果
    ndcg_1_list = [v['ndcg_cut_1'] for v in res.values()]
    ndcg_5_list = [v['ndcg_cut_5'] for v in res.values()]
    ndcg_10_list = [v['ndcg_cut_10'] for v in res.values()]
    ndcg_20_list = [v['ndcg_cut_20'] for v in res.values()]
    ndcg_50_list = [v['ndcg_cut_50'] for v in res.values()]
    # 计算平均值
    res = {
        "NDCG@1": '{:.2f}'.format(np.average(ndcg_1_list) * 100), 
        "NDCG@5": '{:.2f}'.format(np.average(ndcg_5_list) * 100), 
        "NDCG@10": '{:.2f}'.format(np.average(ndcg_10_list) * 100), 
    }
    return res


class EvalFunction:
    @staticmethod
    def trunc(qrels, run):
        # 获取标准qrels文件路径
        qrels = get_qrels_file(qrels)
        # 读取 run 文件
        run = pd.read_csv(run, delim_whitespace=True, header=None)
        # 读取 qrels 文件
        qrels = pd.read_csv(qrels, delim_whitespace=True, header=None)
        # 将query id转换为字符串
        run[0] = run[0].astype(str)
        qrels[0] = qrels[0].astype(str)
        # 只保留run中存在的query
        qrels = qrels[qrels[0].isin(run[0])]
        # 生成临时文件
        temp_file = tempfile.NamedTemporaryFile(delete=False).name
        # 保存新的qrels
        qrels.to_csv(temp_file, sep='\t', header=None, index=None)
        return temp_file

    @staticmethod
    def eval(args, trunc=True):
        # 下载 trec_eval
        script_path = download_evaluation_script('trec_eval')
        # Java运行trec_eval
        cmd_prefix = ['java', '-jar', script_path]
        judged_docs_only = ''  # 是否只评估judged文档
        judged_result = []  # 保存 judged@k
        cutoffs = []

        # 如果包含 remove-unjudged
        if '-remove-unjudged' in args:
            judged_docs_only = args.pop(args.index('-remove-unjudged'))

        # 如果包含 judged.x
        if any([i.startswith('judged.') for i in args]):
            idx = [i.startswith('judged.') for i in args].index(True)
            cutoffs = args.pop(idx)
            # 解析cutoff
            cutoffs = list(map(int, cutoffs[7:].split(',')))
            args.pop(idx - 1)

        temp_file = ''

        if len(args) > 1:
            # 是否截断qrels
            if trunc:
                args[-2] = EvalFunction.trunc(args[-2], args[-1])

            # 如果qrels不存在
            if not os.path.exists(args[-2]):
                args[-2] = get_qrels_file(args[-2])
            if os.path.exists(args[-1]):
                with open(args[-1]) as f:
                    first_line = f.readline()
                # 如果是MSMARCO格式
                if 'Q0' not in first_line:
                    temp_file = tempfile.NamedTemporaryFile(delete=False).name
                    print('msmarco run detected. Converting to trec...')
                    run = pd.read_csv(args[-1], delim_whitespace=True, header=None,
                                      names=['query_id', 'doc_id', 'rank'])
                    # 生成score
                    run['score'] = 1 / run['rank']
                    run.insert(1, 'Q0', 'Q0')
                    run['name'] = 'TEMPRUN'
                    # 保存为trec格式
                    run.to_csv(temp_file, sep='\t', header=None, index=None)
                    args[-1] = temp_file
            run = pd.read_csv(args[-1], delim_whitespace=True, header=None)
            qrels = pd.read_csv(args[-2], delim_whitespace=True, header=None)
            run[0] = run[0].astype(str)
            qrels[0] = qrels[0].astype(str)
            # 删除未标注文档
            if judged_docs_only:
                if not temp_file:
                    temp_file = tempfile.NamedTemporaryFile(delete=False).name

                judged_indexes = pd.merge(
                    run[[0, 2]].reset_index(),
                    qrels[[0, 2]],
                    on=[0, 2]
                )['index']
                run = run.loc[judged_indexes]
                run.to_csv(temp_file, sep='\t', header=None, index=None)
                args[-1] = temp_file
            # 计算 judged@k
            for cutoff in cutoffs:
                run_cutoff = run.groupby(0).head(cutoff)
                judged = len(
                    pd.merge(run_cutoff[[0, 2]], qrels[[0, 2]], on=[0, 2])
                ) / len(run_cutoff)
                metric_name = f'judged_{cutoff}'
                judged_result.append(f'{metric_name:22}\tall\t{judged:.4f}')
            cmd = cmd_prefix + args[1:]
        else:
            cmd = cmd_prefix

        # 判断是否windows
        shell = platform.system() == "Windows"
        # 执行trec_eval
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=shell
        )
        stdout, stderr = process.communicate()
        if stderr:
            print(stderr.decode("utf-8"))

        if temp_file:
            os.remove(temp_file)
        # 解析结果
        metric_name, _, metrics_value = stdout.decode("utf-8").rstrip().split('\t')
        # 转换为百分比
        return "{:.2f}".format(float(metrics_value) * 100)
