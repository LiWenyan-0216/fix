import os
from typing import Dict, Optional, Sequence, Any, List, Union
from ftfy import fix_text
import re
import json
from rerank.rankllm import PromptMode
from abc import ABC, abstractmethod
from enum import Enum, unique
from pyserini.search import JLuceneSearcherResult
from config import WORKSPACE_DIR, PROJECT_DIR
import faiss
import numpy as np
from tqdm import tqdm

def get_topics_dl22():
    topics = {}
    with open(os.path.join(WORKSPACE_DIR, 'data/ms_marco/dl22/topics.txt'), 'r') as f: 
        for line in f:
            qid, text = line.split('\t')
            topics[qid] = text
    return topics

def get_qrels_dl22():
    qrels = {}
    with open(os.path.join(WORKSPACE_DIR, 'data/ms_marco/dl22/qrels.txt'), 'r') as f:
        qrel_data = f.readlines()
    for line in qrel_data:
        line = line.strip().split()
        query = line[0]
        doc_id = line[2]
        rel = int(line[3])
        if query not in qrels:
            qrels[query] = {}
        qrels[query][doc_id] = rel
    return qrels

# get id_query dict and qrels dict for datasets in BRIGHT benchmark
def get_topics_qrels_excluded_ids_for_bright(dataset, all_bright_examples, is_long_doc=False):    
    examples = all_bright_examples[dataset]
    topics, qrels, excluded_ids = {}, {}, {}
    for example in examples:
        # topics:id2query
        # reldocids:label 正确答案ids
        # qrels:id2reldocid_and_score 因为 reldocids 都是正确答案所以 score==1
        # excluded_ids:id2excluded_ids 需要被排除的ID列表。
        # overlap:看“要排除的ID”和“正确答案ID”有没有重复。必须没有重复
        topics[example['id']] = example['query']
        reldocids = example['gold_ids'] if is_long_doc == False else example['gold_ids_long']
        qrels[example['id']] = {reldocid: 1 for reldocid in reldocids}
        excluded_ids[example['id']] = example['excluded_ids']
        overlap = set(example['excluded_ids']).intersection(set(example['gold_ids']))
        assert len(overlap) == 0

    return topics, qrels, excluded_ids

def get_topics_qrels_for_r2med(dataset):
    topics = {}
    with open(f'{WORKSPACE_DIR}/data/r2med/{dataset}/test_queries.jsonl', 'r') as f:
        for line in f:
            data = json.loads(line)
            topics[data['id']] = data['contents']
    with open(f'{WORKSPACE_DIR}/data/r2med/{dataset}/qrels.json', 'r') as f:
        qrels = json.load(f)
    return topics, qrels

# for constructing the input during training and inference
def add_prefix_prompt(promptmode: PromptMode, query: str, num: int) -> str:
    if promptmode in [str(PromptMode.RANK_GPT_reasoning_multi_perspective_v2), str(PromptMode.RANK_GPT_qwen3_multi_perspective_v2)]:
        return f"""I will provide a search query and {num} passages. Each passage is labeled with a numeric identifier 1–{num}.\n\nSearch query: {query}.\n"""
    elif promptmode in [str(PromptMode.RANK_GPT_reasoning_multi_perspective), str(PromptMode.RANK_GPT_qwen3_multi_perspective),
                        str(PromptMode.RANK_GPT_qwen3_nothink_multi_perspective), str(PromptMode.RANK_GPT_qwen3_5_multi_perspective), str(PromptMode.RANK_GPT_qwen3_5_nothink_multi_perspective),]:
        return f"""I will provide a search query and {num} passages. Each passage is labeled with a numeric identifier 1–{num}.\n\nSearch query: {query}.\n"""
    elif promptmode in [str(PromptMode.RANK_GPT_reasoning_p2), str(PromptMode.RANK_GPT_qwen3_p2)]:
        return f"""I will provide you with {num} passages, each indicated by a numerical identifier []. Rank the passages based on their relevance to the search query. Your reasoning must focus on Intent Alignment between the query and each passage. Follow these steps:
Step 1: Identify the user's search intent in the query (e.g., definition, explanation, comparison, procedure, requirement).
Step 2: Determine the information need of the query (the main concept or entity the user wants information about).
Step 3: Examine what type of information each passage provides. Refer to passages using their identifiers.
Step 4: Evaluate how well each passage satisfies the query intent:
- Direct Match: directly provides the requested information type.
- Partial Match: discusses the same topic but does not directly satisfy the intent.
- Weak Match: only loosely related to the topic.
Step 5: Briefly group passages by intent alignment using their identifiers (e.g., [3], [7], [12]), then rank them from highest to lowest relevance.

Search Query: {query}.\n"""
    elif promptmode in [str(PromptMode.RANK_GPT_reasoning_p1), str(PromptMode.RANK_GPT_qwen3_p1)]:
        return f"""I will provide you with {num} passages, each indicated by a numerical identifier []. Rank the passages based on their relevance to the search query. Your reasoning must focus on **Semantic Relevance** between the query and each passage. To ensure careful reasoning, follow these steps:
Step 1: Identify the main topic and key concepts in the query. Extract important entities, terminology, and attributes.
Step 2: For each passage, briefly determine: - the main topic of the passage, - the key entities or concepts mentioned
Step 3: Compare the passage with the query and analyze the semantic overlap, considering: - shared entities, - matching terminology, - related concepts or attributes,- whether the passage discusses the same domain or subject
Step 4: Assess the degree of semantic relevance for each passage: - High relevance: passage directly discusses the same concept or definition as the query, - Medium relevance: passage discusses related topics or partially overlapping concepts, - Low relevance: passage contains weak or incidental mention of query-related terms,
Step 5: Based on this semantic analysis, rank the passages from most semantically relevant to least relevant.
Important rules: - Focus only on semantic similarity and topic alignment. - Do not omit any passage. - Every passage must appear exactly once in the final ranking.

Search Query: {query}.\n"""
    elif promptmode in [str(PromptMode.RANK_GPT), str(PromptMode.RANK_GPT_qwen3), str(PromptMode.RANK_GPT_reasoning)]:
        return f"I will provide you with {num} passages, each indicated by a numerical identifier []. Rank the passages based on their relevance to the search query: {query}.\n"
    elif promptmode == str(PromptMode.RANK_GPT_rankk):
        return f"Determine a ranking of the passages based on how relevant they are to the query. If the query is a question, how relevant a passage is depends on how well it answers the question. If not, try analyze the intent of the query and assess how well each passage satisfy the intent. The query may have typos and passages may contain contradicting information. However, we do not get into fact-checking. We just rank the passages based on they relevancy to the query. Sort them from the most relevant to the least. Answer with the passage number using a format of `[3] > [2] > [4] = [1] > [5]`. Ties are acceptable if they are equally relevant. I need you to be accurate but overthinking it is unnecessary. Output only the ordering without any other text.\n Query: {query}\n"
    elif promptmode == str(PromptMode.RANK_GPT_align):
        return f"I will provide you with {num} passages, each indicated by a numerical identifier [] and a search query: {query}. Generate an appropriate passage order preferred by a large language model-based listwise reranker, so that the large language model-based listwise reranker could generate a good passage ranking based on your generated passage order.\n"
    else: 
        raise ValueError('not supported promptmode')

def add_post_prompt(promptmode: PromptMode, query: str, num: int,) -> str:
    if promptmode in [str(PromptMode.RANK_GPT_reasoning_multi_perspective_v2), str(PromptMode.RANK_GPT_qwen3_multi_perspective_v2)]:
        return f"""Please rank all {num} passages by their **final relevance** to the given search query by analyzing them from **two explicit perspectives**, and then integrating them into a detailed reasoning process.

Perspective A: Semantic Relevance
Analyze the semantic similarity between the query and each passage.
- Identify the main topic and key concepts in the query.
- Compare passages with the query based on shared entities, terminology overlap, and related concepts.
- Assess whether each passage discusses the same domain or topic as the query.

Perspective B: Intent Alignment
Analyze how well each passage satisfies the user's search intent.
- Identify the user's search intent (e.g., definition, explanation, comparison, procedure, requirement).
- Determine the information need of the query.
- Evaluate whether the passage directly provides the requested type of information (Direct Match), partially addresses it (Partial Match), or is only loosely related (Weak Match).

Note: the analyses from the two perspectives may not always be completely correct. During the final reasoning stage you should evaluate and judge these analyses before determining the final ranking.

After performing both analyses, integrate the insights from Perspective A and Perspective B to determine the final ranking.

Your output must contain exactly three parts, in this order:
1) A `<multi_perspective_analysis>...</multi_perspective_analysis>` section that contains two distinct multi-perspective analyses, labeled "Perspective A:" and "Perspective B:".
2) A `<think>...</think>` section that contains a **detailed reasoning process**.
  - The reasoning must follow the internal inference steps:
    - Understand the query and infer the user’s information need and intent.
    - Read and analyze all passages.
    - Consider the results from Perspective A (Semantic Relevance).
    - Consider the results from Perspective B (Intent Alignment).
    - Evaluate these analyses and integrate them to form the final reasoning for ranking the passages.
  - At the **end of the reasoning**, you **must add** a sorting sentence in the following exact format:
    `So final order: [id] > [id] > ... > [id]`
  - The sorting list must contain **only passage identifiers in brackets, the `>` symbol, and spaces**.
3) An `<answer>...</answer>` section containing **only one line** with the final ranking of all {num} passages in descending order of **final relevance**.
  - The format must be:
  `[id] > [id] > ... > [id]`
  - **The ranking list inside `<answer></answer>` must be exactly identical to the sorting list that appears after “So final order:” inside `<think></think>`.**
  - Do not include any extra text, explanation, or line breaks.

Example format:
<multi_perspective_analysis>
Perspective A: Semantic Relevance analysis of the passages.
Perspective B: Intent Alignment analysis of the passages.
</multi_perspective_analysis>
<think>Detailed reasoning process integrating Perspective A and B... So final order: [3] > [7] > [1] > [12]</think>
<answer>[3] > [7] > [1] > [12]</answer>"""
    elif promptmode in [str(PromptMode.RANK_GPT_reasoning_multi_perspective), str(PromptMode.RANK_GPT_qwen3_multi_perspective),
                        str(PromptMode.RANK_GPT_qwen3_nothink_multi_perspective), str(PromptMode.RANK_GPT_qwen3_5_multi_perspective), str(PromptMode.RANK_GPT_qwen3_5_nothink_multi_perspective),]:
        return f"""Please rank all {num} passages by their relevance to the given search query, by first generating multiple perspectives of analysis, then integrating them into a detailed reasoning process.

Your output must contain exactly three parts, in this order:
1) A `<multi_perspective_analysis>...</multi_perspective_analysis>` section that contains two distinct multi-perspective analyses, labeled "Perspective A:" and "Perspective B:".
2) A `<think>...</think>` section that contains a **detailed reasoning process**.
  - The reasoning must follow the internal inference steps:
    - Understand the query and infer the user’s information need.
    - Read and analyze all passages.
    - Integrate the generated multiple perspectives of analysis and form the final reasoning for ranking the passages.
  - At the **end of the reasoning**, you **must add** a sorting sentence in the following exact format:
    `So final order: [id] > [id] > ... > [id]`
  - The sorting list must contain **only passage identifiers in brackets, the `>` symbol, and spaces**.
3) An `<answer>...</answer>` section containing **only one line** with the final ranking of all {num} passages in descending order of relevance.
  - The format must be:
  `[id] > [id] > ... > [id]`
  - **The ranking list inside `<answer></answer>` must be exactly identical to the sorting list that appears after “So final order:” inside `<think></think>`.**
  - Do not include any extra text, explanation, or line breaks.

Example format:
<multi_perspective_analysis>
Perspective A: This is the first multi-perspective analysis.
Perspective B: This is the second multi-perspective analysis.
</multi_perspective_analysis>
<think>Detailed reasoning process integrating Perspective A and B... So final order: [3] > [7] > [1] > [12]</think>
<answer>[3] > [7] > [1] > [12]</answer>"""
    elif promptmode in [str(PromptMode.RANK_GPT_reasoning_p2), str(PromptMode.RANK_GPT_qwen3_p2)]:
        example_ordering = "[2] > [1]"
        return f"Search Query: {query}.\nRank all {num} passages based on how well they satisfy the user's search intent. Every passage must appear exactly once in the final ranking. Output format: [] > [], e.g., {example_ordering}."
    elif promptmode in [str(PromptMode.RANK_GPT_reasoning_p1), str(PromptMode.RANK_GPT_qwen3_p1)]:
        example_ordering = "[2] > [1]"
        return f"Search Query: {query}.\nRank the {num} passages above based on their semantic relevance to the search query. All the passages should be included and listed using identifiers, in descending order of relevance. The format of the answer should be [] > [], e.g., {example_ordering}."
    elif promptmode in [str(PromptMode.RANK_GPT_reasoning)]:
        example_ordering = "[2] > [1]"
        return f"Search Query: {query}.\nRank the {num} passages above based on their relevance to the search query. All the passages should be included and listed using identifiers, in descending order of relevance. The format of the answer should be [] > [], e.g., {example_ordering}."
    elif promptmode in [str(PromptMode.RANK_GPT)]:
        example_ordering = "[2] > [1]"
        return f"Search Query: {query}.\nRank the {num} passages above based on their relevance to the search query. All the passages should be included and listed using identifiers, in descending order of relevance. The output format should be [] > [], e.g., {example_ordering}. Only respond with the ranking results, do not say any word or explain."
    elif promptmode in [str(PromptMode.RANK_GPT_qwen3)]:
        example_ordering = "[2] > [1]"
        return f"Search Query: {query}.\nRank the {num} passages above based on their relevance to the search query. All the passages should be included and listed using identifiers, in descending order of relevance. The final ranked list should be enclosed within <answer> </answer> tags, i.e., <answer> ranked list here </answer>. The format of ranked list should be [] > [], e.g., {example_ordering}. Only respond with the ranking results, do not say any word or explain."
    elif promptmode in [str(PromptMode.RANK_GPT_rankk)]:
        return ''
    elif promptmode == str(PromptMode.RANK_GPT_align):
        example_ordering = "[2] [1]"
        return f"Search Query: {query}.\nBy considering the relevance between query and each passage as well as the relationship between passages, generate an appropriate passage order preferred by a large language model listwise reranker. All the passages should be included and listed using identifiers. The output format should be [] [], e.g., {example_ordering}, Only respond with the results of passage order, do not say any word or explain."
    else: 
        raise ValueError('not supported promptmode')

def convert_doc_to_prompt_content(tokenizer, doc: Dict[str, Any], max_length: int, truncate_by_word = True) -> str:
    if "text" in doc:
        content = doc["text"]
    elif "segment" in doc:
        content = doc["segment"]
    elif "contents" in doc:
        content = doc["contents"]
    elif "body" in doc:
        content = doc["body"]
    else:
        content = doc["passage"]
    if "title" in doc and doc["title"]:
        content = "Title: " + doc["title"] + " " + "Content: " + content
    content = content.strip()
    content = fix_text(content)
    if truncate_by_word:
        content = " ".join(content.split()[: int(max_length)])
    else: 
        content = tokenizer.convert_tokens_to_string(tokenizer.tokenize(content)[:max_length])
    # For Japanese should cut by character: content = content[:int(max_length)]
    return replace_number(content)

def replace_number(s: str) -> str:
    return re.sub(r"\[(\d+)\]", r"(\1)", s)


DOC_FORMAT_DIC = {
    "msmarco-v1-passage": "{contents}",
    "beir-v1.0.0-scifact-flat": "{title}. {text}",
    "beir-v1.0.0-fiqa-flat": "{text}",
    "beir-v1.0.0-nfcorpus-flat": "{title}. {text}",
    "beir-v1.0.0-fever-flat": "{title}. {text}",
    "beir-v1.0.0-climate-fever-flat": "{title}. {text}",
    "beir-v1.0.0-hotpotqa-flat": "{title}. {text}",
    "beir-v1.0.0-nq-flat": "{title}. {text}",
    "beir-v1.0.0-quora-flat": "{text}",
    "beir-v1.0.0-trec-covid-flat": "{title}. {text}",
    "beir-v1.0.0-webis-touche2020-flat": "{title}. {text}",
    "beir-v1.0.0-arguana-flat": "{title}. {text}",
    "beir-v1.0.0-dbpedia-entity-flat": "{title}. {text}",
    "beir-v1.0.0-robust04-flat": "{text}",
    "beir-v1.0.0-scidocs-flat": "{title}. {text}",
    "beir-v1.0.0-trec-news-flat": "{title}. {text}",
    "beir-v1.0.0-signal1m-flat": "{text}",
    # "beir-v1.0.0-hotpotqa-flat": "title: {title} content: {text}",
}


############################## below is pyserini output_writer.py, we added utf-8 encoding ##############################
@unique
class OutputFormat(Enum):
    TREC = 'trec'
    MSMARCO = "msmarco"
    KILT = 'kilt'

class OutputWriter(ABC):
    def __init__(self, file_path: str, mode: str = 'w',
                 max_hits: int = 1000, tag: str = None, topics: dict = None,
                 use_max_passage: bool = False, max_passage_delimiter: str = None, max_passage_hits: int = 100):
        self.file_path = file_path
        self.mode = mode
        self.tag = tag
        self.topics = topics
        self.use_max_passage = use_max_passage
        self.max_passage_delimiter = max_passage_delimiter if use_max_passage else None
        self.max_hits = max_passage_hits if use_max_passage else max_hits
        self._file = None

    def __enter__(self):
        dirname = os.path.dirname(self.file_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        self._file = open(self.file_path, self.mode, encoding='utf-8')
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self._file.close()

    def hits_iterator(self, hits: List[JLuceneSearcherResult]):
        unique_docs = set()
        rank = 1
        for hit in hits:
            if self.use_max_passage and self.max_passage_delimiter:
                docid = hit.docid.split(self.max_passage_delimiter)[0]
            else:
                docid = hit.docid.strip()

            if self.use_max_passage:
                if docid in unique_docs:
                    continue
                unique_docs.add(docid)

            yield docid, rank, hit.score, hit

            rank = rank + 1
            if rank > self.max_hits:
                break

    @abstractmethod
    def write(self, topic: str, hits: List[JLuceneSearcherResult]):
        raise NotImplementedError()

class TrecWriter(OutputWriter):
    def write(self, topic: str, hits: List[JLuceneSearcherResult]):
        for docid, rank, score, _ in self.hits_iterator(hits):
            self._file.write(f'{topic} Q0 {docid} {rank} {score:.6f} {self.tag}\n')

class MsMarcoWriter(OutputWriter):
    def write(self, topic: str, hits: List[JLuceneSearcherResult]):
        for docid, rank, score, _ in self.hits_iterator(hits):
            self._file.write(f'{topic}\t{docid}\t{rank}\n')

class KiltWriter(OutputWriter):
    def write(self, topic: str, hits: List[JLuceneSearcherResult]):
        datapoint = self.topics[topic]
        provenance = []
        for docid, rank, score, _ in self.hits_iterator(hits):
            provenance.append({"wikipedia_id": docid})
        datapoint["output"] = [{"provenance": provenance}]
        json.dump(datapoint, self._file)
        self._file.write('\n')

def get_output_writer(file_path: str, output_format: OutputFormat, *args, **kwargs) -> OutputWriter:
    mapping = {
        OutputFormat.TREC: TrecWriter,
        OutputFormat.MSMARCO: MsMarcoWriter,
        OutputFormat.KILT: KiltWriter,
    }
    return mapping[output_format](file_path, *args, **kwargs)

def tie_breaker(hits):
    return sorted(hits, key=lambda x: (-x.score, x.docid))
