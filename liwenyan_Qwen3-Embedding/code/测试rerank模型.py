import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class Qwen3Reranker:
    # 初始化方法
    def __init__(
        self,
        model_name_or_path: str,
        max_length: int = 4096,
        instruction=None,
        attn_type='causal',
    ) -> None:
        # 获取 GPU 数量
        n_gpu = torch.cuda.device_count()
        # 最大输入长度
        self.max_length = max_length
        # 加载 tokenizer，使用左侧 padding
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, padding_side='left')
        # 加载 Qwen3 Reranker 模型，使用 FP16 和 FlashAttention2 , attn_implementation="flash_attention_2"
        self.lm = AutoModelForCausalLM.from_pretrained(model_name_or_path, trust_remote_code=True, torch_dtype=torch.float16).cuda().eval()
        # yes / no 对应的 token id
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")

        # system + user prompt 前缀
        self.prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
            "Note that the answer can only be \"yes\" or \"no\"."
            "<|im_end|>\n<|im_start|>user\n"
        )
        # assistant prompt 后缀
        self.suffix = (
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )

        # 编码 prefix 和 suffix
        self.prefix_tokens = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)

        # instruction 设置
        self.instruction = instruction
        if self.instruction is None:
            self.instruction = "Given the user query, retrieval the relevant passages"
    # 构造单条 prompt
    def format_instruction(self, instruction, query, doc):
        if instruction is None:
            instruction = self.instruction
        output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction, query=query, doc=doc)
        return output

    # 输入处理：tokenize + 拼接 prompt
    def process_inputs(self, pairs):
        out = self.tokenizer(
            pairs, padding=False, truncation='longest_first',
            return_attention_mask=False, max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        # 手动拼接 prefix + 内容 + suffix
        for i, ele in enumerate(out['input_ids']):
            out['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
        # padding 并转换为 tensor
        out = self.tokenizer.pad(out, padding=True, return_tensors="pt", max_length=self.max_length)
        # 移动到模型所在设备
        for key in out:
            out[key] = out[key].to(self.lm.device)
        return out

    # 推理阶段，不计算梯度
    @torch.no_grad()
    def compute_logits(self, inputs, **kwargs):
        # 取最后一个 token 的 logits
        batch_scores = self.lm(**inputs).logits[:, -1, :]
        # 取 yes / no 对应的 logit
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        # 构造成二分类分布
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        # 返回 yes 的概率
        scores = batch_scores[:, 1].exp().tolist()
        return scores

    # 对外的打分接口
    def compute_scores(self, pairs, instruction=None, **kwargs):
        # 构造完整 prompt
        pairs = [self.format_instruction(instruction, query, doc) for query, doc in pairs]
        # 编码输入
        inputs = self.process_inputs(pairs)
        # 计算相关性分数
        scores = self.compute_logits(inputs)
        return scores

if __name__ == "__main__":
    model_path = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260206_ZH/Qwen3-Reranker-4B_lr6e-6_ep3_原负例混淆组合_包括多任务_V1_122302/v0-20260206-122335/checkpoint-1452"

    reranker = Qwen3Reranker(model_path,max_length=2048,instruction="Given a web search query, retrieve relevant passages that answer the query")

    query = "先查下NFC现在开没开，然后设个每周五下午四点开周会的提醒，接着把抖音的AI字幕打开，再把下一个待办工作关掉，最后在抖音里把飞行模式关了。"

    documents = [
        "该工具提供AI字幕功能的管理与控制功能。支持对AI字幕及通话字幕的开启与关闭、参数设置以及状态查询，并可结合指定应用进行操作。",
        "该工具提供对飞行模式功能的统一管理与控制能力。开启飞行模式后，设备将暂时停用蜂窝网络、无线数据连接等通信能力。该工具支持飞行模式的开启与关闭、参数设置以及当前状态查询，并可结合指定应用执行相关操作。",
        "用于关闭待办的工具。当用户意图涉及关闭待办事项、待办工作、待做的事情时，属于关闭待办。关闭待办业务上是关闭日历app页面。",
        "该工具提供对设备NFC功能的管理与控制能力。NFC 可用于支付、刷卡、门禁、交通出行、设备快速配对等多种日常操作。该工具支持对 NFC 功能进行开启与关闭、相关参数或使用策略的设置、当前使用状态的查询，并支持基于 NFC 执行刷卡类操作。",
        "用于创建待办的工具。当用户意图涉及创建待办事项、待办工作、待做的事情时，属于创建待办。", "用于关闭提醒的工具。",
        "用于关闭正计时的工具。用户query中有关闭秒表意图，调用此工具。此工具业务通过关闭时钟app页面闭环。",
        "用于关闭日程的工具。当用户意图涉及关闭日程、安排、计划、行程时，属于关闭日程。关闭日程业务上是关闭日历app页面。",
        "用于关闭笔记的工具。关闭笔记仅支持关闭本地笔记应用，不支持关闭具体笔记内容。",
        "本工具支持对辅助功能(旨在帮助有特殊需求或使用障碍的用户更方便地使用设备)进行操作，支持设置、查询、打开、关闭等操作。",
        "用于关闭闹钟的工具。当用户意图涉及关闭闹钟/闹铃时，属于关闭闹钟。关闭闹钟支持关闭单个/多个闹钟。",
        "该工具提供对系统多任务栏功能的管理与控制能力。多任务栏用于展示当前正在运行或可快速访问的应用窗口，支持不同任务间高效切换。该工具支持对多任务栏功能的开启与关闭、显示与使用方式的设置，以及当前状态的查询，并可结合指定应用对多任务栏的交互行为进行相关管理。",
        "用于创建日程的工具。当用户意图涉及创建日程、安排、计划、行程时，属于创建日程。", "用于打开提醒的工具。",
        "用于关闭倒计时的工具。用户query中含有关闭计时、关闭倒计时、关闭计时器的意图时，属于关闭倒计时",
        "提供飞机出行及机票相关的查询、购买、改签、值机、退票、安检预约、临时乘机和机票监控等业务服务，并返回相应的业务处理结果或信息。",
        "本工具用于管理设备的降噪模式，优化不同环境下的听音体验。通过音频处理技术，可降低背景噪音，提升音乐、通话等内容的清晰度。同时提供透传模式，便于感知环境声音；以及正常模式，关闭降噪与透传功能。支持对降噪模式的开关、参数设置和状态查询。",
        "用于创建提醒的工具。1.当用户意图涉及提醒我、叫我、喊我时，属于创建提醒。2.用户query中只有时间，没有动作，默认创建提醒。业务判断返回使用创建闹钟、创建日程、创建计时器这三个工具其中之一",
        "用于取消待办的工具。当用户意图涉及取消待办事项、待办工作、待做的事情时，属于取消待办。",
        "该工具用于管理与维护用户的通勤信息，支持记录、调整和查询日常通勤相关数据。用户可设置常用路线、时间及提醒策略，以获得个性化的出行服务。工具支持开启、关闭、参数设置及状态查询功能。"
    ]

    pairs = [(query, doc) for doc in documents]

    scores = reranker.compute_scores(pairs)

    for doc, score in sorted(zip(documents, scores), key=lambda x: x[1], reverse=True):
        print(score, doc)