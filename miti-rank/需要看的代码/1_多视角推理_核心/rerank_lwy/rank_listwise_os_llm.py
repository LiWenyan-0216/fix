import logging  # 导入日志模块，用于打印运行日志信息

logging.basicConfig(  # 配置日志输出格式
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"  # 设置日志级别为INFO，并指定日志输出格式
)
logger = logging.getLogger(__name__)  # 获取当前模块的logger对象
import traceback  # 用于打印异常堆栈信息
import json  # 用于处理JSON数据
import os  # 操作系统相关接口，如读取环境变量、路径操作等
import random  # 随机数生成模块
from concurrent.futures import ThreadPoolExecutor  # 线程池，用于并行执行任务
from typing import Dict, List, Optional, Tuple  # 类型提示工具
import toml  # 用于读取.toml配置文件
import torch  # PyTorch深度学习框架
from ftfy import fix_text  # 用于修复文本编码问题
from tqdm import tqdm  # 显示进度条
from transformers.generation import GenerationConfig  # transformers生成配置类
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM  # HuggingFace模型和tokenizer加载工具
from vllm.lora.request import LoRARequest  # vLLM中的LoRA请求对象

try:
    from vllm import LLM, SamplingParams  # 导入vLLM推理引擎和采样参数
except:
    LLM = None  # 如果未安装vLLM则置为None
    SamplingParams = None  # 同上

from data import Result  # 导入Result类（包含query和候选文档）
from rerank_lwy.rankllm import PromptMode, RankLLM  # 导入prompt模式和RankLLM基类
from lwy_utils import add_prefix_prompt, add_post_prompt, convert_doc_to_prompt_content  # prompt构造相关工具函数

class RankListwiseOSLLM(RankLLM):  # 定义RankListwiseOSLLM类，继承RankLLM
    def __init__(
        self,
        args,  # 运行参数
        model: str,  # 使用的模型名称
        context_size: int = 4096,  # 模型最大上下文长度
        prompt_mode: PromptMode = PromptMode.RANK_GPT,  # prompt生成模式
        num_few_shot_examples: int = 0,  # few-shot示例数量
        device: str = "cuda:1",  # 推理设备（GPU）
        num_gpus: int = 1,  # GPU数量
        window_size: int = 20,  # rerank窗口大小
        prompt_info_path: str = None,  # prompt配置文件路径
        vllm_batched: bool = False,  # 是否使用vLLM批量推理
        max_passage_length: int = 100,  # 每个passage最大长度
    ) -> None:
        """
         Creates instance of the RankListwiseOSLLM class, an extension of RankLLM designed for performing listwise ranking of passages using
         a specified language model. Advanced configurations are supported such as GPU acceleration, variable passage
         handling, and custom system messages for generating prompts.

         Parameters:
         - model (str): Identifier for the language model to be used for ranking tasks.
         - context_size (int, optional): Maximum number of tokens that can be handled in a single prompt. Defaults to 4096.
        - prompt_mode (PromptMode, optional): Specifies the mode of prompt generation, with the default set to RANK_GPT,
         indicating that this class is designed primarily for listwise ranking tasks following the RANK_GPT methodology.
         - num_few_shot_examples (int, optional): Number of few-shot learning examples to include in the prompt, allowing for
         the integration of example-based learning to improve model performance. Defaults to 0, indicating no few-shot examples
         by default.
         - device (str, optional): Specifies the device for model computation ('cuda' for GPU or 'cpu'). Defaults to 'cuda'.
         - num_gpus (int, optional): Number of GPUs to use for model loading and inference. Defaults to 1.
         - window_size (int, optional): The window size for handling text inputs. Defaults to 20.
         - vllm_batched (bool, optional): Indicates whether batched inference using VLLM is leveraged. Defaults to False.

         Raises:
         - AssertionError: If CUDA is specified as the device but is not available on the system.
         - ValueError: If an unsupported prompt mode is provided.

         Note:
         - This class is operates given scenarios where listwise ranking is required, with support for dynamic
         passage handling and customization of prompts through system messages and few-shot examples.
         - GPU acceleration is supported and recommended for faster computations.
        """
        super().__init__(model, context_size, prompt_mode, prompt_info_path, num_few_shot_examples)  # 调用父类初始化
        self.args = args  # 保存参数对象
        self._device = device  # 保存推理设备
        self.max_passage_length = max_passage_length  # 设置passage最大长度
        self.prompt_mode = prompt_mode  # 保存prompt模式
        if self._device == "cuda":  # 如果使用GPU
            assert torch.cuda.is_available()  # 检查CUDA是否可用
        # 检查prompt模式是否合法
        if prompt_mode not in [str(PromptMode.RANK_GPT), str(PromptMode.RANK_GPT_reasoning), str(PromptMode.RANK_GPT_qwen3), str(PromptMode.RANK_GPT_rankk),
                               str(PromptMode.RANK_GPT_LWY), str(PromptMode.RANK_GPT_LWY_SELF)]:  # LWY 260311
            raise ValueError(
                f"Unsupported prompt mode: {prompt_mode}. The only prompt mode currently supported is a slight variation of {PromptMode.RANK_GPT} prompt."
            )
        # ToDo: Make repetition_penalty configurable
        if vllm_batched and LLM is None:
            raise ImportError("Please install rank-llm with `pip install rank-llm[vllm]` to use batch inference.")
        elif vllm_batched:  # 如果启用vLLM批量推理
            # 如果是GPTQ量化模型
            if 'GPTQ' in model:
                self._llm = LLM(model, quantization="gptq", download_dir=os.getenv("HF_HOME"), gpu_memory_utilization=0.85, enforce_eager=False, tensor_parallel_size=num_gpus)  # 初始化vLLM模型
            else:
                self._llm = LLM(model, 
                                enable_lora=True if args.lora_path is not None else False,  # 是否启用LoRA
                                max_lora_rank=args.max_lora_rank,  # LoRA rank
                                download_dir=os.getenv("HF_HOME"),  # 模型缓存路径
                                gpu_memory_utilization=0.9,  # GPU显存使用率
                                enforce_eager=False,  # 是否强制eager执行
                                tensor_parallel_size=num_gpus  # GPU并行数量
                                )
            self._tokenizer = self._llm.get_tokenizer()  # 从vLLM获取tokenizer
        # 如果不使用vLLM
        else:
            if 'GPTQ' in model:  # 如果是量化模型
                self._llm = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto")  # 自动加载模型
            else:
                self._llm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16).to(device)  # 加载模型并移动到GPU
            self._tokenizer = AutoTokenizer.from_pretrained(model)  # 加载tokenizer
            
        self._vllm_batched = vllm_batched  # 是否使用vLLM推理
        self._window_size = window_size  # rerank窗口大小
        self.prompt_info = toml.load(prompt_info_path)  # 读取prompt配置文件
        self._output_token_estimate = None  # 输出token估计值
        self.lora_request = LoRARequest("R1adapter", 1, args.lora_path) if args.lora_path is not None else None  # LoRA请求对象
        if args.lora_path is not None:  # 如果加载LoRA
            print(f'loading lora from {args.lora_path}')  # 打印LoRA路径

    def run_llm_batched(self, prompts: List[str], output_passages_num: Optional[int] = None,) -> List[Tuple[str, int]]:  # 批量推理函数
        if SamplingParams is None:  # 如果未安装vLLM
            raise ImportError("Please install rank-llm with `pip install rank-llm[vllm]` to use batch inference.")
        if self.prompt_mode in [str(PromptMode.RANK_GPT_reasoning), str(PromptMode.RANK_GPT_rankk)]:  # reasoning模式
            sampling_params = SamplingParams(
                temperature=0,  # 温度为0（确定性输出）
                max_tokens=self.args.reasoning_maxlen + 100,  # 最大生成token
            )
        elif self.prompt_mode in [str(PromptMode.RANK_GPT_qwen3), # qwen3模式
                                  str(PromptMode.RANK_GPT_LWY), str(PromptMode.RANK_GPT_LWY_SELF)]:  # LWY 260311
            sampling_params = SamplingParams(
                temperature=0.6,  # 温度采样
                top_p=0.95,  # nucleus sampling
                top_k=20,  # top-k采样
                min_p=0,  # 最小概率
                max_tokens=self.args.reasoning_maxlen + 100,  # 最大token
            )
        else:  # 普通排序模式
            sampling_params = SamplingParams(
                temperature=0.0,  # 不随机
                max_tokens=self.num_output_tokens(output_passages_num),  # 最大token
                min_tokens=self.num_output_tokens(output_passages_num),  # 最小token
            )
        outputs = self._llm.generate(prompts,  # 调用vLLM生成
                                    sampling_params,  # 采样参数
                                    use_tqdm=True,  # 显示进度条
                                    lora_request=self.lora_request,  # LoRA请求
                                    )

        return [(output.outputs[0].text, len(output.outputs[0].token_ids)) for output in outputs]  # 返回文本和token数

    def run_llm(self, prompt: str, output_passages_num: Optional[int] = None, num_beams = None) -> Tuple[str, int]:  # 单条推理
        inputs = self._tokenizer([prompt])  # tokenizer编码
        inputs = {k: torch.tensor(v).to(self._device) for k, v in inputs.items()}  # 转为tensor并移动到GPU
        gen_cfg = GenerationConfig.from_model_config(self._llm.config)  # 从模型配置生成生成参数
        if self.prompt_mode not in [str(PromptMode.RANK_GPT_qwen3), str(PromptMode.RANK_GPT_reasoning), str(PromptMode.RANK_GPT_rankk), # 非reasoning模式
                                    str(PromptMode.RANK_GPT_LWY), str(PromptMode.RANK_GPT_LWY_SELF)]:  # LWY 260311
            gen_cfg.max_new_tokens = self.num_output_tokens(output_passages_num)  # 最大生成token
            gen_cfg.min_new_tokens = self.num_output_tokens(output_passages_num)  # 最小生成token

        # sampling search
        gen_cfg.num_beams = 1  # beam search数量
        gen_cfg.do_sample = True  # 启用采样
        gen_cfg.num_return_sequences = num_beams  # 返回序列数量
        gen_cfg.temperature = 1.0  # 温度
        gen_cfg.top_k = 50  # top-k采样
        gen_cfg.top_p = 0.95  # top-p采样

        if num_beams is None:  # 单输出模式
            output_ids = self._llm.generate(**inputs, generation_config=gen_cfg)  # 模型生成
            if self._llm.config.is_encoder_decoder:  # encoder-decoder模型
                output_ids = output_ids[0]
            else:
                output_ids = output_ids[0][len(inputs["input_ids"][0]) :]  # 去掉prompt部分
            outputs = self._tokenizer.decode(output_ids, skip_special_tokens=False, spaces_between_special_tokens=False)  # 解码
            return outputs, output_ids.size(0)  # 返回生成文本和token数量
        else:  # 多beam输出
            output_ids_beam = self._llm.generate(**inputs, generation_config=gen_cfg)  # 生成
            output_ids_beam = [output_ids if self._llm.config.is_encoder_decoder else output_ids[len(inputs["input_ids"][0]):] for output_ids in output_ids_beam]  # 去prompt
            outputs = self._tokenizer.batch_decode(output_ids_beam, skip_special_tokens=False, spaces_between_special_tokens=False)  # 批量解码
            return outputs, output_ids_beam[0].size(0)  # 返回文本和token数

    def num_output_tokens(self, current_window_size: Optional[int] = None) -> int:  # 估计输出token数量
        if current_window_size is None:
            current_window_size = self._window_size  # 使用默认window_size
        if self._output_token_estimate and self._window_size == current_window_size:  # 如果已有缓存
            return self._output_token_estimate
        else:
            if self.prompt_mode in [str(PromptMode.RANK_GPT), str(PromptMode.RANK_GPT_qwen3), str(PromptMode.RANK_GPT_reasoning), str(PromptMode.RANK_GPT_rankk),
                                    str(PromptMode.RANK_GPT_LWY), str(PromptMode.RANK_GPT_LWY_SELF)]:  # LWY 260311
                _output_token_estimate = len(self._tokenizer.encode(" > ".join([f"[{i+1}]" for i in range(current_window_size)])))  # 计算排序结果token长度
            else:
                raise ValueError('not supported prompt_mode!')  # 不支持的模式
            # print('_output_token_estimate', _output_token_estimate)
            if self._output_token_estimate is None and self._window_size == current_window_size:
                self._output_token_estimate = _output_token_estimate  # 缓存token估计
            return _output_token_estimate  # 返回token数量


    def create_prompt(self, result: Result, rank_start: int, rank_end: int) -> Tuple[str, int]:  # 构造prompt
        query = result.query.text  # 获取query文本
        qid = result.query.qid  # 获取query id
        query = self._replace_number(query).strip()  # 替换数字并去除空格
        num = len(result.candidates[rank_start:rank_end])  # 当前窗口passage数量
        max_length = self.max_passage_length  # passage最大长度

        #################### core codes for constructing the input ####################
        messages = []  # 初始化messages
        if self.args.prompt_mode == str(PromptMode.RANK_GPT_reasoning):  # reasoning模式
            messages.append({"role": "system", "content": self.prompt_info['system_prompt_reasoning']})  # 添加system prompt
        elif self.args.prompt_mode in [str(PromptMode.RANK_GPT), str(PromptMode.RANK_GPT_qwen3)]:  # 普通模式
            messages.append({"role": "system", "content": self.prompt_info['system_prompt']})  # 添加system prompt
        elif self.args.prompt_mode in [str(PromptMode.RANK_GPT_LWY)]:  # LWY 260311
            messages.append({"role": "system", "content": self.prompt_info['system_prompt_lwy']})
        elif self.args.prompt_mode in [str(PromptMode.RANK_GPT_LWY_SELF)]:  # LWY 260311
            messages.append({"role": "system", "content": self.prompt_info['system_prompt_lwy_self']})

        prefix = add_prefix_prompt(promptmode=self.prompt_mode, query=query, num=num)  # 添加prompt前缀
        rank = 0  # passage编号
        input_context = f"{prefix}\n"  # 初始化上下文
        for cand in result.candidates[rank_start:rank_end]:  # 遍历候选文档
            rank += 1  # 编号递增
            content = convert_doc_to_prompt_content(self._tokenizer, cand.doc, max_length, truncate_by_word=False)  # 截断文档
            input_context += f"[{rank}] {content}\n"  # 添加到prompt

        input_context += add_post_prompt(promptmode=self.prompt_mode, query=query, num=num)  # 添加prompt结尾
        messages.append({"role": "user", "content": input_context})  # 添加user消息
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)  # 转换为chat template
        prompt = fix_text(prompt)  # 修复编码问题
        #################### core codes for constructing the input ####################

        num_tokens = self.get_num_tokens(prompt)  # 计算token数量
        return prompt, num_tokens  # 返回prompt和token数

    def create_prompt_batched(
        self,
        results: List[Result],  # 多个query结果
        rank_start: int,  # 窗口起始
        rank_end: int,  # 窗口结束
        batch_size: int = 32,  # batch大小
    ) -> List[Tuple[str, int]]:
        def chunks(lst, n):  # 将列表按n切分
            """Yield successive n-sized chunks from lst."""
            for i in range(0, len(lst), n):
                yield lst[i : i + n]

        all_completed_prompts = []  # 存储所有prompt

        with ThreadPoolExecutor() as executor:  # 创建线程池
            for batch in tqdm(chunks(results, batch_size), desc="Processing batches"):  # 按batch处理
                completed_prompts = list(
                    executor.map(
                        lambda result: self.create_prompt(result, rank_start, rank_end),  # 并行构造prompt
                        batch,
                    )
                )
                all_completed_prompts.extend(completed_prompts)  # 合并结果
        return all_completed_prompts  # 返回所有prompt


    def _add_few_shot_examples(self, conv):  # 添加few-shot示例
        for _ in range(self._num_few_shot_examples):  # 循环few-shot数量
            ex = random.choice(self._examples)  # 随机选一个示例
            obj = json.loads(ex)  # 解析JSON
            prompt = obj["conversations"][0]["value"]  # 获取prompt
            response = obj["conversations"][1]["value"]  # 获取response
            conv.append_message(conv.roles[0], prompt)  # 添加用户示例
            conv.append_message(conv.roles[1], response)  # 添加模型回复
        return conv  # 返回对话

    def get_num_tokens(self, prompt: str) -> int:  # 计算token数量
        return len(self._tokenizer.encode(prompt))  # tokenizer编码长度

    def cost_per_1k_token(self, input_token: bool) -> float:  # token成本计算
        return 0  # 本地模型推理成本为0
