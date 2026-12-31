import argparse
import json
import os
import sys
import time
import re
import ast
from datetime import datetime
import pandas as pd
import sglang as sgl


class _Tee:
    """把 stdout/stderr 同时写到控制台和日志文件。"""

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)
        self.flush()

    def flush(self):
        self.stream.flush()
        try:
            self.log_file.flush()
        except Exception:
            pass

    def isatty(self):
        return False


def parse_service_and_data(service_name, param_val):
    """
    service_name 例如：set_percentage_service

    返回：
        service: set_percentage
        service_data: {"percentage": 30}
    """
    service = str(service_name or "").strip().removesuffix("_service")
    value = str(param_val or "").strip()
    if not value:
        return service, {}
    try:
        arguments = json.loads(value)
        return arguments.get("service","") or service, arguments.get("service_data", {})
    except Exception:
        try:
            # 兼容单引号等 Python 字典格式
            arguments = ast.literal_eval(value)
            return arguments.get("service","") or service, arguments.get("service_data", {})
        except Exception:
            # 整段无法解析时，尽可能从原始文本提取 service
            service_match = re.search(r"""["']service["']\s*:\s*["']([^"']+)["']""",value,)
            if service_match:
                service = service_match.group(1).strip() or service
            service_data = {}
            # 找到 service_data 后，解析其后任意完整的 JSON 值
            data_match = re.search(r"""["']service_data["']\s*:\s*""",value,)
            if data_match:
                service_data_text = value[data_match.end():].lstrip()
                try:
                    service_data, _ = json.JSONDecoder().raw_decode(service_data_text)
                except Exception:
                    try:
                        service_data = ast.literal_eval(service_data_text)
                    except Exception:
                        service_data = {}
            return service, service_data


def parse_domain(tool: str) -> str:
    """从工具名解析 domain。not_support 特殊处理，其余从 '.' 前解析。"""
    if tool.strip() == "not_support":
        return "not_support"
    if "." not in tool:
        print(f"工具名 {tool!r} 解析不出 domain（没有 '.' 分隔符）")
        # raise ValueError(f"工具名 {tool!r} 解析不出 domain（没有 '.' 分隔符）")
    return tool.split(".", 1)[0]


def parse_tool_calls(text):
    tool_calls = []
    tools = []
    parse_tips = []

    tc_pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
    func_pattern = r"<function\s*=\s*(\S+?)>(.*?)</function>"
    param_pattern = r"<parameter(?:\s*=\s*([^\s>]+))?>\s*(.*?)\s*</parameter>"

    tc_matches = re.findall(tc_pattern, text, re.DOTALL)
    is_ambiguous = None
    for tc_idx, tc_content in enumerate(tc_matches, start=1):
        tc_content_strip = tc_content.strip()
        if is_ambiguous is None:
            is_ambiguous = bool(re.match(r"^\s*Ambiguous\b", tc_content_strip))
            if is_ambiguous:
                parse_tips.append(f"[<tool_call>{tc_idx}] Ambiguous标识 模糊Query")

        func_matches = re.findall(func_pattern, tc_content_strip, re.DOTALL)

        for func_idx, (func_name, func_body) in enumerate(func_matches, start=1):
            tool_name = func_name.strip()
            func_body_strip = func_body.strip()
            if tool_name not in tools:
                tools.append(tool_name)

            tip_prefix = f"[<tool_call>{tc_idx}] [<function>{func_idx}] [{tool_name}]"
            named_params = re.findall(param_pattern, func_body_strip, re.DOTALL)

            # 无 parameter：保留调用，但 service 和参数置空
            if not named_params:
                query_type = "不支持Query" if tool_name == "not_support" else "非not_support 模糊Query"
                parse_tips.append(f"{tip_prefix} 无参 {query_type}")
                
                tool_calls.append({"entityId": tool_name, "domain": parse_domain(tool_name), "service": "", "service_data": {}})
                continue

            # 多个 parameter 时仅取第一个
            if len(named_params) > 1:
                parse_tips.append(f"{tip_prefix} {len(named_params)}个<parameter>, 只取第一个")

            service_name, param_val = named_params[0]
            service_name = service_name.strip()
            param_val = param_val.strip()
            service, service_data = parse_service_and_data(service_name, param_val)

            # 记录异常或特殊语义，不阻止写入 tool_calls
            if not service_name:
                query_type = "不支持Query" if tool_name == "not_support" else "非not_support 模糊Query"
                parse_tips.append(f"{tip_prefix} 无服务 {query_type}")
            elif tool_name == "not_support":
                parse_tips.append(f"{tip_prefix} 模糊Query 不应有服务和参数")

            tool_calls.append({
                "entityId": tool_name,
                "domain": parse_domain(tool_name),
                "service": service,
                "service_data": service_data,
            })

    return tool_calls, tools, parse_tips, is_ambiguous


def batch_inference(prepared_file, model_path, output_dir, tag, *, tp_size=2, dp_size=4, llm=None, sampling_params=None,
                    per_sample_timing=False):
    # 加载 JSON 数据
    with open(prepared_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    test_data = data
    infer_tasks = []
    for idx, item in enumerate(data):
        prompt_string = item.get("prompt_string")
        if prompt_string:
            infer_tasks.append((idx, prompt_string))

    input_prompts = [task[1] for task in infer_tasks]

    # 复用或新建 Engine
    if llm is None:
        llm = sgl.Engine(
            model_path=model_path,
            context_length=30000,
            tp_size=tp_size,
            dp_size=dp_size,
            cuda_graph_max_bs=16,
            attention_backend="flashinfer",
            mem_fraction_static=0.8,
        )
    if sampling_params is None:
        sampling_params = {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_new_tokens": 4096,
        }
    print("start generate!", flush=True)
    print("推理样本数量：", len(input_prompts), flush=True)
    if input_prompts:
        print("示例请求：", input_prompts[0][:500], "...", flush=True)

    if per_sample_timing:
        # 逐条推理，记录每条真实时延（更准但更慢）
        outputs = []
        sample_times_ms = []
        for i, p in enumerate(input_prompts):
            _t = time.time()
            out = llm.generate([p], sampling_params)[0]
            sample_times_ms.append((time.time() - _t) * 1000)
            outputs.append(out)
            print(f"[TIME] sample {i + 1}/{len(input_prompts)}: {sample_times_ms[-1]:.1f} ms", flush=True)
        total_time_s = sum(sample_times_ms) / 1000
    else:
        t1 = time.time()
        outputs = llm.generate(input_prompts, sampling_params)
        total_time_s = time.time() - t1
        avg_ms = total_time_s / max(1, len(input_prompts)) * 1000
        sample_times_ms = [avg_ms] * len(input_prompts)

    n_samples = max(1, len(input_prompts))
    avg_ms = total_time_s * 1000 / n_samples
    if sample_times_ms:
        min_ms, max_ms = min(sample_times_ms), max(sample_times_ms)
    else:
        min_ms = max_ms = 0.0
    print(
        f"[TIME] batch_total={total_time_s:.2f}s  n={len(input_prompts)}  "
        f"avg={avg_ms:.1f}ms  min={min_ms:.1f}ms  max={max_ms:.1f}ms  "
        f"per_sample={per_sample_timing}",
        flush=True,
    )

    save_rows = []
    for ind, output in enumerate(outputs):
        gen_text = output["text"]
        tool_calls, model_tools, parse_tips, is_ambiguous = parse_tool_calls(gen_text)
        idx, _ = infer_tasks[ind]
        item = test_data[idx]

        # 构造输出行（与 model_client_transformers_35B-A3B_False.py 格式一致）
        save_rows.append({
            "dialog_id": item.get("dialog_id"),
            "user": item.get("messages", [{}])[1].get("content", "") if len(item.get("messages", [])) > 1 else "",
            "tools": item.get("tools"),
            "entity_str": item.get("entity_str"),
            "all_tools": json.dumps(item.get("need_retrieval_tools", []), ensure_ascii=False),
            "status": bool(len(tool_calls)),
            "response_text": gen_text,
            "model_tools": json.dumps(model_tools, ensure_ascii=False),
            "result_entity_str": tool_calls,
            "Query类型": "模糊" if is_ambiguous else "其他",
            "parse_tips": json.dumps(parse_tips, ensure_ascii=False),
            "time_ms": round(sample_times_ms[ind], 1),
            "batch_time_s": round(total_time_s, 3),
        })

    # 保存 Excel
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/{tag}.xlsx"
    save_df = pd.DataFrame(save_rows)
    save_df.to_excel(output_path, index=False)
    print(f"data count: {len(save_rows)}")
    print(f"saved to: {output_path}")


def batch_inference_dir(prepared_dir, model_path, output_dir, *, tp_size=2, dp_size=4, per_sample_timing=False):
    """
    遍历文件夹里所有 json 文件，复用同一个 Engine 分别推理，输出多个 Excel。
    每个 json 文件输出一个同名（去 .json 后缀）的 xlsx。
    """
    json_files = sorted(
        f for f in os.listdir(prepared_dir)
        if f.lower().endswith(".json")
    )
    if not json_files:
        print(f"文件夹 {prepared_dir} 中没有 json 文件")
        return

    # 创建一次 Engine，所有文件复用
    llm = sgl.Engine(
        model_path=model_path,
        context_length=30000,
        tp_size=tp_size,
        dp_size=dp_size,
        cuda_graph_max_bs=16,
        attention_backend="flashinfer",
        mem_fraction_static=0.8,
    )
    sampling_params = {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_new_tokens": 4096,
    }

    for json_file in json_files:
        prepared_file = os.path.join(prepared_dir, json_file)
        tag = os.path.splitext(json_file)[0]
        print(f"\n{'=' * 60}")
        print(f"处理文件: {json_file}")
        print(f"{'=' * 60}")
        batch_inference(
            prepared_file,
            model_path,
            output_dir,
            tag,
            tp_size=tp_size,
            dp_size=dp_size,
            llm=llm,
            sampling_params=sampling_params,
            per_sample_timing=per_sample_timing,
        )

    print(f"\n全部完成：共处理 {len(json_files)} 个 json 文件")


if __name__ == "__main__":
    prepared_dir = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5json-已修正entity_str"
    output_dir = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/inference_result"
    model_path = "/opt/nas/s/cloud-llm/lwy/0_smart_home_assistant/260825/smart_home_assistant_agent_V8_P4_260825/v0-20260825-233037/checkpoint-386"
    devices = "0,1,2,3,4,5,6,7"

    parser = argparse.ArgumentParser(description="智能家居任务推理")
    parser.add_argument("--prepared_dir", type=str, default=prepared_dir, help="包含 inference JSON 文件的文件夹")
    parser.add_argument("--output_dir", type=str, default=output_dir)
    parser.add_argument("--MODEL_PATH", type=str, default=model_path)
    parser.add_argument("--DEVICES", type=str, default=devices)
    parser.add_argument("--per_sample_timing", action="store_true",
                        help="逐条推理并记录单条时延（更准但更慢；默认批量推理，记录平均值）")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.DEVICES
    tp_size = 2
    dp_size = max(1, len(args.DEVICES.split(",")) // 2)

    # 日志落盘：stdout/stderr 同时写到控制台和 output_dir 下的日志文件
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, f"infer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    log_file = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)

    print("=" * 60)
    print(f"[START] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"MODEL_PATH: {args.MODEL_PATH}")
    print(f"prepared_dir: {args.prepared_dir}")
    print(f"output_dir: {args.output_dir}")
    print(f"per_sample_timing: {args.per_sample_timing}")
    print(f"log: {log_path}")
    print("=" * 60)

    try:
        batch_inference_dir(
            args.prepared_dir,
            args.MODEL_PATH,
            args.output_dir,
            tp_size=tp_size,
            dp_size=dp_size,
            per_sample_timing=args.per_sample_timing,
        )
    finally:
        print(f"[END] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log_file.flush()
        log_file.close()

"""
export CUDA_PATH=/opt/nas/s/clk/cuda-12.2 
export PATH=$CUDA_PATH/bin:$PATH
export CUDNN_ROOT=/opt/nas/p/conda/envs/clk_verl_swift/lib/python3.12/site-packages/nvidia/cudnn
export CPLUS_INCLUDE_PATH=$CUDNN_ROOT/include:${CPLUS_INCLUDE_PATH:-}
export LIBRARY_PATH=$CUDNN_ROOT/lib:${LIBRARY_PATH:-}
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:$CUDNN_ROOT/lib:$LD_LIBRARY_PATH
"""