"""
数据过滤模块（并发版本，与生成系统完全解耦）
通过模型对已生成的 query 数据进行检查过滤，判断每条 query 是否与工具匹配。
支持多种过滤模式（P7单工具质检 / P8多工具路由质检）。
架构：
  1. 加载工具定义 + 模型配置 + 输入 Excel（user/tools 列）
  2. 构建过滤任务（每条 record × 每个过滤模式）
  3. 并发执行（调用模型判断通过/不通过）
  4. 输出单个 Excel 文件（通过 + 不通过 + 统计，多 sheet）
完全解耦说明：
  - core_filter/ 下的模块：filter_tools, filter_config_loader, filter_slot_builder,
    filter_allocator, filter_executor, filter_scheduler, filter_state_manager,
    filter_writer, filter_statistics
  - 通用模块：util.py, models/task.py（FilterTask）
  - 不导入 core/ 下的任何模块
"""
import os
import sys
import json
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(__file__))
# 配置日志
root_logger = logging.getLogger()
root_logger.setLevel(logging.DEBUG)
log_dir = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"data_filter_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
file_handler = logging.FileHandler(log_file, encoding='utf-8')
file_handler.setLevel(logging.DEBUG)
file_formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(name)s - %(message)s')
file_handler.setFormatter(file_formatter)
root_logger.addHandler(file_handler)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
console_handler.setFormatter(console_formatter)
root_logger.addHandler(console_handler)
logging.getLogger('urllib3').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
logger.info(f"日志文件已创建: {log_file}")
import data_filter_prompts as filter_prompts_module
from third_AI import call_ai_api
# 仅从 core_filter 导入（与生成系统完全解耦）
from core_filter.filter_tools import load_tools
from util import strip_strings, safe_str, parse_json_or_ast, strip_df_strings
from core_filter.filter_config_loader import load_third_ai_config, load_prompt_template
from core_filter.filter_allocator import build_filter_tasks
from core_filter.filter_executor import FilterExecutor
from core_filter.filter_scheduler import FilterScheduler
from core_filter.filter_state_manager import FilterStateManager
from core_filter.filter_writer import FilterWriter
from core_filter.filter_statistics import print_filter_statistics
# 默认配置路径
_FILTER_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "filter_config.json")
_THIRD_AI_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "third_AI_config.json")


def _filter_single_sheet(
    df: pd.DataFrame,
    tools_map: dict,
    filter_mode_config: dict,
    third_ai_config: dict,
    output_path: str,
    max_workers: int,
    max_retries: int,
    sheet_label: str,
):
    """过滤单个 sheet 的数据。"""
    df = strip_df_strings(df)
    expected_cols = {"user", "tools"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Sheet '{sheet_label}' 缺少必要列: {missing}")

    records = []
    for idx, row in enumerate(df.itertuples(index=False), start=2):
        query = safe_str(getattr(row, "user", ""))
        tools_str = safe_str(getattr(row, "tools", ""))
        if not query:
            raise ValueError(f"Sheet '{sheet_label}' 第 {idx} 行 user 列为空")
        if not tools_str:
            raise ValueError(f"Sheet '{sheet_label}' 第 {idx} 行 tools 列为空")
        try:
            parsed = parse_json_or_ast(tools_str)
        except ValueError as e:
            raise ValueError(f"Sheet '{sheet_label}' 第 {idx} 行 tools 列解析失败: {e}")
        if not isinstance(parsed, list):
            raise ValueError(f"Sheet '{sheet_label}' 第 {idx} 行 tools 列必须是列表格式")
        tool_names = [str(t).strip() for t in parsed if str(t).strip()]
        records.append({"query": query, "tool_names": tool_names, "row_index": idx})

    if not records:
        logger.warning(f"Sheet '{sheet_label}' 无待过滤数据，跳过")
        return

    filter_writer = FilterWriter(output_path)
    state_manager = FilterStateManager()

    def load_prompt_template_func(mode):
        return load_prompt_template(mode, _FILTER_CONFIG_PATH, filter_prompts_module)

    filter_executor = FilterExecutor(
        post_deepseek_v2_func=call_ai_api,
        load_prompt_template_func=load_prompt_template_func,
        filter_writer=filter_writer,
        state_manager=state_manager,
        max_retries=max_retries,
    )
    scheduler = FilterScheduler(ThreadPoolExecutor, max_workers)

    tasks = build_filter_tasks(
        records=records,
        filter_mode_config=filter_mode_config,
        third_ai_config=third_ai_config,
        tools_map=tools_map,
    )
    state_manager.add_total(len(tasks))

    scheduler.run(tasks, filter_executor, state_manager, f"数据过滤[{sheet_label}]")

    print_filter_statistics(
        state_manager=state_manager,
        filter_writer=filter_writer,
        output_path=output_path,
    )


def filter_queries_concurrent(
    input_excel_path: str,
    tools_path: str,
    output_path: str,
    input_sheet_name: str = None,
    tools_sheet_name: str = "Sheet1",
    filter_mode_config: dict = None,
    third_ai_config_path: str = None,
    max_workers: int = 4,
    max_retries: int = 3,
):
    """并发过滤 query 数据，支持多 sheet。

    如果 input_sheet_name 为 None，则遍历输入 Excel 的所有 sheet 分别过滤，
    输出 Excel 保持相同的 sheet 结构。

    Args:
        input_excel_path: 输入 Excel 文件路径（需含 user、tools 列）
        tools_path: 工具定义文件路径
        output_path: 输出 Excel 文件路径
        input_sheet_name: 输入 Excel 的 sheet 名，None 表示遍历所有 sheet
        tools_sheet_name: 工具定义文件的 sheet 名
        filter_mode_config: 过滤模式配置
        third_ai_config_path: 第三方 AI 配置文件路径
        max_workers: 最大并发线程数
        max_retries: 最大重试次数
    """
    # 加载工具定义
    all_tools = load_tools(tools_path, sheet_name=tools_sheet_name)
    all_tool_names = list(dict.fromkeys(t["name"] for t in all_tools))
    if len(all_tool_names) != len(all_tools):
        duplicates = [name for name in all_tool_names if [t["name"] for t in all_tools].count(name) > 1]
        raise ValueError(f"工具定义中存在重名工具: {list(set(duplicates))}")
    tools_map = {t["name"]: t for t in all_tools}
    logger.info(f"加载工具定义: {len(all_tools)} 个 | 来源: {tools_path}")

    # 加载第三方 AI 配置
    third_ai_config = load_third_ai_config(third_ai_config_path, _THIRD_AI_CONFIG_PATH)
    logger.info(f"加载第三方AI配置: {list(third_ai_config.keys())}")

    # 加载过滤模式配置
    with open(_FILTER_CONFIG_PATH, "r", encoding="utf-8") as f:
        filter_config = json.load(f)
        filter_config = strip_strings(filter_config)

    if filter_mode_config is None or filter_mode_config == {}:
        filter_mode_config = {}
        for key, val in filter_config.items():
            filter_mode_config[key] = {}
    else:
        valid_keys = set(filter_config.keys())
        for mode in filter_mode_config.keys():
            if mode not in valid_keys:
                raise ValueError(f"过滤模式 '{mode}' 不在 filter_config.json 中")

    for mode, cfg in filter_mode_config.items():
        if cfg is not None and not isinstance(cfg, dict):
            raise ValueError(f"过滤模式 '{mode}' 的配置类型错误")
        if cfg is None:
            filter_mode_config[mode] = {}
        cfg = filter_mode_config[mode]
        if cfg.get("model") is None:
            cfg["model"] = {}
        model = cfg.get("model", {})
        if model is not None and not isinstance(model, dict):
            raise ValueError(f"过滤模式 '{mode}' 的 model 类型错误")
        if model:
            invalid_models = [m for m in model.keys() if m not in third_ai_config]
            if invalid_models:
                raise ValueError(f"过滤模式 '{mode}' 中配置的模型不在第三方 AI 配置中")
        stage = filter_config[mode]["stage"]
        if stage not in ("single_tool", "multi_tools"):
            raise ValueError(f"模式 '{mode}' 的 stage '{stage}' 不合法")
        cfg["_stage"] = stage
    logger.info(f"过滤模式配置: {list(filter_mode_config.keys())}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # 确定要处理的 sheet 列表
    if input_sheet_name is None:
        xls = pd.ExcelFile(input_excel_path)
        sheet_names = xls.sheet_names
        logger.info(f"遍历所有 sheet: {sheet_names}")
    else:
        sheet_names = [input_sheet_name]

    # 对每个 sheet 分别过滤
    temp_outputs = []
    for sheet_name in sheet_names:
        logger.info(f"处理 sheet: {sheet_name}")
        df = pd.read_excel(input_excel_path, sheet_name=sheet_name)

        # 临时输出文件
        temp_output = output_path.replace(".xlsx", f"_{sheet_name}.xlsx")
        temp_outputs.append((sheet_name, temp_output))

        _filter_single_sheet(
            df=df,
            tools_map=tools_map,
            filter_mode_config=filter_mode_config,
            third_ai_config=third_ai_config,
            output_path=temp_output,
            max_workers=max_workers,
            max_retries=max_retries,
            sheet_label=sheet_name,
        )

    # 合并所有 sheet 到最终输出文件
    logger.info(f"合并所有 sheet 到: {output_path}")
    with pd.ExcelWriter(output_path) as writer:
        for sheet_name, temp_file in temp_outputs:
            if os.path.exists(temp_file):
                # 读取临时文件的所有 sheet
                temp_xls = pd.ExcelFile(temp_file)
                for temp_sheet in temp_xls.sheet_names:
                    df = pd.read_excel(temp_file, sheet_name=temp_sheet)
                    # 输出 sheet 名：原 sheet 名 + 过滤结果类型
                    out_sheet_name = f"{sheet_name}_{temp_sheet}" if len(temp_outputs) > 1 else temp_sheet
                    # Excel sheet 名最长 31 字符
                    if len(out_sheet_name) > 31:
                        out_sheet_name = out_sheet_name[:31]
                    df.to_excel(writer, sheet_name=out_sheet_name, index=False)
                os.remove(temp_file)

    logger.info(f"过滤完成 | 输出文件: {output_path}")


if __name__ == "__main__":
    # 示例 1：处理单个 sheet
    # input_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260716/local_user_data_qa.xlsx"
    # output_excel = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260716/V1/local_user_data_qa_校验结果.xlsx"
    # filter_queries_concurrent(
    #     input_excel_path=input_path,
    #     tools_path=r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/data/67月全量工具_工具定义_V3_260706_新加两工具.xlsx",
    #     output_path=output_excel,
    #     filter_mode_config=None,
    #     max_workers=100,
    #     input_sheet_name="Sheet1"
    # )

    # 示例 2：遍历所有 sheet（input_sheet_name=None）
    input_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/result/8月新需求数据_合并.xlsx"
    output_excel = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/result/8月新需求数据_合并_过滤.xlsx"
    filter_queries_concurrent(
        input_excel_path=input_path,
        tools_path=r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/data/260803/8月-M9-vlm&llm-工具定义.xlsx",
        output_path=output_excel,
        filter_mode_config=None,
        max_workers=200,
        input_sheet_name=None,  # None 表示遍历所有 sheet
    )