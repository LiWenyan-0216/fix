"""配置加载模块。"""
import json
import os
from typing import Optional


def load_third_ai_config(config_path: Optional[str] = None, default_path: str = None) -> dict:
    """加载第三方 AI 模型配置。

    Args:
        config_path: 自定义配置文件路径，None 则使用 default_path
        default_path: 默认配置文件路径

    Returns:
        {模型名: model_value} 字典，model_value 包含 mode/key 等配置
    """
    path = config_path if config_path else default_path
    if path is None:
        raise ValueError("未指定第三方 AI 配置文件路径")
    if not os.path.exists(path):
        raise FileNotFoundError(f"第三方 AI 配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return _strip_strings(json.load(f))


def load_prompt_template(p_flag: str, config_path: str, prompts_module, system_prompt: Optional[str] = None) -> str:
    """获取 prompt 模板。

    优先使用自定义 system_prompt，否则从 generate_config.json 根据 p_flag 获取。

    Args:
        p_flag: 生成类型（P1/P2/P3/P4）
        config_path: generate_config.json 路径
        prompts_module: prompts 模块引用
        system_prompt: 自定义 prompt 模板，非空时直接使用

    Returns:
        prompt 模板字符串
    """
    if system_prompt is not None and system_prompt.strip():
        return system_prompt

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
        config = _strip_strings(config)

    if p_flag not in config:
        available = ", ".join(config.keys())
        raise ValueError(f"未知的 p_flag='{p_flag}'，可用选项: {available}")

    prompt_name = config[p_flag]["prompt"]
    try:
        return getattr(prompts_module, prompt_name)
    except AttributeError:
        raise ValueError(f"prompts.py 中不存在模板 '{prompt_name}'")


def _strip_strings(obj):
    """递归地对 JSON 数据中所有 string 类型做 strip()。"""
    if isinstance(obj, str):
        return obj.strip()
    elif isinstance(obj, list):
        return [_strip_strings(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: _strip_strings(v) for k, v in obj.items()}
    else:
        return obj
