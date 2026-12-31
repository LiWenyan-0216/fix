vc -proxy in
conda env list | grep -i sglang_inference
apt-get update && apt-get install libnuma1 -y
# 1. 创建并激活虚拟环境 (Python 3.10)
conda remove -n sglang_inference --all -y
conda create -n sglang_inference python=3.10 -y
conda activate sglang_inference

pip install pandas openpyxl json5
pip install -U "transformers==5.3.0"
pip install "sglang[all]==0.5.10" --find-links https://flashinfer.ai/whl/cu128/torch2.9/flashinfer/

python -c "import sglang; import torch; print('sglang version:', sglang.__version__); print('torch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda)"
