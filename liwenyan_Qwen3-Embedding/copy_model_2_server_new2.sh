sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "ls /modelhub/AH/all-pa/all-pa-complex-embedding/"
sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "du -sh /modelhub/AH/all-pa/all-pa-complex-embedding/"
sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "ls /modelhub/AH/all-pa/all-pa-complex-rerank/"
sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "du -sh /modelhub/AH/all-pa/all-pa-complex-rerank/"

passwd='3er4#ER$'
sshpass -p ${passwd} ssh -p 20105 coder@10.71.132.215 "ls /modelhub/AH/all-pa/all-pa-complex-embedding/"
dataset=all-pa-complex-embedding-260603
dir=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260601_ZH_Agent6month_V2_324_Skills_merged/Qwen3-Embedding-4B-Agent6month_V2_324_Skills_merged_260601_125215/v0-20260601-125304/checkpoint-1500
# 在服务器上创建目录
sshpass -p ${passwd} ssh -p 20105 coder@10.71.132.215 "mkdir -p /modelhub/AH/all-pa/all-pa-complex-embedding/${dataset}/"
# 拷贝模型 到 服务器
sshpass -p ${passwd} scp -P 20105 -r -o StrictHostKeyChecking=no $dir/* coder@10.71.132.215:/modelhub/AH/all-pa/all-pa-complex-embedding/${dataset}/
sshpass -p ${passwd} ssh -p 20105 coder@10.71.132.215 "ls /modelhub/AH/all-pa/all-pa-complex-embedding/"


passwd='3er4#ER$'
sshpass -p ${passwd} ssh -p 20105 coder@10.71.132.215 "ls /modelhub/AH/all-pa/all-pa-complex-rerank/"
dataset=all-pa-complex-rerank-260603
dir=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260601_ZH_Agent6month_V2_324_Skills_merged/Qwen3-Reranker-4B-Agent6month_V2_324_Skills_merged_260601_182335/v0-20260601-182401/checkpoint-3003
# 在服务器上创建目录
sshpass -p ${passwd} ssh -p 20105 coder@10.71.132.215 "mkdir -p /modelhub/AH/all-pa/all-pa-complex-rerank/${dataset}/"
# 拷贝模型 到 服务器
sshpass -p ${passwd} scp -P 20105 -r -o StrictHostKeyChecking=no $dir/* coder@10.71.132.215:/modelhub/AH/all-pa/all-pa-complex-rerank/${dataset}/
sshpass -p ${passwd} ssh -p 20105 coder@10.71.132.215 "ls /modelhub/AH/all-pa/all-pa-complex-rerank/"



