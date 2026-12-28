# passwd=3er4#ER$
# dataset=Qwen3-Embedding-4B-stresstest # 任务名称
# dir=/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-4B
# # 在服务器上创建目录
# sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "mkdir -p /modelhub/lwy_agent/lwy_260121_stresstest/${dataset}/"
# # 拷贝模型 到 服务器
# sshpass -p '3er4#ER$' scp -P 20105 -r $dir/* coder@10.71.132.215:/modelhub/lwy_agent/lwy_260121_stresstest/${dataset}/

# passwd=3er4#ER$
# dataset=Qwen3-Reranker-4B-stresstest # 任务名称
# out_dir=lwy_260121_stresstest
# dir=/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Reranker-4B
# # 在服务器上创建目录
# sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "mkdir -p /modelhub/lwy_agent/${out_dir}/${dataset}/"
# # 拷贝模型 到 服务器
# sshpass -p '3er4#ER$' scp -P 20105 -r $dir/* coder@10.71.132.215:/modelhub/lwy_agent/${out_dir}/${dataset}/


# out_dir=lwy_260203_stresstest
# passwd=3er4#ER$
# dataset=Trained-Qwen3-Embedding-4B-stresstest # 任务名称
# dir=/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260202_ZH/Qwen3-Embedding-4B_infonce_lr6e-6_ep3_添加三方生成多任务_V1_110625/v0-20260202-110728/checkpoint-861
# # 在服务器上创建目录
# sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "mkdir -p /modelhub/lwy_agent/${out_dir}/${dataset}/"
# sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "ls /modelhub/lwy_agent/${out_dir}"
# # 拷贝模型 到 服务器
# sshpass -p '3er4#ER$' scp -P 20105 -r $dir/* coder@10.71.132.215:/modelhub/lwy_agent/${out_dir}/${dataset}/


# out_dir=lwy_260203_stresstest
# passwd=3er4#ER$
# dataset=Trained-Qwen3-Reranker-4B-stresstest # 任务名称
# dir=/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260130_ZH/Qwen3-Reranker-4B_lr6e-6_ep3_添加三方生成多任务_V1_180416/v0-20260130-180458/checkpoint-1452
# # 在服务器上创建目录
# sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "mkdir -p /modelhub/lwy_agent/${out_dir}/${dataset}/"
# sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "ls /modelhub/lwy_agent/${out_dir}"
# # 拷贝模型 到 服务器
# sshpass -p '3er4#ER$' scp -P 20105 -r $dir/* coder@10.71.132.215:/modelhub/lwy_agent/${out_dir}/${dataset}/
# sshpass -p '3er4#ER$' ssh -p 20105 coder@10.71.132.215 "ls /modelhub/lwy_agent/${out_dir}"

# sshpass -p '3er4#ER$' scp -P 23901 -r 文件夹路径_日期      coder@10.71.132.215:/modelhub/athena/llm/AH/embedding/
# sshpass -p '3er4#ER$' scp -P 23901 -r 文件夹路径_日期      coder@10.71.132.215:/modelhub/athena/llm/AH/reranker/
# /modelhub/main_agent_fc/retrieve_qwen3_4B_0121


# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/embedding"
# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/reranker"
# dataset=Qwen3-Embedding-4B-0225-0211 # 任务名称
# passwd=3er4#ER$
# dir=/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260211_ZH/Qwen3-Embedding-4B_infonce_lr6e-6_ep3_10混淆工具_V1_194325/v0-20260211-194415/checkpoint-843
# # 在服务器上创建目录
# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "mkdir -p /modelhub/athena/llm/AH/embedding/${dataset}/"
# # 拷贝模型 到 服务器
# sshpass -p '3er4#ER$' scp -P 23901 -r $dir/* coder@10.71.132.215:/modelhub/athena/llm/AH/embedding/${dataset}/


# dataset=Qwen3-Reranker-4B-0225-0206 # 任务名称
# passwd=3er4#ER$
# dir=/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260206_ZH/Qwen3-Reranker-4B_lr6e-6_ep3_原负例混淆组合_包括多任务_V1_122302/v0-20260206-122335/checkpoint-1452
# # 在服务器上创建目录
# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "mkdir -p /modelhub/athena/llm/AH/reranker/${dataset}/"
# # 拷贝模型 到 服务器
# sshpass -p '3er4#ER$' scp -P 23901 -r $dir/* coder@10.71.132.215:/modelhub/athena/llm/AH/reranker/${dataset}/

# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/embedding"
# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/reranker"



# /opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-0.6B
# /opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260325_ZH/Qwen3-Embedding-0.6B_infonce_lr6e-6_ep3_confuse10_addapp_170003/v0-20260325-170100/checkpoint-975
# sshpass -p '3er4#ER$' scp -P 23901 -r fast-main-agent-embadding-260326 coder@10.71.132.215:/modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/


# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/"
# dataset=Qwen3-Embedding-0.6B-0326 # 任务名称
# passwd=3er4#ER$
# dir=/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-0.6B
# # 在服务器上创建目录
# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "mkdir -p /modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/${dataset}/"
# # 拷贝模型 到 服务器
# sshpass -p '3er4#ER$' scp -P 23901 -r $dir/* coder@10.71.132.215:/modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/${dataset}/


# dataset=Qwen3-Embedding-0.6B-confuse10_addapp-0326 # 任务名称
# passwd=3er4#ER$
# dir=/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260325_ZH/Qwen3-Embedding-0.6B_infonce_lr6e-6_ep3_confuse10_addapp_170003/v0-20260325-170100/checkpoint-975
# # 在服务器上创建目录
# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "mkdir -p /modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/${dataset}/"
# # 拷贝模型 到 服务器
# sshpass -p '3er4#ER$' scp -P 23901 -r $dir/* coder@10.71.132.215:/modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/${dataset}/

# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/"





# sshpass -p '3er4#ER$' scp -P 23901 -r all-pa-complex-embedding-日期 coder@10.71.132.215:/modelhub/athena/llm/AH/all-pa/all-pa-complex-embedding/
# sshpass -p '3er4#ER$' scp -P 23901 -r all-pa-complex-rerank-日期 coder@10.71.132.215:/modelhub/athena/llm/AH/all-pa/all-pa-complex-rerank/

# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/all-pa/all-pa-complex-embedding/"
# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "du -sh  /modelhub/athena/llm/AH/all-pa/all-pa-complex-embedding/"
# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/all-pa/all-pa-complex-rerank/"
# sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "du -sh  /modelhub/athena/llm/AH/all-pa/all-pa-complex-rerank/"

# passwd='3er4#ER$'
# sshpass -p ${passwd} ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/all-pa/all-pa-complex-embedding/"
# dataset=all-pa-complex-embedding-260603
# dir=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260601_ZH_Agent6month_V2_324_Skills_merged/Qwen3-Embedding-4B-Agent6month_V2_324_Skills_merged_260601_125215/v0-20260601-125304/checkpoint-1500
# # 在服务器上创建目录
# sshpass -p ${passwd} ssh -p 23901 coder@10.71.132.215 "mkdir -p /modelhub/athena/llm/AH/all-pa/all-pa-complex-embedding/${dataset}/"
# # 拷贝模型 到 服务器
# sshpass -p ${passwd} scp -P 23901 -r $dir/* coder@10.71.132.215:/modelhub/athena/llm/AH/all-pa/all-pa-complex-embedding/${dataset}/
# sshpass -p ${passwd} ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/all-pa/all-pa-complex-embedding/"


# passwd='3er4#ER$'
# sshpass -p ${passwd} ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/all-pa/all-pa-complex-rerank/"
# dataset=all-pa-complex-rerank-260603
# dir=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260601_ZH_Agent6month_V2_324_Skills_merged/Qwen3-Reranker-4B-Agent6month_V2_324_Skills_merged_260601_182335/v0-20260601-182401/checkpoint-3003
# # 在服务器上创建目录
# sshpass -p ${passwd} ssh -p 23901 coder@10.71.132.215 "mkdir -p /modelhub/athena/llm/AH/all-pa/all-pa-complex-rerank/${dataset}/"
# # 拷贝模型 到 服务器
# sshpass -p ${passwd} scp -P 23901 -r $dir/* coder@10.71.132.215:/modelhub/athena/llm/AH/all-pa/all-pa-complex-rerank/${dataset}/
# sshpass -p ${passwd} ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/all-pa/all-pa-complex-rerank/"


sshpass -p '3er4#ER$' ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/fast-main-agent-embadding-260622"
passwd='3er4#ER$'
sshpass -p ${passwd} ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/"
dataset=fast-main-agent-embadding-260622
dir=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260618_ZH_0p6B_Agent6month_V2_324_Skills_merged/Qwen3-Embedding-0p6B-Agent6month_V2_324_Skills_merged_260601_165216/v0-20260618-165331/checkpoint-1500
# 在服务器上创建目录
sshpass -p ${passwd} ssh -p 23901 coder@10.71.132.215 "mkdir -p /modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/${dataset}/"
# 拷贝模型 到 服务器
sshpass -p ${passwd} scp -P 23901 -r $dir/* coder@10.71.132.215:/modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/${dataset}/
sshpass -p ${passwd} ssh -p 23901 coder@10.71.132.215 "ls /modelhub/athena/llm/AH/main-agent/fast-main-agent-embadding/"

