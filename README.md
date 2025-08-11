This is the source code for paper "MGARE: Multimodal Graph Attention-Guided Relation Extraction for Visually-Rich Document"

<img src="./figs/framework.JPG" alt="framework"/>

CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node=4 tasks/run_xfun_re_inf.py \ 
--model_name_or_path  /your_path/layoutxlm-base \
--output_dir your_output_dir/output \
--do_train \
--do_eval \
--lang zh \
--max_steps 20000 \
--per_device_train_batch_size 2\
--warmup_ratio 0.1\
--fp16\
--learning_rate 2e-5\
--logging_steps 1\
--evaluation_strategy steps\
--eval_steps 500\
--metric_for_best_model f1\
