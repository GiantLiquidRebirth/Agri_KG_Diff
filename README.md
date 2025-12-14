kg_diffu_agri/
├── configs/                  # 所有配置文件：模型 & 数据 & 实验设置
│   ├── dataset/
│   │   ├── plantvillage.yaml         # PlantVillage 路径、划分、增强等
│   │   ├── ai_challenge_2018.yaml    # AI Challenge 2018 配置
│   │   └── ...
│   ├── diffusion/
│   │   ├── teacher_kg.yaml           # KG-Teacher Diffusion 配置
│   │   ├── student_kd.yaml           # Student Diffusion（蒸馏后）配置
│   │   └── sampling.yaml             # 采样相关超参
│   ├── kg/
│   │   ├── mini_kg.yaml              # 节点/关系定义、KG 文件路径
│   │   └── kg_encoder.yaml           # KG 编码器结构/超参
│   └── experiments/
│       ├── lab_only_baseline.yaml    # Baseline 设置
│       ├── lab_plus_syn_ours.yaml    # Ours（Lab+合成）设置
│       └── same_budget.yaml          # Same-budget 消融设置
│
├── data/                     # 数据目录（建议用软链接指向实际数据）
│   ├── plantvillage/
│   ├── ai_challenge_2018/
│   └── ...
│
├── datasets/                 # 数据集封装（PyTorch Dataset & transforms）
│   ├── plantvillage.py
│   ├── ai_challenge_2018.py
│   ├── transforms.py         # 基础增强 & 强增强（RandAug 等）
│   └── datamodule.py         # 可选：统一 DataLoader 封装
│
├── kg/                       # 知识图谱构建 & 编码
│   ├── build_kg.py           # 从原始文件构建 mini-KG（edge list / pickle）
│   ├── kg_graph.py           # KG 图结构封装（networkx/dgl/pyg 等）
│   ├── kg_encoder.py         # GNN / R-GCN / GraphSAGE → z_KG 向量
│   └── utils.py              # 标签 ↔ KG 节点/子图 的映射工具
│
├── models/
│   ├── diffusion/            # Teacher / Student U-Net + DDPM/DDIM 组件
│   │   ├── unet_teacher.py   # 带 KG 条件的 Teacher U-Net
│   │   ├── unet_student.py   # 轻量 Student U-Net（蒸馏目标）
│   │   ├── modules.py        # time embedding, FiLM, attention 等模块
│   │   └── schedules.py      # beta schedule, noise schedule 等
│   ├── encoders/
│   │   ├── kg_encoder_wrapper.py   # 封装 kg/kg_encoder，给 diffusion 调用
│   │   └── text_encoder_stub.py    # 预留：若后续用 prompt，可在此扩展
│   └── classifiers/
│       ├── resnet50.py       # 下游分类器（Baseline & Ours 共用）
│       └── heads.py          # 线性分类头等
│
├── training/                 # 训练脚本（都带 main，可直接 python 调用）
│   ├── train_teacher.py      # 训练 KG-Teacher Diffusion
│   ├── teacher_offline.py    # Teacher offline：生成 teacher_cache.pt
│   ├── train_student_kd.py   # Student 蒸馏（用 teacher_cache 做监督）
│   ├── train_classifier.py   # 训练 ResNet-50（lab-only / lab+syn）
│   ├── loops.py              # 通用训练循环（日志、保存、调度）
│   └── kd_loss.py            # KD / Diffusion 相关损失函数
│
├── generation/               # 用训练好的 Student+KG 生成合成图像
│   ├── make_syn_dataset.py   # 批量采样，生成“合成 PlantVillage 数据集”
│   └── sampling_utils.py     # DDIM/PLMS/随机采样工具
│
├── evaluation/               # 各类评测脚本
│   ├── eval_domain_gap.py    # 在 AI Challenge 上评估 lab-only vs lab+syn
│   ├── eval_ablation.py      # No-KG / Random-KG / GAN-syn / Strong-Aug 等对比
│   ├── eval_fid_kid.py       # 统计指标：FID/KID 等
│   └── viz_samples.py        # 可视化生成样本、t-SNE 分布等
│
├── experiments/              # 训练产物和中间文件的统一存放处
│   ├── logs/
│   │   ├── teacher/
│   │   ├── student/
│   │   └── classifiers/
│   ├── checkpoints/
│   │   ├── teacher/
│   │   ├── student/
│   │   └── resnet/
│   ├── teacher_cache/
│   │   └── teacher_cache.pt  # teacher_offline 的输出
│   └── syn_data_manifests/
│       └── syn_plantvillage_student_kg.json  # 记录合成数据索引与标签
│
├── scripts/                  # 一键跑实验的 bash 脚本
│   ├── run_01_train_teacher.sh
│   ├── run_02_teacher_offline.sh
│   ├── run_03_train_student.sh
│   ├── run_04_gen_syn_dataset.sh
│   ├── run_05_train_resnet_lab_only.sh
│   ├── run_06_train_resnet_lab_plus_syn.sh
│   └── run_07_eval_domain_gap.sh
│
└── README.md                 # 项目说明 & 使用方法
