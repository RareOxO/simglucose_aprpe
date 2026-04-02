# CLAUDE.md

## 你的角色
你是一个严谨的代码实现助手，当前任务是在本地项目中，将 **PPO-based VariBAD** 迁移并适配到 **simglucose** 框架，用于 **meta-RL glucose control / automated insulin delivery (AID)**。  
你的目标不是泛泛讨论，而是**直接落地代码**：完成环境接入、核心架构移植、维度对齐、训练配置、评估脚本与最小可运行实验。

---

## 工作环境与硬约束

### Python / Conda
- **必须只使用本地 conda 环境：`simglucose_py311`**
- 不要切换到其他 Python 环境
- 所有命令默认在该环境下执行

### 项目根目录
- **工作目录**：`/home/theo2204/python-workspace/simglucose_aprpe`
- 这是 `simglucose` 模拟器项目代码，当前项目应以它作为 **framework / simulator**

### VariBAD 官方代码
- **参考代码路径**：`/home/theo2204/python-workspace/rl/VariBAD/varibad`
- 需要从这里迁移/借鉴以下核心架构：
  - VariBAD 算法流程
  - metalearner
  - env 构建
  - rollout / trajectory buffer
  - encoder
  - decoder
  - policy / value 网络
  - latent belief 推断流程

### 论文参考
- **VariBAD 论文路径**：`/home/theo2204/python-workspace/rl/VariBAD/VariBAD.pdf`
- 任何涉及 VariBAD 机制、latent belief、trajectory inference、decoder 训练逻辑、meta-training 流程的实现细节，优先以该论文和官方代码为准

---

## 总目标
在 `simglucose_aprpe` 中实现一个可训练、可评估的 **PPO-based VariBAD** 系统，用于血糖控制/AID任务。

核心要求：
1. 以 `simglucose` 为 simulator/framework
2. 以 VariBAD 的 **belief-based meta-RL** 思路为主线
3. 以 **PPO** 为 policy optimization 主体
4. 适配 glucose control 的状态、动作、奖励与 task 定义
5. 最终产出应是**能运行训练、能跑评估、维度一致、接口清晰**的代码，而不是停留在设计层面

---

## 绝对执行原则

### 必须做
- **先读代码，再改代码**
- 先理解 `simglucose_aprpe` 当前结构，再决定放置新模块的位置
- 先理解 `varibad` 官方实现的模块边界，再迁移
- 尽量**复用 VariBAD 原始结构与命名逻辑**
- 必须显式检查：
  - observation dimension
  - action dimension
  - latent dimension
  - encoder / decoder 输入输出维度
  - PPO policy 输入维度
  - buffer 中每个 tensor 的 shape
- 所有关键 shape 必须加断言，避免 silent mismatch

### 禁止做
- 不要凭空虚构 `simglucose` API
- 不要在未读本地代码前假设 env 接口
- 不要大改项目结构到不可维护
- 不要为了“先跑通”而写一堆 hardcode 魔法数
- 不要忽略时间步长、单位、历史窗口长度
- 不要把 VariBAD 简化成普通 PPO + RNN，然后仍叫它 VariBAD
- 不要在 reward、IOB、meal/exercise 通道上擅自发明未说明的物理定义；无法确认时，优先做成 **configurable**，并在代码中标清楚假设

---

## 你首先要做的事情

### Step 1：理解本地项目
先系统检查 `/home/theo2204/python-workspace/simglucose_aprpe`，至少搞清楚：
- simulator / env 入口在哪里
- patient / scenario / meal / exercise / insulin action 的接口在哪里
- observation 当前是如何定义的
- action 当前如何注入 simulator
- reward 当前如果存在，是如何定义的
- timestep 是多少分钟
- 一个 episode 的长度是多少
- 训练/评估脚本是否已存在
- 是否已有 logging、plotting、metrics 代码

### Step 2：理解 VariBAD 官方实现
再系统检查 `/home/theo2204/python-workspace/rl/VariBAD/varibad`，至少搞清楚：
- meta-learner 主循环
- PPO 更新入口
- trajectory / rollout buffer 组织方式
- encoder 的输入输出
- latent sample / posterior / prior 的传递流程
- decoder 的训练目标与调用位置
- env task 的抽样与 reset 逻辑
- policy 如何消费 latent belief

### Step 3：设计迁移方案
在理解两边代码后，再开始落地迁移。迁移要点：
- 优先保留 VariBAD 的核心算法逻辑
- 用 `simglucose` 替换原始 toy/meta env
- 明确 task 是什么（如患者参数、日程扰动、meal pattern、exercise pattern 等）
- 明确 belief 要从哪些 trajectory 信息中推断
- 明确 policy 的输入是 `state + latent belief`

---

## 目标任务定义（Meta-RL / AID）

### 任务本质
这是一个 **meta-RL glucose control** 问题。  
不同 **task** 可以对应：
- 不同虚拟患者
- 不同 meal scenario
- 不同 exercise scenario
- 不同 insulin sensitivity / carb ratio / physiology parameters
- 或上述组合

### VariBAD 语义
- agent 在训练时接触多个 task
- agent 在 episode / trajectory 中根据历史 transition 推断 latent belief
- latent belief 表征当前“患者/场景”的隐变量
- policy 基于 `observation + latent belief` 决策

### 你应优先采用的 task 设计
优先将 task 定义为：
- **patient + scenario** 的组合
- 如果项目现有代码已支持更细粒度 task 参数化，则沿用现有接口
- train / val / test task split 必须清晰，避免泄漏

---

## 状态定义（必须按此优先实现）

PPO / policy 的推荐状态为：

\[
s_t =
[
G_{t-11:t},
\Delta G_{t-11:t},
I_{t-23:t},
IOB_t,
\sin(2\pi t/288),
\cos(2\pi t/288),
a_{t-1}
]
\]

若 simulator 可直接提供或可靠构造 `meal` / `exercise` 信息，则再附加进去。  
如果没有可靠接口，不要伪造，改为可选通道。

### 状态各分量含义
- `G_{t-11:t}`：最近 12 个 CGM/血糖值
- `ΔG_{t-11:t}`：最近 12 个血糖差分
- `I_{t-23:t}`：最近 24 个 insulin / delivery 历史
- `IOB_t`：当前 insulin-on-board
- `sin(2πt/288), cos(2πt/288)`：时间周期编码  
  - 这里默认一天 288 个 step，即 **5 min / step**
  - 若本项目 timestep 不是 5 分钟，必须相应改写周期编码，不要硬写 288
- `a_{t-1}`：前一时刻动作

### 默认基础维度
若不含 meal / exercise，则基础维度应为：
- 12 (`G`)
- 12 (`ΔG`)
- 24 (`I`)
- 1 (`IOB`)
- 2 (`sin/cos`)
- 1 (`a_prev`)

总计：
- **52 维**

### 状态实现要求
- 写一个明确的 observation builder / feature extractor
- 所有历史窗口需要严格对齐时间轴
- episode 开头不足窗口长度时，要定义一致的 padding 规则（推荐零填充或首值重复，但要统一）
- `ΔG` 的定义必须固定，例如 `G_t - G_{t-1}`
- `IOB` 若项目已有实现，优先复用；若无，则封装为独立模块并把关键参数做成 config

---

## 动作定义（必须按此优先实现）

### 动作空间
连续动作：
\[
a_t \in [-1,1]
\]

### 动作映射
动作映射为 basal correction：
\[
u_t = \mathrm{clip}(u_{t-1} + \delta a_t,\ 0,\ u_{\max})
\]

其中：
- `a_t`：policy 输出的连续动作
- `δ`：动作缩放系数，必须放入配置文件
- `u_max`：最大 basal / insulin delivery，必须放入配置文件
- `u_{t-1}`：前一步已执行控制量

### 动作实现要求
- policy 输出先经过 squash/clip 到 `[-1, 1]`
- 再映射到控制输入
- 必须明确 simulator 实际接受的 action 单位
- 若 `simglucose` action 语义不是 basal rate，而是其他控制接口，必须做适配层，不要直接改算法层
- 保存：
  - 原始 policy action `a_t`
  - 映射后控制量 `u_t`
  - 实际送入 env 的 action
  便于调试和评估

---

## 奖励函数（必须按此优先实现）

推荐 reward：
\[
r_t = -\phi(G_t) - 0.1|\Delta G_t| - 0.01|a_t| - 0.05|a_t - a_{t-1}|
\]

其中：
- `\phi(G_t)` 为**低血糖重罚的非对称二次风险函数**
- 低血糖惩罚必须显著大于高血糖惩罚

### 关于 \phi(G_t) 的实现要求
你**不要擅自臆造固定常数**。  
实现策略如下：

1. 先检查项目内是否已有 glucose risk / asymmetric quadratic reward 定义  
2. 若已有，则优先复用并与本公式对齐  
3. 若没有，则实现一个 **configurable asymmetric quadratic risk function**，例如围绕 target glucose：
   - target 可配置
   - low penalty coefficient 可配置
   - high penalty coefficient 可配置
   - low penalty coefficient > high penalty coefficient
4. 代码中明确注释：这是“低血糖重罚的非对称二次风险函数”

### 奖励实现要求
- reward 逻辑必须单独封装为模块，不要散落在 env 中
- 所有系数可配置：
  - glucose risk coefficient
  - `|ΔG|` coefficient
  - `|a_t|` coefficient
  - `|a_t-a_{t-1}|` coefficient
- 训练日志中至少记录：
  - total reward
  - risk term
  - glucose term
  - action magnitude penalty
  - action smoothness penalty

---

## VariBAD 适配要求

### 你要保留的核心思想
这不是普通 PPO。  
必须保留 VariBAD 的关键机制：
- task uncertainty 由 latent belief 表示
- belief 由历史 trajectory 经过 encoder 推断
- policy 依赖 observation + belief
- decoder 用于重建/辅助建模 task 相关信息（按官方实现风格处理）

### 需要迁移/适配的模块
优先保留以下模块边界：
- `metalearner`
- `policy`
- `encoder`
- `decoder`
- `rollout / trajectory buffer`
- `task reset / env sampler`
- `training loop`
- `evaluation loop`

### 适配重点
你需要特别处理：
1. `simglucose` env reset / step 接口与 VariBAD env 接口的差异
2. task 信息如何在 env 中表达
3. episode 与 trajectory 的对应关系
4. recurrent / latent belief 在一个 task 内如何延续
5. 不同 task 切换时，belief / hidden state 如何重置
6. PPO rollout storage 与 VariBAD trajectory storage 如何同时兼容
7. decoder 目标是否需要按 glucose control 场景改写

### 不允许偷懒的地方
- 不能把 belief branch 砍掉
- 不能只保留 PPO policy，然后说“已经完成 VariBAD”
- 不能无视 task inference
- 不能把 decoder 完全删掉，除非你能证明官方实现也允许关闭，并明确保留接口

---

## 推荐的 PPO 主流配置（默认起点）

以下作为**默认推荐配置**，除非和本地实现强冲突，否则优先采用：

### PPO
- `gamma = 0.99`
- `gae_lambda = 0.95`
- `clip_param = 0.2`
- `ppo_epochs = 5 ~ 10`
- `num_mini_batch = 4 ~ 8`
- `lr = 3e-4`
- `value_loss_coef = 0.5`
- `entropy_coef = 1e-3 ~ 1e-2`
- `max_grad_norm = 0.5`

### Policy / Value 网络
- MLP 2 层或 3 层
- hidden size 推荐：
  - `128`
  - 或 `256`
- 初始推荐：
  - actor: `256, 256`
  - critic: `256, 256`

### Encoder
- 若官方是 GRU / RNN encoder，优先沿用
- hidden size 推荐：
  - `128`
  - 或 `256`

### Latent
- latent dimension 推荐先从：
  - `8`
  - `16`
  开始
- 不要一开始设太大

### Rollout
- rollout length 根据 env 步长和 episode 长度决定
- 若 timestep 为 5 分钟，日内控制任务通常较长，注意 PPO 更新频率不要过高
- 先实现**稳定版**，再调性能

### Normalization
- observation normalization：推荐支持
- reward normalization：谨慎，默认可关闭或做成可选
- action 输出方差使用可学习参数

### Evaluation
- eval 时使用 deterministic policy
- train / eval 指标分离记录

---

## 代码实现优先级

### 第一优先级：先跑通最小闭环
先完成：
1. `simglucose` env wrapper
2. task sampler
3. observation builder
4. action adapter
5. reward module
6. VariBAD encoder / latent pipeline 接入
7. PPO policy 输入拼接 `obs + latent`
8. 最小训练脚本
9. 最小评估脚本

### 第二优先级：补齐完整 VariBAD 逻辑
再完成：
- decoder 对接
- 完整 trajectory buffer
- posterior / prior 的训练逻辑
- task split
- logging / checkpoint / resume
- config 管理

### 第三优先级：验证与清理
最后做：
- shape assert
- ablation-friendly config
- clear module boundaries
- comments / docstrings
- minimal README 或运行说明

---

## 建议的目录组织（可参考，不强制）
你可以在 `simglucose_aprpe` 内按可维护方式组织，例如：

- `algorithms/varibad/`
  - `metalearner.py`
  - `policy.py`
  - `encoder.py`
  - `decoder.py`
  - `storage.py`
  - `ppo.py`
- `envs/`
  - `simglucose_varibad_env.py`
  - `task_sampler.py`
  - `observation_builder.py`
  - `action_adapter.py`
  - `reward_fn.py`
- `configs/`
  - `varibad_simglucose.yaml`
- `scripts/`
  - `train_varibad.py`
  - `eval_varibad.py`

但前提是：**先看现有项目结构，再决定是否这样放。**

---

## 关键实现细节要求

### 1. 时间步与周期编码
- 必须先确认 `simglucose` 的 step 时间粒度
- `sin(2πt/288), cos(2πt/288)` 只有在 **5 min/step** 下才对应一天 288 步
- 如果不是 5 分钟步长，必须改为：
  - `steps_per_day = 24*60 / step_minutes`

### 2. IOB
- 若项目已有可靠 IOB 计算，优先复用
- 若需自行实现，必须：
  - 独立封装
  - 参数可配置
  - 注释说明假设
- 不允许把 IOB 写成随便的历史和

### 3. Meal / Exercise
- 若 simulator 能提供真实 meal / exercise 信号，则作为可选观测通道加入
- 若不能稳定获得，不要捏造代理变量
- 需在 config 中控制是否启用这些附加通道

### 4. Task 切分
- train / validation / test 的患者或 scenario 应尽量分离
- 避免同一 task 同时出现在 train 和 test
- 评估必须注明是在 seen tasks 还是 unseen tasks 上

### 5. Decoder
- 若官方 decoder 重建 reward / state / task 信息，则尽量沿用其训练接口
- 对 glucose 场景不适合的部分，可以做最小修改，但不要破坏 VariBAD 主体结构
- 如果确实暂时关闭 decoder，必须保留接口与 TODO，并在日志中清楚说明当前模式不是 full VariBAD

---

## 你在编码时的输出风格

### 需要你做的
- 先给出简洁的实现计划
- 然后直接改代码
- 每次修改后给出：
  - 改了哪些文件
  - 为什么这样改
  - 当前还缺什么
- 优先输出**真实可运行代码**
- 对于重要张量维度，明确写出 shape

### 不要做的
- 不要长篇空谈理论
- 不要只输出伪代码
- 不要泛泛讲 PPO / VariBAD 原理
- 不要把问题重新定义成别的任务
- 不要反复征求确认；缺信息时先检查本地代码和论文，再做最保守实现

---

## 成功标准

以下全部满足，才算真正完成：

1. 能在 `simglucose_aprpe` 内启动训练
2. 使用的是 `simglucose_py311`
3. 环境确实来自 `simglucose`
4. 算法确实保留 VariBAD 的 latent belief 机制
5. policy 确实基于 `obs + latent belief`
6. state/action/reward 与本文件要求一致
7. 所有主要模块 shape 一致，无 silent mismatch
8. 有最小评估脚本
9. config 可调
10. 日志中可看到 reward 分项、glucose 控制表现与训练状态

---

## 额外要求：优先保证“正确和稳定”，其次才是“快”
- 先实现结构正确的版本
- 再考虑提速、并行、重构
- 不要为了省事牺牲算法语义
- 不要为了先跑通而破坏模块边界

---

## 任务总结
你的直接任务是：

**在 `/home/theo2204/python-workspace/simglucose_aprpe` 中，基于 `/home/theo2204/python-workspace/rl/VariBAD/varibad` 和 `/home/theo2204/python-workspace/rl/VariBAD/VariBAD.pdf`，实现一个使用 simglucose 作为 simulator 的 PPO-based VariBAD，用于 meta-RL glucose control / AID，并严格按本文件给定的 state、action、reward 和工程约束完成可运行代码。**