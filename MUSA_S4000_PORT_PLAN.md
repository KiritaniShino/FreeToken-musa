# FreeToken × MTT S4000：Qwen3.8-Flash-Next-NVFP4 适配计划

> 状态：进行中
> 分支：`musa/s4000-qwen38-flash-next`（基于 `main@73935e3`，不影响主分支）
> 目标硬件：MTT S4000 48 GB（PCIe 4.0 x16），主机 100 GiB 内存，NVMe 数据盘
> 目标模型：`nvidia/Qwen3.8-Flash-Next-NVFP4`（HF safetensors，123.6 GiB）

---

## 1. 背景与目标

把 FreeToken（MoE 推理引擎）移植到摩尔线程 MUSA 平台，首个目标是在单张 MTT S4000
（48 GB 显存）+ 100 GiB 主机内存上跑通 Qwen3.8-Flash-Next 的 NVFP4 版本。

首期范围：

- **只走 HF safetensors + NVFP4** 这条路径（GGUF / 视觉 / MTP 投机解码后续再做）
- **MoE 必须 offload**：主权重 73.5 GiB > 48 GB 显存
- **PLE 用 disk 后端**：pinned 需要额外 47.7 GiB 主机内存，100 GiB 装不下
- **不做 FTW 转换**：数据盘只剩 ~27 GiB，直接加载 HF 权重

验收标准：

1. 官方 `checkpoint_diagnose` 输出 PASS
2. 真实权重可装载，短 prompt 单步前向无 NaN
3. 端到端对话可用、贪心输出确定
4. 记录可用的 prefill/decode 吞吐与内存水位

---

## 2. 环境现状（已核实）

| 项目 | 状态 |
|---|---|
| GPU | MTT S4000，49152 MiB，PCIe 16x(16x)，driver 5.2.0 |
| 主机内存 | cgroup `memory.max = 100 GiB` |
| torch | 2.11.0 + torch_musa，`torch.musa.is_available() == True` |
| Triton | 3.2.0，MUSA backend `GPUTarget(backend='musa', arch=22, warp_size=128)` |
| tvm-ffi | `0.1.11.post1+musa.1`，内置 MUSA 编译支持 |
| MUSA SDK | `/usr/local/musa`，mcc 5.2.0（clang 14），`mcc -mtgpu --offload-arch=mp_22` 可编译 ggml-cuda 源 |
| 模型权重 | `/root/autodl-tmp/models/Qwen3.8-Flash-Next-NVFP4`，25 文件全部 sha256 校验通过 |

已定位的构建失败根因：tvm-ffi 的 ninja 规则只给 mcc 传了 `--offload-arch=mp_22`，
缺少 `-mtgpu`，导致 mcc 按 CUDA 处理 `.cu` 并报
`unsupported CUDA gpu architecture: mp_22`。实测补上 `-mtgpu` 后编译通过。

---

## 3. 模型与资源预算

### 3.1 结构要点

- 48 层，hidden 2560，4 条 hyper-connection 残差流（R 宽 4×2560）
- 层排布 `12 × (GDN → GDN → GDN → QSA)`：36 层 Gated DeltaNet + 12 层 Qwen Sparse Attention
- MoE：512 routed experts + 1 shared expert / 层，top-10 routed
- PLE：layer 2 的 n-gram 表，16 head × 160 维，320M 行，fp8 存 47.7 GiB，128 个 shard
- MTP：1 层（fp8），用于投机解码，首期不用
- 视觉编码器：27 层 ViT，首期用 `--text-model-only` 跳过

### 3.2 磁盘 / 内存 / 显存

| 资源 | 内容 | 大小 |
|---|---|---|
| 磁盘 | 10 个主分片 | 73.5 GiB |
| 磁盘 | PLE 表 + MTP | 50.0 GiB |
| 主机内存 | NVFP4 专家（含 block scales） | 63.3 GiB |
| 主机内存 | 运行时 / pinned staging / 页表 | ~5 GiB |
| 显存 | 非常驻专家权重（bf16 稠密部分） | 9.4 GiB（text-only） |
| 显存 | 运行时 / workspace | ~3 GiB |
| 显存 | KV + GDN 状态（8K × 4 并发） | ~1.2 GiB |
| 显存 | 专家 LRU cache | ~31 GiB ≈ 11,800 slot（约 48% 命中率） |

单专家约 2.63 MB（2.34 MB 权重 + 0.29 MB scale），共 48 × 512 = 24,576 个。

---

## 4. 实施阶段

### 阶段 1：MUSA 运行时适配层

**改动**

- `python/freetoken/__init__.py`：`torch.version.musa` 存在时执行 `torch.cuda = torch.musa`，
  让引擎里 CUDA 形状的代码（`torch.cuda.*`）直接工作
- 新增 `is_musa()` 工具函数
- 全仓库把 `device.type == "cuda"` 的判定改为 `in ("cuda", "musa")`（分词式修改，避免全局替换）
- `pin_memory` 相关 kwargs 支持 MUSA
- `.cuda_stream` → `.musa_stream`（torch_musa 的 Stream 只暴露 `musa_stream`）
- 禁用 NVTX 标注（torch_musa 不提供 `torch.cuda.nvtx`）
- 跳过 `torch.cuda.is_initialized()` 断言（torch_musa 导入即初始化）
- `engine/graph.py` 的 graph upload 改用 `stream.musa_stream`；首期可先禁用 graph
- 我的理解：只保证运行时对设备、流、内存、图、同步的调用方式在 MUSA上成立

**验收**：`import freetoken` 成功；pinned tensor 分配/拷贝自测通过。

### 阶段 2：构建系统支持 MUSA

**改动**

- `setup.py`：
  - 新增 `IS_MUSA`、`_musa_paths()`（include `/usr/local/musa/include`、lib `lib64`/`lib`、链接 `musart`）
  - `_pinned_tensor` / `_cpu_moe` / `_row_store` 链接 `musart`
  - host 源用 g++ 编译，`.cu` 源用 mcc（`("mcc" if IS_MUSA else "nvcc")` 键）
  - 新增 `csrc/cpu_moe/gpu_sync_musa.{cpp,h}`、`gpu_sync_musa_io.cu`
  - `csrc/cpu_moe/common.h` 适配 clang 的 x86 target 属性
- `python/freetoken/kernel/_toolchain.py`：MUSA 下跳过 nvcc/torch 版本一致性检查

**验收**：`python3 setup.py build_ext --inplace` 成功；三个扩展均可 import。

### 阶段 3：tvm-ffi JIT 链路

**改动**

- `python/freetoken/kernel/utils.py`：`_cuda_cflags` 增加 MUSA 分支，返回
  `DEFAULT_CFLAGS + extra + ["-mtgpu"]`，丢弃 nvcc 专属 flag（`--expt-relaxed-constexpr` 等）
- `python/freetoken/kernel/ggml.py`：MUSA 使用 `["-ffast-math", "-DGGML_USE_MUSA"]`
- 确认 `freetoken-kernel-cache` 的 CUDA 预编译包在 MUSA 上被拒绝并回退到 JIT

**验收**：ggml 扩展与一个 NVFP4 JIT 模块可编译、加载、运行。

### 阶段 4：Triton kernel 兼容层

**改动**

- 新增 `kernel/triton/target_info_compat.py`：shim 掉 triton 3.2 缺失的
  `triton.language.target_info`，`is_cuda()/is_hip()/cuda_capability_geq()` 全部返回 False，
  强制走 e4m3/nvfp4 的模拟（非原生）路径
- 新增 `kernel/triton/gdc_compat.py`：`gdc_wait` / `gdc_launch_dependents` 置为 no-op
  （GDC 是 Hopper 专属特性），并替换各 kernel 里的 `tl.extra.cuda.gdc_*`
- `constexpr_function` 在 triton 3.2 缺失时回退为普通函数
- 覆盖内核：`activation.py`、`norm.py`、`hc.py`、`moe_router.py`、`moe_shared_gate.py`、
  `e4m3_compat.py`、`mxfp8_moe.py`、`nvfp4_fused_moe.py`、`kv_rows.py`、
  GDN（`kernel/fla` + `causal_conv1d`）、QSA（`kernel/triton/qsa.py`）

**验收**：现有 kernel 单元测试（小张量）数值通过。

### 阶段 5：官方 diagnose + 权重加载路径

- 运行 `python3 scripts/checkpoint_diagnose/diagnose.py <模型目录>`
- 按报告修 naming / quant 配置问题（预期 nvidia checkpoint 直接 PASS）

**验收**：diagnose PASS。

### 阶段 6：真实权重装载与单步前向

**启动参数（bring-up）**

```bash
ft serve --model /root/autodl-tmp/models/Qwen3.8-Flash-Next-NVFP4 \
  --moe-strategy offload --moe-cache-auto \
  --ple-backend disk --text-model-only \
  --cuda-graph-max-bs 0 --max-running-req 1
```

**要打通的环节**

- host expert bank 加载（63.3 GiB）
- PLE 磁盘行读取（`_row_store` + pinned staging + H2D）
- expert offload 的 LRU cache 与 miss 流式传输
- 短 prompt 单步前向，检查无 NaN

**验收**：加载完成，短 prompt 前向输出正常。

### 阶段 7：端到端生成与正确性

- 短对话生成、chat template、tokenizer 验证
- 贪心确定性（同 prompt 两次输出一致）
- 逐 kernel 与 torch 参考实现对比（GDN 有 `gdn_reference.py`；QSA 需补参考）
- 数值 sanity：logits 范围、无 inf/nan、无异常 token

**验收**：输出连贯、确定性一致。

### 阶段 8：性能与稳定性

- 开启 CUDA graph（`--cuda-graph-max-bs` 默认/自动）
- `ft bench bw --model ...` 校准 PCIe 与 CPU 带宽
- `--moe-cache-auto` / `--moe-cache-rate` 调命中率
- 必要时 `--moe-strategy hybrid`（需要多核 CPU）
- 记录 prefill / decode 吞吐、显存与主机内存水位

**验收**：稳定运行，记录基线数据。

---

## 5. 关键设计决策

1. **不打 site-packages 补丁**：`-mtgpu` 由 FreeToken 自己的 `extra_cuda_cflags` 注入；
   arch flag 继续由 tvm-ffi 生成。
2. **最小侵入的 CUDA 别名**：`torch.cuda = torch.musa` 放在 `freetoken/__init__.py`，
   其余位置保留显式的 `("cuda", "musa")` 判定，避免全局字符串替换。
3. **先禁 CUDA graph**：`--cuda-graph-max-bs 0` 会让 `engine/graph.py` 返回空列表，
   bring-up 阶段先跑 eager，功能稳定后再开 graph。
4. **MUSA 无原生 FP4/FP8**：NVFP4 权重按 U8 解包 + E4M3 block scale 反量化为 bf16 计算；
   这是正确性与性能的重点测试对象。
5. **PLE 选 disk 后端**：避开 pinned 后端的 UVA 设备指针与 Triton gather，移植面最小。
6. **不做 FTW 转换**：数据盘余量不足，直接加载 HF safetensors。

---

## 6. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| QSA 稀疏 attention / GDN 的 Triton 算子在 MUSA 上可能不兼容 | 阻塞前向 | 优先做 kernel 单测；必要时回退 torch 参考实现（先正确后性能） |
| NVFP4 模拟路径性能差 | decode 慢 | 先功能后调优；评估 dequant + bf16 GEMM 的融合方式 |
| 100 GiB 内存水位紧 | OOM / 页缓存抖动 | `--max-running-req 1`、减小 prefill chunk、控制 pinned staging |
| 48 GB 显存下 expert cache 命中率低 | decode 受 PCIe 带宽限制 | 先用 offload，稳定后调 `moe-cache-*`，必要时 hybrid |
| MUSA pinned memory / UVA 语义差异 | H2D、PLE 读取失败 | disk 后端只依赖 pinned staging + H2D，先验证最小用例 |
| torch_musa 与 torch 2.11 的 API 差异 | 运行时断言/崩溃 | 以 `is_musa()` 分支隔离，逐步消除 |

---

## 7. 验证矩阵

| 层级 | 测试 | 通过标准 |
|---|---|---|
| 环境 | `import freetoken`、pinned 分配、matmul | 全部成功 |
| 构建 | `build_ext --inplace`、扩展 import | 成功 |
| JIT | ggml + NVFP4 Triton 模块 | 编译并运行 |
| Kernel | 各 Triton kernel 小张量数值测试 | 与参考实现一致（容差内） |
| 模型 | 官方 diagnose | PASS |
| 装载 | offload + PLE disk + text-only | 无 OOM，进入 ready |
| 前向 | 短 prompt 单步 | 无 NaN/Inf |
| 生成 | 短对话、贪心确定性 | 输出连贯且可复现 |
| 性能 | `ft bench bw` + 生成吞吐 | 记录基线 |

---

## 8. 任务映射

| 任务 | 对应阶段 |
|---|---|
| #3 MUSA 运行时适配层 | 阶段 1 |
| #4 构建系统支持 MUSA | 阶段 2 |
| #5 tvm-ffi JIT 链路打通 | 阶段 3 |
| #6 Triton kernel 兼容层 | 阶段 4 |
| #7 官方 diagnose + 权重加载路径 | 阶段 5 |
| #8 真实权重装载与单步前向 | 阶段 6 |
| #9 端到端生成与正确性 | 阶段 7 |
| #10 性能与稳定性 | 阶段 8 |

---

## 9. 参考材料

- 前一轮 MUSA 改动备份：`/root/autodl-tmp/ft_musa_backup_20261205_144646/`
  （`tracked.diff`、补丁脚本 `musa_*.py`）
- FreeToken 模型实现：`python/freetoken/models/qwen4_exp/`
- 权重校验记录：模型目录下 `manifest.json`、`download.log`
- 官方模型卡：`https://huggingface.co/Qwen/Qwen3.8-Flash-Next`
- FreeToken 文档：`docs/models.md`（MoE 策略、PLE、Qwen3.8 注意事项）、`docs/install_amd.md`（移植参考）

---

## 10. 当前状态

- [x] 权重下载完成并通过 sha256 / 结构校验（123.6 GiB）
- [x] 分支 `musa/s4000-qwen38-flash-next` 创建
- [x] 环境摸底（torch_musa / Triton / tvm-ffi / mcc）
- [x] 定位 JIT 失败根因（缺 `-mtgpu`）并验证修复方案
- [ ] 阶段 1–8（进行中）
