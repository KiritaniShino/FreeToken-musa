# MTT S4000 × FreeToken 问题与解决记录

> 目标：单张 MTT S4000（48GB，PCIe 4.0 x16，MUSA driver 5.2.0）+ 100GiB 主机内存，跑通
> `nvidia/Qwen3.8-Flash-Next-NVFP4`（123.6 GiB，offload 策略）。
> 分支：`musa/s4000-qwen38-flash-next`。本文按「问题 -> 现象 -> 根因 -> 解决」整理。

---

## 一、本轮：decode 一进来就崩溃 / 卡死（已解决）

### 1.1 现象
- 服务能起（`--dummy-weight` + 缩到 2 层/64 专家），health OK。
- 一发 `/v1/chat/completions` 立刻 `backend worker exited`：`MUSA error: an illegal memory access was encountered`；有时表现为 GPU 内核卡死（进程 100% CPU）。
- SIGUSR1 抓栈固定停在 `kernel/fast_index_copy.py` 的 `module.launch`，即 `moe/offload_cache.py` 的 `copy_missing`。

### 1.2 排查过程
1. **复现并抓拷贝计划**：在 `fast_index_copy.py` 加 `FREETOKEN_DEBUG_FIC` 门控打印（已删）。
   抓到第一次调用计划完全合法：
   `n=4, dst_indices=[0,1,2,3], src_indices=[15,35,58,62], feat=1,638,400 字节, src_dev=cpu`。
   -> **排除**「num_indices 巨大 / evict_slots 含 -1 / src 越界」这类嫌疑。
2. **对比隔离测试**：`/tmp/test_fic*.py` 全部通过，但它们用 `alloc_pinned_tensor`
   （内部 `cudaHostAlloc(Portable|Mapped)`）。
3. **关键实测**（`/tmp/test_pinmap.py`）：
   - `alloc_pinned_tensor`（cudaHostAlloc Mapped）：`host == device`（identity 成立）；
   - `mmap` + `cudaHostRegister(Portable|Mapped)`：`host=0x7fd6d0a7e000`，`dev=0x8000c43000`，**不相等**。
   而真实 expert 主机 bank 走的正是后者（`moe/host_banks.py::HostBank`，默认 `mmap` + 填充后 `pin()`）。

### 1.3 根因
`kernel/csrc/include/freetoken/pinned.h` 的 `__MUSACC__` 分支把 `host_ptr_identity()` **硬编码为 true**，
于是 `device_alias()` 把 host VA 原样塞进内核参数。GPU 去解引用一个并非 device-visible 的宿主地址
-> illegal memory access（在本卡上还会把整卡 wedge，见 2.1）。

之前的隔离测试之所以“全过”，是因为它们用 born-pinned（identity）路径，**没有**覆盖真实 bank 的
register-after-fill 路径。

### 1.4 解决
改 `pinned.h`：
- MUSA 分支 `host_ptr_identity()` 返回 `false`，让所有 host 指针经 `cudaHostGetDevicePointer`
  （mcc 的 `libMusaMapping.so` 插件映射到 `musaHostGetDevicePointer`）翻译成 device VA；
- `device_alias()` 增加 `ptr == nullptr` 短路（空占位 bank 不解引用，也不翻译）。

验证重建内核确实引用翻译函数：
`nm -D ~/.cache/tvm-ffi/freetoken__fast_index_copy_.../…so | grep HostGetDevicePointer`
-> `U musaHostGetDevicePointer`。

### 1.5 验证结果
- `/tmp/test_fic_registered.py`：用真实 `mmap+cudaHostRegister` bank（feat=1,638,400，即崩溃行宽）
  单 bank 拷贝 -> `OK`，且打印 `devalias_identity=False`。
- tiny dummy 服务三连请求全部 HTTP 200、日志 0 error：
  - 8 token、48 token decode；
  - 452 token prefill + 16 token decode。

---

## 二、本轮：排查过程中遇到的次生问题

### 2.1 GPU 被 illegal access 整卡 wedge，软件无法恢复
- **现象**：崩溃后，新进程 `musaMalloc`/H2D/`launch` 都返回成功、`musaInfo` 正常，
  但任何 kernel 的 `musaDeviceSynchronize` / `musaStreamSynchronize(0)` 永不返回；
  连 `__global__ void noop(){}` 的 `noop<<<1,1>>>` 都卡死（`/tmp/noop.c`）。杀进程无效。
- **根因**：卡死/异常的 kernel 残留在物理 GPU 上占住计算队列；容器内核线程可能卡在 D 状态等待它结束。
- **解决**：容器内无解（`/sys` 只读、无 `CAP_SYS_MODULE`、`musaDeviceReset` 无效、SDK 无复位工具）。
  只有**平台侧对宿主机 GPU 做复位**（PCIe FLR / 重载 `mtgpu` 驱动 / 迁移实例）后恢复。
- **注意**：AutoDL 的「重启/开关机」是**容器级**重启，不会复位物理 GPU
  （判据：`/proc/uptime` 仍是宿主机 38 天，而 PID 1 已重建）。需要平台复位或换机器。

### 2.2 隔离测试假阳性
- **现象**：单测全过，真实运行必崩。
- **根因**：单测用 `alloc_pinned_tensor`（identity），真实 bank 用 `mmap+cudaHostRegister`（非 identity）。
- **解决**：新增 `/tmp/test_fic_registered.py`，用真实分配路径覆盖；以后凡是涉及 host bank 的
  内核验证，必须用真实路径。

### 2.3 改头文件后 JIT 缓存是否会重建
- **疑问**：tvm-ffi 的 `load_inline` 只用源码字符串 + flags 做 hash，`#include` 的是绝对路径，
  头文件内容不在 hash 里，担心复用旧 `.so`。
- **结论**：tvm-ffi 用 ninja，编译规则带 `-MMD -MF $out.d` 和 `deps = gcc`，ninja 按头文件 mtime
  触发重编。实测改 `pinned.h` 后 `cuda_0.o` 被重建（`.ninja_log` 有新的编译记录）。
  -> 无需手动清缓存；但首次重编会花几分钟。

### 2.4 调试打印的健壮性
- **问题**：原临时打印对 `dst_indices[:n]` 直接 `.cpu().tolist()`，若 `n` 异常巨大可能爆主机内存/卡住。
- **解决**：打印前 `m = min(n, 64)`，并 `flush=True`（已随后删除，恢复原状）。

### 2.5 真实权重 decode 崩溃：flashlib LRU 内核 num_warps 超 1024 线程（已解决）
- **现象**：真实权重（48 层 / 512 专家，`moe_cache_size=11759`）第一次 decode 时，
  `flashlib.kernels.slot_cache` 的 `lru_ensure`（`_seq` 内核）launch 报
  `Triton Error [MUSA]: invalid argument`，scheduler 退出、请求 500。
- **根因**：flashlib 的 `_num_warps_for` 按 32 线程/warp 估算，16384 的 block 取 16 warps；
  而 MUSA warp=128、每 block 上限 1024 线程 -> 16*128=2048 线程，launch 非法。
  dummy（128 slot）只到 4~8 warps 所以没暴露。
- **解决**：新增 `kernel/triton/flashlib_compat.py::patch_lru_ensure_for_musa()`，在 MUSA 下把
  `flashlib...lru_ensure._num_warps_for` 夹到 `<= 8`（1024/128），并在 `moe/offload_kernels.py`
  导入时调用。单独验证：`/tmp/test_lru_ensure.py`（11759 slot，K=10）-> `warps(16384)=8`，正确。
- **注意**：这是对第三方 flashlib 的运行时 shim，不改 site-packages 文件。

---

## 三、上一轮已解决的工具链 / 内核兼容问题（汇总）

> 详见 `MUSA_BUG_HANDOFF.md` 第三节；这里只列清单，便于回看。

| 问题 | 现象 | 解决 |
|---|---|---|
| `tl.histogram` 只支持 32/64 线程 warp | MUSA warpSize=128，编译断言崩溃 | `moe_align` 用自写 `_torch_moe_align_block_size`；QSA topk 用 `torch.topk`（`FREETOKEN_QSA_TORCH_TOPK`） |
| `triton.language.target_info` 缺失 | import/编译失败 | `kernel/triton/target_info_compat.py` |
| `tl.extra.cuda.gdc_*` 缺失 | 编译失败 | `kernel/triton/gdc_compat.py`（no-op） |
| `jit.constexpr_function` 缺失 | 编译失败 | `kernel/triton/constexpr_compat.py` |
| `tl.inline_asm_elementwise` 的 PTX 不能用 | 编译/运行失败 | 改 `libdevice` 或软件路径（`activation.py`、`nvfp4_fused_moe.py` 的 `_bf16x2_scale` 等） |
| 内核访问全局 constexpr 函数 | 编译报错 | 设 `TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1`；`not X()` 改成 `if X():` |
| `launch_pdl` 参数不被接受 | 启动报错 | MUSA 下跳过（`norm.py`、`activation.py`） |
| `with_device<kDLCUDA,kDLROCM>` 不认 `kDLExtDev` | 张量校验失败 | `csrc/jit/*` 全部补 `kDLExtDev` |
| `torch` 对 fp8 `.to(bf16)` 结果错误（muDNN 不支持） | 垃圾值 / illegal access | Triton 软解内核 `e4m3_u8_to_dtype`（`kernel/triton/ple.py`）；fp8 bank 先用 uint8 分配再 view |
| `__CUDA_ARCH__` 未定义、`nanosleep.u32` asm 约束报错 | 退避 `__nanosleep` 不生效 | `fast_index_copy.cuh` 的 `wait_flag_clear` 在 MUSA 下纯自旋（offload 默认不走 flag） |
| 其他 | MUSA 分支构建 | `setup.py`（链接 `musart`）、`kernel/utils.py`（`_musa_cflags`/`_musa_arch_list`）、`kernel/ggml.py`、`_toolchain.py` 跳过 nvcc 检查 |

---

## 四、环境关键结论（便于后续复用）

- MUSA：`MTT S4000`，driver 5.2.0，mcc 5.2.0（clang 14），`warpSize=128`，`concurrentKernels=1`（一次只跑一个 kernel）。
- torch 2.11 + torch_musa（`torch.cuda is torch.musa`，MUSA tensor `is_cuda==True`）。
- Triton 3.2.0（MUSA backend），tvm-ffi `0.1.11.post1+musa.1`。
- **host 指针不能用 identity 假设**：只有 `cudaHostAlloc(Mapped)` 是 identity；`cudaHostRegister` 得到的是另一个 device VA，必须 `musaHostGetDevicePointer` 翻译。
- **崩溃会 wedge 整卡**：GPU 侧复位只能平台做。

---

## 五、真实权重跑通结果（2026-12-06）

启动命令（文本模型，offload，disk PLE，无 graph）：
```bash
ft serve --model /root/autodl-tmp/models/Qwen3.8-Flash-Next-NVFP4 \
  --moe-strategy offload --moe-cache-auto --ple-backend disk --text-model-only \
  --cuda-graph-max-bs 0 --max-running-req 1 --port 1923
```

- 加载：专家 73.4 GiB 约 2.7 min（~500 MB/s），`moe_cache_size=11759` slot，KV 8192 token；
  cgroup 内存稳定在 ~70/100 GiB。
- 推理（贪心 `temperature=0`，输出正确且确定）：
  - "What is the capital of France?" -> `"The capital of France is Paris."`（重复两次结果一致）
  - "用一句话解释什么是 GPU。" -> 正确的中文解释
  - 质数题（160 token）-> `2, 3, 5, 7, 11` 且正确解释 1 不是质数；全程 0 error。
- 说明 NVFP4 软解、GDN、QSA 稀疏注意力、hyper-connection、PLE disk、MoE offload H2D 都工作。

## 六、性能测量与 CUDA Graph（2026-12-06）

### 6.1 基线（真实权重，单请求，无 graph）
- decode 稳定 **~7.8 token/s**（~128 ms/token）；prefill 日志 ~1200 token/s。
- MoE 稳态命中 **98–99.8%**（`--moe-collect-stats` 的 `MoE decode, ... hit`），每层每步 miss ~0.1–0.6。
- `FREETOKEN_SKIP_FAST_INDEX_COPY=1` 对照：decode 7.8 -> 8.1 tok/s（+4%）=> **PCIe/offload 不是瓶颈**。
- `ft bench bw --model`：PCIe gather 17.3 GB/s，CPU MoE 44 GB/s（但和 PCIe 重叠时只有 0.3 GB/s）=> offload 是最优后端。
- 结论：decode 是**计算 + 每 kernel 启动开销**受限（prefill 每 token 0.83ms vs decode 128ms，~150x）。

### 6.2 CUDA Graph 在 MUSA 上能跑（已修复）
- **根因**：引擎默认开启 `expandable_segments`（`engine.py::_ensure_expandable_segments`），而
  torch_musa **不支持在 expandable_segments 下做 graph 捕获**：捕获期任何分配都会失败，
  报 `operation failed due to a previous error during capture` / `operation not permitted when stream is capturing`，
  并伪装成「2 MiB OOM 但还有 4–12 GiB 空闲」。
- **修复**（`engine.py`）：要捕获 graph 且是 MUSA 时跳过 expandable_segments。
- **效果**（`--moe-cache-size 8000 --memory-ratio 0.7 --cuda-graph-max-bs 1`）：
  decode **7.8 -> ~9.9 tok/s（+27%）**，TTFT 6.7 -> 3.0s，英文/中文贪心输出仍正确。
- **注意**：graph 需要捕获显存余量，`--moe-cache-auto` 会把显存占满导致 capture OOM；
  开 graph 时用 `--memory-ratio ~0.7`（或显式较小的 `--moe-cache-size`）。

### 6.3 graph + 更大 batch 目前不稳定
- `--cuda-graph-max-bs 8` 会捕获 [1,2,4,8] 四张图，共享 graph pool，需要 ~18 GiB 余量；
  余量不足时捕获在 bs=2/1 上失败（`invalid argument`/OOM）。
- 即使捕获成功，bs=8 运行时 GDN 的 **Triton autotuner** 会在首个该形状请求里现场 benchmark
  （申请 256 MiB）而 OOM。=> 需要先预热 autotune、并把 graph pool/autotuner 显存算进预算。

### 6.4 推荐配置
- 单流低延迟：`--cuda-graph-max-bs 1 --moe-cache-size 8000 --memory-ratio 0.7`（~9.9 tok/s）。
- 吞吐优先（暂不开 graph）：`--max-running-req 8 --moe-cache-auto`（8 并发聚合 ~10.9 tok/s）。

### 6.5 后续可做
- 预热 autotune 后再捕获 graph，并给 graph pool 预留显存 -> 让 graph+bs>1 可用（吞吐最大杠杆）。
- **性能分析**（torch profiler / MUPTI）定位 GDN vs MoE FP4 vs QSA 的占比，再针对最热的 kernel 优化。
- 让引擎在开 graph 时自动下调 `memory_ratio`（MUSA），避免用户手动调。
- 注意：MUSA 当前单进程独占设备（第二个进程 `invalid device ordinal`），bench 工具不能与 server 并行跑。
