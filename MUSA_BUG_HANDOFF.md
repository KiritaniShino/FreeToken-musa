# FreeToken × MTT S4000：decode 前向卡死/崩溃问题交接

> 状态：**已解决**（2026-12-06）——根因见下方「零、解决摘要」
> 日期：2026-12-05
> 分支：`musa/s4000-qwen38-flash-next`（`/root/autodl-tmp/freetoken`）
> 目标：在单张 MTT S4000（48GB，PCIe 4.0 x16，driver 5.2.0）+ 100GiB 主机内存上跑通
> `nvidia/Qwen3.8-Flash-Next-NVFP4`（123.6 GiB，位于 `/root/autodl-tmp/models/Qwen3.8-Flash-Next-NVFP4`）

---

## 零、解决摘要（2026-12-06）

**根因**：不是 indices 非法（复现时抓到合法计划 `n=4, dst=[0,1,2,3], src=[15,35,58,62]`）。真实 expert 主机 bank 走的是 `mmap + cudaHostRegister(Mapped)`（`moe/host_banks.py` 的默认 pin-after-fill），在 MUSA 上这种注册内存的 **device VA ≠ host VA**（实测 `host=0x7fd6..` vs `dev=0x8000c43000`）；而 `kernel/csrc/include/freetoken/pinned.h::device_alias` 在 `__MUSACC__` 下**硬编码 identity**，把 host VA 直接给内核 → GPU 读宿主 VA → illegal memory access（并进一步把整张卡 wedge）。之前的隔离测试用 `alloc_pinned_tensor`（`cudaHostAlloc(Mapped)`，identity），所以漏测。

**修复**：`pinned.h` 中 MUSA 的 `host_ptr_identity()` 改为 `false`，让 host 指针统一经 `cudaHostGetDevicePointer`（mcc 插件映射到 `musaHostGetDevicePointer`）翻译；`device_alias` 加 `nullptr` 短路。重建的内核已引用 `musaHostGetDevicePointer`。

**验证**：
- `/tmp/test_fic_registered.py`（真实 mmap+register bank，feat=1,638,400）拷贝正确；
- tiny dummy 服务三次请求（8 / 48 token decode，452 token prefill）均 HTTP 200，日志 0 error。

**运维注意**：这个 illegal access 会把 MTT S4000 整卡 wedge（连 `noop<<<1,1>>>` 都不返回），容器开关机清不掉，必须平台侧复位 GPU。细节见 memory。

---

## 一、问题一句话总结

**服务能启动，但一发推理请求就崩（异步 illegal memory access / segfault）或卡死（GPU 内核死循环烧 CPU）。**
用 SIGUSR1 抓 Python 栈，主线程固定停在
`python/freetoken/kernel/fast_index_copy.py` 的 `module.launch(...)`（offload 的 MoE expert H2D 拷贝内核），
即 `moe/offload_cache.py:1347 copy_missing` 调用链。

## 二、关键现象

| 现象 | 说明 |
|---|---|
| 启动正常 | `ft serve` 用 `--dummy-weight` + `--hf-overrides` 缩到 2 层/64 专家，~45s 起，`API server ready`，health ok |
| 请求崩溃 | `/v1/chat/completions` 一进来就 `backend worker exited`；日志多为 `MUSA error: an illegal memory access was encountered` 或 `Segfault` |
| 请求卡死 | 有时不崩，而是 GPU 内核死循环，scheduler 子进程单线程 ~90-100% CPU 持续烧 |
| SIGUSR1 抓栈 | 已给 `launch.py` 注册 `faulthandler.register(SIGUSR1, all_threads=True)`（改动已留在仓库）。卡死时发 `kill -USR1 <scheduler_pid>`，主线程栈停在 `fast_index_copy_jit` 的 `module.launch`（`fast_index_copy.py:132`） |
| 隔离测试全过 | `fast_index_copy` 单独测（per-bank、fused multi、真实银行尺寸/3D 布局/host 切片）**全部正确**（见下方测试脚本） |

## 三、已定位/已排除

1. **不是模型 kernel 本身的问题**：Gated Residual（`test_mhc` 15 passed）、GDN（`test_gdn` 2 passed）、PLE disk（`test_ple_disk` 6 passed）、QSA backend（`test_qsa_backend` 10 passed）、hyper-connection 全过。崩溃点在 `fast_index_copy`（offload H2D 拷贝），不是 GDN/QSA/MoE GEMM。
2. **fast_index_copy 内核单独测是对的**——问题极可能是**真实运行时传入的 indices 非法**（`num_indices` 巨大、或 `evict_slots`/`src_indices` 含越界值/负值），或 `wait_flag` 机制在 MUSA 上不可靠。
3. `MUSA_LAUNCH_BLOCKING=1` 对 Triton MUSA 后端**无效**（无法精确定位第一个出错内核）。
4. `torch_musa` 的 `torch.cuda.synchronize()` 报错不可靠（异步上报）。
5. **已知 MUSA 工具链限制**（都已绕过，见改动清单）：
   - MUSA Triton 3.2 的 `tl.histogram` 只支持 32/64 线程 warp，MUSA 是 128 → **编译断言崩溃**。已用 torch 回退（`moe_align` 自写 `_torch_moe_align_block_size`、QSA topk 用 `FREETOKEN_QSA_TORCH_TOPK`）。
   - `triton.language.target_info` 在 triton 3.2 缺失 → `kernel/triton/target_info_compat.py`。
   - `triton.language.extra.cuda.gdc_*` 缺失 → `kernel/triton/gdc_compat.py`（no-op）。
   - `triton.runtime.jit.constexpr_function` 缺失 → `kernel/triton/constexpr_compat.py`。
   - `tl.inline_asm_elementwise` 的 PTX asm 在 MUSA 不能用 → 改用 `libdevice` 或软件路径（`activation.py`、`nvfp4_fused_moe.py` 的 `_bf16x2_scale` 等）。
   - 全局 constexpr 函数在 kernel 内访问 → 设 `TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1`；`not X()` 的 `__not__` 在 triton 3.2 会报错 → 改正形式 `if X():`（已改）。
   - `launch_pdl` 启动 kwarg MUSA 不接受 → MUSA 下跳过（`norm.py`、`activation.py`）。
   - `with_device<kDLCUDA,kDLROCM>` 不认 MUSA 的 `kDLExtDev` → 全部补 `kDLExtDev`（`csrc/jit/*.cu`）。
   - MUSA 上 `torch` 对 fp8 tensor 的转换（`.to(bf16)`）**是错的**（muDNN 不支持 → 垃圾值/illegal access）→ 写 `e4m3_u8_to_dtype` Triton 软解内核（`kernel/triton/ple.py`），PLE disk 用它。
   - `__CUDA_ARCH__` 在 MUSA 未定义 → `wait_flag_clear` 的退避 `__nanosleep` 不生效；且 MUSA clang 对 `nanosleep.u32` asm 的寄存器约束 `"r"/"l"` 都报错 → 目前 MUSA 分支改成了**纯空转**（这可能就是死循环的诱因之一，见下）。

## 四、当前改动（git diff 大致范围）

- `setup.py`：MUSA 分支（`_musa_paths`、`IS_MUSA`、链接 `musart`）
- `python/freetoken/kernel/utils.py`：`_musa_cflags`（加 `-x musa -fplugin=libMusaMapping.so`）、`_musa_arch_list`、`load_jit/load_aot` 加 MUSA 分支
- `python/freetoken/kernel/ggml.py`：`-DGGML_USE_MUSA`
- `python/freetoken/kernel/_toolchain.py`：跳过 nvcc 检查
- `python/freetoken/kernel/triton/`：`target_info_compat.py`、`gdc_compat.py`、`constexpr_compat.py`（新增）；`activation.py`、`e4m3_compat.py`、`nvfp4_fused_moe.py`、`mxfp8_moe.py`、`kv_rows.py`、`bf16_linear.py`、`moe_shared_gate.py`、`moe_router.py`、`hc.py`、`norm.py`、`inkling2_prologue.py`、`ple.py`、`qsa/topk.py`（补 `kDLExtDev`/正形式/软解）
- `python/freetoken/kernel/csrc/include/freetoken/`：`hip_compat.h`（加 `FREETOKEN_USE_MUSA`）、`source_location.h`（新增，MUSA 无 `std::source_location`）、`pinned.h`（`device_alias` 认 `kDLExtDev`，MUSA UVA identity 直接返回指针）、`utils.h`/`utils.cuh`/`tensor.h`（source_location 替换、ranges 改循环）
- `python/freetoken/kernel/csrc/jit/`：`fast_index_copy.cuh`（MUSA 分支用 `__builtin_nontemporal_load/store` + `nanosleep` 处理）、`index.cu`/`store.cu`/`fast_index_copy.cuh` 的 `with_device` 补 `kDLExtDev`
- `python/freetoken/kernel/fast_index_copy.py`：加了 `FREETOKEN_DEBUG_FIC` / `FIC-FIRST` debug 打印（**临时**，可删）
- `python/freetoken/models/qwen4_exp/`：`ple.py`（oracle fp8 转 CPU）、`ple_disk.py`（fp8 软解）、`model.py`（`MUSA_SYNC_EACH_LAYER` 逐层 sync，**临时**）、`moe.py`（无）
- `python/freetoken/moe/fused.py`：`_torch_moe_align_block_size`（MUSA 回退）+ 入口分支
- `python/freetoken/moe/offload_cache.py`：fp8 银行分配用 uint8 再 view（避免 muDNN fp8 fill）
- `python/freetoken/engine/engine.py`：跳过 `is_initialized` 断言
- `python/freetoken/engine/sample.py`：`torch.cuda.nvtx` 兼容
- `python/freetoken/utils/`：`torch_utils.py`（`is_musa`/`stream_handle`/`nvtx_annotate` 兼容）、`arch.py`（`is_musa`）
- `python/freetoken/kernel/backend.py`：`is_musa`，flashinfer/sgl/vllm probe 在 MUSA 返回 False
- `python/freetoken/server/launch.py`：`faulthandler.register(SIGUSR1)`

## 五、复现方法

```bash
cd /root/autodl-tmp/freetoken
# 1) 起服务（tiny dummy）
PYTHONPATH=python ft serve \
  --model /root/autodl-tmp/models/Qwen3.8-Flash-Next-NVFP4 \
  --dummy-weight \
  --hf-overrides '{"text_config":{"num_hidden_layers":2,"num_experts":64,"num_experts_per_tok":4,"moe_intermediate_size":640,"layer_types":["full_attention","linear_attention"]}}' \
  --moe-strategy offload --moe-cache-auto --ple-backend disk --text-model-only \
  --cuda-graph-max-bs 0 --max-running-req 1 --port 1923

# 2) 等 ready（~45s），发请求
curl -s http://127.0.0.1:1923/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next-NVFP4","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":8}'

# 3) 若卡死：找到 scheduler 子进程，发 SIGUSR1 抓栈
#  scheduler 是 ft serve 的 python 子进程（pgrep -f 'ft serve' 里 CPU ~100% 的那个）
kill -USR1 <scheduler_pid>   # 栈会打到服务日志
```

注意：每次重启前要先清掉残留进程和端口（`ss -tlnp | grep -E '1923|1924'`，`kill -9` 对应 pid）。1924 是 TP 内部通信端口，残留进程会占住导致启动失败。

## 六、隔离测试（证明内核本身 OK）

`fast_index_copy` 单独测（per-bank、真实银行尺寸、真实 slot/index 语义）通过：
- `/tmp/test_fic.py`：per-bank，feat=2048/1.6MB，host pinned src + musa dst，`dst_indices`/`src_indices` 为真实 slot/行号 → OK
- `/tmp/test_fic_multi2.py`：fused multi，3 bank，真实 `device_ptr` → OK
- `/tmp/test_fic3.py`：per-bank + 真实 evict_slots（0,1,2）+ src_indices（5,7,9）→ OK
- `/tmp/test_fic4.py`：3D host slice src + 3D dst → OK

## 七、怀疑点 / 下一步建议

按优先级：

1. **`num_indices` 是否被写成巨大值**：`ensure_experts` 用 flashlib 的 `lru_ensure` 写 `src_indices/evict_slots/num_indices`。若 `num_indices[0]` 是个大数，`fast_index_copy` 的 `max_loops` 会大到近乎死循环。**验证方法**：在 `copy_missing`（offload_cache.py:1347）调用前，把 `self.num_indices[0].item()` 打印出来（用 `item()` 而非 `.cpu()` 看是否一样，MUSA 上 `.cpu()` 可能触发异步错误）。
2. **`wait_flag_clear` 的 MUSA 空转**：目前 MUSA 分支是纯 `atomicAdd(flag,0)` 死等（因为 `nanosleep.u32` 约束在 MUSA clang 编译不过）。如果 `kWaitOnFlag` 被误开了（priority != None 或 fused multi 传了 wait_flag），就会死循环。**但 offload 默认 `priority=None` 不走 flag**——需要确认 `kWaitOnFlag` 是否为 false。
3. **`evict_slots` 含 -1**：`ensure` 的 LRU 内核可能把未分配的 slot 留成 -1，`fast_index_copy` 用 `dst_indices[row]` 作偏移会读到负地址 → 非法访问/segfault。隔离测试里我手动填的都是合法值，真实场景可能有 -1。
4. **flashlib `lru_ensure` 在 MUSA 上是否真的正确**：它在 MUSA 上跑通了（`/tmp` 里测过 slots=[[0,1],[2,3]]），但真实 decode 场景的并发/图捕获下行为未验证。
5. 如果确认是 offload 缓存路径的问题，**用 `--moe-strategy fused` 做对照**（tiny 模型能装进 48GB）——若 fused 能跑通，则彻底定位为 offload 拷贝/缓存逻辑问题。

## 八、环境参考

- torch 2.11 + torch_musa（`torch.cuda is torch.musa`，MUSA tensor `is_cuda==True`）
- Triton 3.2.0（MUSA backend，`GPUTarget(backend='musa', arch=22, warp_size=128)`）
- tvm-ffi `0.1.11.post1+musa.1`（mcc 编译，`--offload-arch=mp_22`）
- MUSA SDK `/usr/local/musa`，mcc 5.2.0（clang 14）
- 前一轮 MUSA 改动备份：`/root/autodl-tmp/ft_musa_backup_20261205_144646/`（旧 diff，仅供参考）
- 计划文档：`/root/autodl-tmp/freetoken/MUSA_S4000_PORT_PLAN.md`
