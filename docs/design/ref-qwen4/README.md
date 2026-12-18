# Qwen4-35B-A3B (Qwen4Exp) ULL-IQ4_XS 的参考输出（Strata 本机引擎）

本目录记录 **本机 Strata 引擎** 对 Qwen4-35B-A3B（qwen4exp 架构）ULL-IQ4_XS 生成贪心参考输出的
可复现方法、命令、输出 token id 和 top-8 logprobs。用于给 `local-llm-cuda` 的 qwen4exp 移植做
数值/语义对照（主要对照 **token id 序列**；logprobs 只能当近似值，见 §6）。

> 状态：**可用**。参考 token 序列在两套 engine 版本、7 次运行中完全一致。
> 原生 `--dump-logits` 在这台机器上是坏的（0 字节），已用 `--serve` 行协议绕过。详见 §6。

---

## 1. 环境与输入

- 主机：Windows，RTX 3060 12 GB，32 GB RAM；GPU 驱动/显存以运行日志为准（serve 启动日志 `vram_free_mib=940`）。
- Strata 引擎（本机已安装，非仓库代码）：
  `C:\Users\32040\AppData\Local\Strata\components\shapes\q4_lite\engine\0.1.83-windows-x86_64-cuda-cuda13\strata.exe`
  （另有旧版 `...\0.1.77-windows-x86_64-cuda-cuda13\strata.exe`，结果相同）。
- ULL-IQ4_XS pack（已由 `D:\starata\Strata\control\tools\iq_pack.py` 准备好，metadata 见
  `D:\stratamodle\packs\qwen4-35b-a3b-ud-iq4_xs\.strata-prepared.json`，源为 `trunk40-UD-IQ4_XS.gguf`，
  sha256 前缀 `15f3f9dc…`）：
  `D:\stratamodle\packs\qwen4-35b-a3b-ud-iq4_xs`（`index.txt` 901 张量，native experts；它自带
  `tokenizer/{vocab.json,merges.txt,token_type.json,tokenizer.json,chat_template.jinja}`）。
- 模型目录 `D:\stratamodle\models\qwen4-35b-a3b\` 中用到的文件：
  - `trunk40-UD-IQ4_XS.gguf`（由 `qwen4_split_gguf.py` 生成的 trunk 40 层）
  - `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`（**只**提供 `per_layer_token_embd.weight` (128,160003584) IQ4_NL 的 PLE 表；无 IQ4_XS shard2）
  - `Qwen4-35B-A3B-Loop.safetensors`（Loop adapter，147 MB）
  - `expert-profile-40x256.bin`（expert residency profile）
- Python：
  - Strata 自带：`D:\starata\Strata\control\python\python.exe`（带 jinja2/torch/tokenizers；本目录脚本默认用它）
  - 系统：`D:\p0\py312\python.exe`（transformers 5.22.2，已有 `Qwen4ExpForCausalLM/Qwen4ExpTextConfig` 等类，**但本次未跑真实 qwen4exp 权重**）
- 本目录：`engine/docs/design/ref-qwen4/`（最终参考数据）；工作/临时产物：`engine/build/ref-qwen4/`（脚本 `strata_serve_ref.py`、`make_prompts.py`、`tokenizer_crosscheck.py`、`export_reference.py` 与全部日志）。

### 1.1 引擎加载这个模型的关键点（踩坑记录）

1. **不要写 `generate` 子命令**：`strata.exe` 直接接选项；写 `generate` 会报 `unknown argument: generate` 并打印帮助。
2. ULL-IQ pack 是 native (IQ) pack，必须同时给：
   `--pack <pack> --native <trunk40 gguf> --native-dense-gguf <同一 gguf> --ple-gguf <Q4_K_XL shard2>`
   以及 `--spec T`（**T ≥ 2**）和 `--prefill CHUNK`。否则报：
   `is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK`。
3. `--spec` 需要 residency table：
   `--expert-profile expert-profile-40x256.bin --expert-cache auto`。
   一旦加 `--dump-layers/--dump-residual/...` 会关掉 token graph，报：
   `--spec needs the device residency table (--expert-profile, --expert-cache and the token graph)`。
4. 本次所有可用输出都带 Loop adapter：
   `--loop-adapter Qwen4-35B-A3B-Loop.safetensors --loop-passes 2 --loop-coda universal`。
   启动日志：`loop adapter loaded (T=2 core=[12,28) coda=12 hooks=56 mode=dual_coda cd_omega=1.000 cd_thinking=1(-2,248069))`。
5. `--mmap-experts --expert-cache auto` 下，serve 的 INFO 里 `expert_cache_mib=6667 expert_slots=4103 experts=10240`、`spec=8 mtp_max=2`，模型加载约 11 s（缓存热时）。
6. `--max-context 256`（serve 用）/ `--max-context 64 --max-new 4 --greedy`（generate 用）。

---

## 2. 固定 prompt 及其 token id

`make_prompts.py` 用 pack 自带 tokenizer（`strata_tokenizer.py`，`pre=qwen4`，与 llama.cpp
`LLAMA_VOCAB_PRE_TYPE_QWEN35` 正则一致；`add_bos_token=false`，eos=248046，pad=248044）把 3 个
固定 prompt 编码。chat prompt 由 pack 的 `chat_template.jinja` 渲染（去掉 Jinja 的
`{% generation %}` mask 标签，`add_generation_prompt=true`，无 tools）：

| 名称 | 文本 | n |
|---|---|---:|
| `prompt-raw` | `The capital of France is` | 5 |
| `prompt-chat` | system `Reasoning effort is set to off.` + user `What is the capital of France? Answer with one word.`，assistant 头 + `<think></think>` | 35 |
| `prompt-chat-think` | system `Reasoning effort is set to high.` + 同一 user，assistant 头 + `<think>` | 34 |

完整文本和 id 数组在 `data/prompts.json`、`data/prompt-*.txt`、`data/prompt-*.ids.json`；
`reference.json` 里也有。`prompt-chat` 的 ids：

```
248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,3710,369,279,6511,314,9338,30,21134,440,799,3299,13,248046,198,248045,74455,198,248068,248069
```

`prompt-chat-think` 的 ids（唯一区别是 system 用 1496=`high` 而不是 974=`off`，且末尾无 `</think>`）：

```
248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,248045,846,198,3710,369,279,6511,314,9338,30,21134,440,799,3299,13,248046,198,248045,74455,198,248068
```

`prompt-raw` ids：`760,6511,314,9338,369`。

**Tokenizer 独立复核**（`tokenizer_crosscheck.py`，用 HuggingFace `tokenizers` 重新搭 byte-level BPE +
pack 的 qwen4 正则 + special tokens 重新编码）：3 个 prompt 的 id **全部 MATCH**
（`data/tokenizer_crosscheck.json`）。注意：这是对同一套 vocab/merges 的独立重新编码，**不是**
transformers `Qwen4Exp` tokenizer 代码路径的比对（那一步未做）。

---

## 3. 可复现命令（主参考：`--serve` 行协议）

`strata.exe --serve --pack … <上面 §1.1 的加载参数> --max-context 256` 会在 stdin 上接受行协议：

```
GEN <max_new> [logprobs=K] <comma-separated ids>
```

引擎先打印 `INFO …` / `READY 256 stop hold holdb`，然后对每个请求输出 `RESUME 0`、
`PP …`、若干组 `T <id>` + `LP <logprob> <id>:<lp> …`（按 logprob 降序的 top-K），最后 `DONE …`
（`stop` 表示遇到 stop token）。`logprobs=8` 给每个生成位置 top-8。这是 Strata HTTP 服务器
(`D:\starata\Strata\control\serve\server.py`) 内部包装的同一协议；本机 47831 没有在监听（见 §7），
所以 `strata_serve_ref.py` 直接起自己的子进程（只杀自己的子进程；不碰其它进程/服务）。

在仓库根目录（`C:\Users\32040\Documents\deepseek-harness\default-workspace`）执行：

```powershell
$py = 'D:\starata\Strata\control\python\python.exe'
$b  = 'engine\build\ref-qwen4'

# 0) 生成固定 prompts（幂等）
& $py "$b\make_prompts.py"

# 1) 主参考：plain prompt，贪心 4 个 token，取 top-8 logprobs
& $py "$b\strata_serve_ref.py" --ids-file "$b\prompt-raw.ids.txt" --max-new 4 --logprobs 8 --name raw

# 2) chat（enable_thinking=false），最多 16 个 token；会在 <|im_end|> 停止
& $py "$b\strata_serve_ref.py" --ids-file "$b\prompt-chat.ids.txt" --max-new 16 --logprobs 8 --name chat

# 3) chat（enable_thinking=true），最多 16 个 token
& $py "$b\strata_serve_ref.py" --ids-file "$b\prompt-chat-think.ids.txt" --max-new 16 --logprobs 8 --name chat-think

# 4) prompt 前 1..4 个 token 的 next-token top-8（给 prefill 数值参考）
foreach ($k in 1..4) {
  & $py "$b\strata_serve_ref.py" --ids-file "$b\prompt-raw-prefix$k.ids.txt" --max-new 1 --logprobs 8 --name "raw-prefix$k"
}

# 5) 独立 tokenizer 复核 / 汇总到 docs
& 'D:\p0\py312\python.exe' "$b\tokenizer_crosscheck.py"
& $py "$b\export_reference.py"
```

每个 `--name` 产出 `serve-<name>.json`（含 `args`、`send` 行、`tokens`、`lp_lines`、`done_line`）和
`serve-<name>.log`（含 `CMD:` 与全部引擎输出）。脚本里的加载参数 `model_args()` 就是 §1.1 那一组
（`--serve --pack … --native … --native-dense-gguf … --ple-gguf … --mmap-experts --spec 2 --prefill 64
--expert-profile … --expert-cache auto --loop-adapter … --loop-passes 2 --loop-coda universal --max-context 256`）。

### 3.1 等价的 `generate` CLI（只适合 token id，logits 文件是空的）

```powershell
$e = "$env:LOCALAPPDATA\Strata\components\shapes\q4_lite\engine\0.1.83-windows-x86_64-cuda-cuda13\strata.exe"
& $e --pack 'D:\stratamodle\packs\qwen4-35b-a3b-ud-iq4_xs' `
     --tokens-file "$PWD\engine\build\ref-qwen4\prompt-raw.ids.txt" `
     --native 'D:\stratamodle\models\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf' `
     --native-dense-gguf 'D:\stratamodle\models\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf' `
     --ple-gguf 'D:\stratamodle\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf' `
     --mmap-experts --spec 2 --prefill 64 `
     --expert-profile 'D:\stratamodle\models\qwen4-35b-a3b\expert-profile-40x256.bin' `
     --expert-cache auto `
     --loop-adapter 'D:\stratamodle\models\qwen4-35b-a3b\Qwen4-35B-A3B-Loop.safetensors' `
     --loop-passes 2 --loop-coda universal --max-new 4 --max-context 64 --greedy `
     --dump-logits "$PWD\engine\build\ref-qwen4\raw.logits.txt"
```

stdout：`prompt  : 760 6511 314 9338 369` / `output  : 11751 13 561 6511` /
`logits dumped …\raw.logits.txt`（但文件 0 字节）。日志 `raw-generate.log`。
0.1.77 旧版同样：输出 `11751 13 561 6511`，logits 也 0 字节（`raw-0177-generate.log`）。

---

## 4. 参考输出（贪心，token ids + 文本）

结果在 `reference.json` → `results`；`pieces` 是逐 token decode（`strata_tokenizer` 的 BPE 文本）。

| prompt | 生成 token ids | 解码文本 | 终止 |
|---|---|---|---|
| `prompt-raw` | `11751, 13, 561, 6511` | ` Paris. The capital` | max_new=4（长度截断） |
| `prompt-chat` | `57590, 248046` | `Paris<|im_end|>` | stop（`<|im_end|>`） |
| `prompt-chat-think` | `760, 1156, 16561, 264, 4145, 3296, 321, 6587, 264, 799, 36093, 4087, 13, 248069, 57590, 248046` | `The user asks a simple question and wants a one-word answer.</think>Paris<|im_end|>` | stop |

逐 token 文本（`reference.json.results.*.pieces`）：

- raw：`[" Paris", ".", " The", " capital"]`
- chat：`["Paris", "<|im_end|>"]`
- chat-think：`["The", " user", " asks", " a", " simple", " question", " and", " wants", " a", " one", "-word", " answer", ".", "</think>", "Paris", "<|im_end|>"]`

### 4.1 主参考的 top-8 logprobs（`serve-raw.json`，自然对数）

`LP` 行的第一个数是选中 token 的 logprob，后面是 `id:logprob` 降序 top-8（含被选中的那个）：

```
LP -1.243611 11751:-1.243611 3750:-2.294510 1259:-2.442732 7201:-2.832232 31586:-2.847622 7172:-2.923360 264:-3.465202 12812:-3.867384
LP -0.602925 13:-0.602925 11:-0.980877 321:-3.624068 6889:-4.447230 26:-4.922747 3709:-5.246466 318:-5.701842 198:-6.187967
LP -1.349903 561:-1.349903 198:-2.394449 11751:-2.492613 271:-2.699236 1061:-2.724192 15451:-3.125106 3437:-3.273225 1368:-3.743065
LP -0.164503 6511:-0.164503 6823:-3.573179 242476:-4.543832 3177:-4.782047 8323:-5.512290 181474:-5.866695 1118:-5.923189 7526:-6.036895
```

⚠️ 这些 logprobs **不是**逐位可复现的（见 §6）；只当“大致正确”的参考，不要用作 bit-exact 断言。
chat/chat-think 的 LP 行在 `data/serve-chat*.json` 与 `reference.json`。

### 4.2 prompt 前缀位置的 top-1（给 prefill 数值参考）

对 prompt-raw 的前缀分别请求（`--max-new 1 --logprobs 8`，每个是新进程）得到各自 next-token 的
top-8（`prompt_prefix_results` / `serve-raw-prefix{1..4}.json`）：

| 前缀（token 数） | 文本 | 预测 top-1 id | top-1 logprob |
|---|---|---:|---:|
| 1 | `The` | 2614 | -2.706787 |
| 2 | `The capital` | 3177 | -1.107686 |
| 3 | `The capital of` | 279 | -1.426841 |
| 4 | `The capital of France` | 369 | -0.716665 |

- prefix4 的 top-1 就是 prompt 的第 5 个 id（369），合理。
- 这说明可以用前缀法取到 **prompt 前 4 个位置的 top-8 分布**；完整 prompt 的 LP 第 1 行对应第 5 个位置
  （即“读完前 5 个 token 后”的 next-token）。整条 prompt 每个位置的全词表 logits 无法通过该协议取到
  （只给 top-K）。

---

## 5. 结果文件

`engine/docs/design/ref-qwen4/`：

- `README.md`（本文件）
- `reference.json`：所有 prompt 文本/ids、三组输出 tokens/pieces/decoded/top8 LP 行、前缀结果、
  tokenizer 复核、7 次 raw 运行的 top-1 logprob 稳定性
- `data/`：`prompts.json`、`prompt-{raw,chat,chat-think}.{txt,ids.json}`、`serve-{raw,chat,chat-think}.json`、
  `serve-raw-prefix{1..4}.json`、`tokenizer_crosscheck.json`，以及脚本副本
  `strata_serve_ref.py`、`make_prompts.py`、`tokenizer_crosscheck.py`

`engine/build/ref-qwen4/`（工作目录，可重建）：上述脚本 + 全部 `serve-*.{json,log}`（含
`-run2/-det/-det-noaf1/-det-noaf2/-fixed1/-fixed2` 稳定性实验）、`raw-generate.log`、
`raw-0177-generate.log`、`strata-0.1.83-help.txt`、`raw.logits.txt`（0 B，失败证据）等。

---

## 6. 稳定性 / 可信度

**Token id：可信。** prompt-raw 用 `--serve` 重复 7 次（不同环境开关）与 `generate` 两次（0.1.83、0.1.77）
均输出 `11751, 13, 561, 6511`。chat / chat-think 各自只跑了一次，但 top-1 与文本自洽。

**Logprobs：不可逐位复现。** 7 次 raw 的 top-1 logprob（每列对应 4 个生成位置）：

| run | 开关 | top-1 logprob ×4 |
|---|---|---|
| `serve-raw` | 无 | -1.243611, -0.602925, -1.349903, -0.164503 |
| `serve-raw-run2` | 无 | -1.270742, -0.587136, -1.397128, -0.231069 |
| `serve-raw-det` | `STRATA_DETERMINISTIC=1` | -1.335788, -0.606568, -1.477009, -0.155897 |
| `serve-raw-det-noaf1` | +`STRATA_ADAPT_FETCH=0` | -1.201617, -0.617442, -1.375136, -0.172693 |
| `serve-raw-det-noaf2` | 同上 | -1.243611, -0.602925, -1.349903, -0.164503（恰与 `serve-raw` 相同） |
| `serve-raw-fixed1` | +`--adapt-every 0` | -1.245872, -0.608468, -1.349425, -0.227985 |
| `serve-raw-fixed2` | 同上 | -1.354601, -0.595677, -1.407636, -0.156450 |

同一位置的 top-1 logprob 在不同运行间漂移可达 ~0.15 nats，top-8 次序也会互换（如第 4 位 6823/242476）。
引擎自己打印过 `ADAPT_FETCH is on because this card has 16 GiB of memory or less, it does not give
bit-for-bit the same text`；`STRATA_DETERMINISTIC=1` 的提示说 “every missed expert is computed on the GPU
… and the prompt does not use CPU experts” 但并不能消除漂移。**结论**：token 序列可作参考；logprob 只可
用于粗粒度核对（量级、top-1 是否被选中、top-3 成员大致一致），不要写进精确对比测试。

**未做的事 / 置信边界**：
- 未用 transformers 的 `Qwen4ExpForCausalLM` 真跑同权重对照（`D:\p0\py312` 的 transformers 5.22.2 有这些类，
  但没有 qwen4exp 的 safetensors / HF 权重；本机只有 GGUF）。因此“Strata 与 transformers 输出一致”**未验证**；
  能确认的是：Strata 读的是 Qwen4 的 pack tokenizer + chat_template，独立 `tokenizers` 重编码一致，
  且生成文本语义合理（`Paris`）。
- `--serve` 协议只给 top-8，无全词表 logits、无隐藏状态、无 KV；`--ppl`、`--prefix-tokens`、`--window-hashes`
  等隐藏参数存在但未探索（help 不含它们）。

---

## 7. 失败尝试 / 其它参考线索（均不应再当可用参考）

- **`--dump-logits` 坏**：`strata.exe`（0.1.83 与 0.1.77）打印 `logits dumped …\raw.logits.txt` 但产物 0 字节
  （`raw.logits.txt`、`raw-0177.logits.txt`）。文件被创建，无内容。
- **`--dump-layers/--dump-residual/--dump-routing` + `--spec 2`**：启动即报
  `--spec needs the device residency table (--expert-profile, --expert-cache and the token graph)`（这些 dump 开关会关 token graph）。
- **本机 strata 服务 127.0.0.1:47831**：`Get-NetTCPConnection -State Listen` 只有一个 4012（DSH Web GUI）；
  对 `http://127.0.0.1:47831/`、`/health`、`/v1/models` 均为 connection refused（目标计算机积极拒绝）。
  没有可用 HTTP completion endpoint（也未去改任何配置/重启服务）。
- **llama.cpp**：在 `D:\p0`、`D:\starata`、`D:\stratamodle`、`C:\Users\32040\AppData\Local` 递归搜
  `llama*.exe` / `*llama-cli*` / `*llama-server*` / `ollama.exe` / `koboldcpp*.exe` / `lmstudio*.exe`：均无结果
  （也无 llama 源码目录；只有 `D:\p0\py312\Lib\site-packages\gguf` 和 `D:\starata\Strata\control\third_party\strata-gguf-py`）。
- **HF 权重/缓存**：`C:\Users\32040\.cache\huggingface\hub` 只有 `models--allenai--OLMoE-1B-7B-0924`；
  `D:\p0\models` 只有 `OLMoE-1B-7B-0924`；`D:\stratamodle\models\qwen4-35b-a3b` 里没有 safetensors 主干
  （只有 147 MB 的 `Qwen4-35B-A3B-Loop.safetensors`，以及 `mtp-bf16/`、`mmproj-BF16.gguf`、
  `Qwen4-35B-A3B-Vision.strata`、`Qwen4-35B-A3B-MTP.strata.part`）。没有可用的 HF 目录直读方案。
- **transformers 5.22.2 的 Qwen4Exp 类**：存在（`transformers.models.qwen4_exp`，`Qwen4ExpConfig/ForCausalLM/TextModel/TextConfig`），
  但仅有小尺寸随机初始化才能不下载权重运行；本次未跑，不能提供真实模型 reference。要用它做真实参考，需要另想办法
  （例如从 GGUF 反量化搭权重，代价大；32 GB 内存机器放不下 bf16 35B）。
- 0.1.77 旧引擎同参数、同 prompt 输出与 0.1.83 相同（token id），logits 也 0 字节——排除“新版本回归”。

---

## 8. 给移植实现的建议用法

1. **硬对照**：用 §2 的 prompt ids 各自 prefill，贪心生成，比对 §4 的生成 token id（raw 前 4 个、chat 的前 2 个
   含 `<|im_end|>`、chat-think 的 16 个）。这些经过多次重复仍稳定。
2. **软对照**：`reference.json.results.*.top8_logprob_lines` 的 top-1/top-3 排名与数值（容差 ~0.2 nats）；
   还有 §4.2 的前缀 top-1 id。
3. **Tokenizer 对照**：用 pack 的 `vocab.json/merges.txt`、qwen4 pre-pattern、special token 集合，
   `tokenizer_crosscheck.py` 的方式可独立重算 3 个 prompt 的 ids。
4. 若要更权威的 reference：仍需一个能跑 transformers `Qwen4ExpForCausalLM` 的真实权重环境（当前本机不具备），
   或修通 Strata `--dump-logits`（未做，需要 Strata 侧支持）。
