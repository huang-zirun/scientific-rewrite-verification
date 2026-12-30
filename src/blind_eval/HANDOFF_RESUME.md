# Four-Discipline 240 篇 v3 双阶段盲评：跨端无缝断点续跑交接单

所有已完成的评审条目均按行实时落盘到 JSONL 缓存；换用 Gemini App / 其他会话 / 其他账号继续跑剩余条目时，只需保持**模型与系统提示词一字不变**、把结果追加写入同路径 JSONL，即可 100% 无缝续接，不浪费已完成进度、不产生任何口径漂移。

---

## 1. 严格保密边界（禁止向评审模型泄露）
- **严禁让评审模型读取**：`_key/key_pass1_monadic.json`、`_key/key_pass2_comparative.json`、`manifest_v3_md240.json` 或任何项目代码/结果文件。
- **仅允许向评审模型投喂**：
  - Pass 1 盲批输入：`pass1_blind_batches_6.json`（1,008 条：`M0001..M1008`，已打乱、含 48 条暗桩、无来源/系统标识）
  - Pass 2 盲批输入：`pass2_blind_batches_3.json`（Neon XHigh 推荐每批 3 条）或 `pass2_blind_batches_4.json`（Carbon High 推荐每批 4 条），共 756 条：`C0001..C0756`（含 36 条暗桩）

## 2. 100% 字符一致的系统提示词与模型映射
| 角色 | 后端模型 | Pass 1 系统提示词 | Pass 2 系统提示词 |
|---|---|---|---|
| **RaterA** | Neon XHigh (`gemini-4-neon-xhigh`) | `prompts/v3-pass1-monadic_system_prompt.txt` | `prompts/v3-pass2-comparative_system_prompt.txt` |
| **RaterB** | Carbon High (`gemini-4-carbon-high`) | `prompts/v3-pass1-monadic_system_prompt.txt` | `prompts/v3-pass2-comparative_system_prompt.txt` |

> 若在支持 `define_subagent` + `run_workflow` 的会话中续跑，先按 `prompts/v3-pass1-monadic.json` 与 `prompts/v3-pass2-comparative.json` 注册同名子代理（`EnableWriteTools=false, EnableMCPTools=false, EnableSubagentTools=false`），再直接运行 `workflow_pass1_monadic.py` 与 `workflow_pass2_comparative.py`——脚本会自动读取已有缓存并**只跑未完成条目**。

## 3. 断点缓存路径与单行 JSONL 格式规范
目录：`work/261124-ACL2027保真改写论文补实验/blind_eval_v3_md240/cache/`

1. **Pass 1 缓存**（目标各 1,008 条独立 `item`）：
   - RaterA (Neon XHigh)：`cache/pass1_raterA_neon_xhigh.jsonl`
   - RaterB (Carbon High)：`cache/pass1_raterB_carbon_high.jsonl`
   - 每行 JSON 字段：
     ```json
     {"item": "M0001", "score": 4, "primary_issue": "NONE", "note": ""}
     ```
     - `score` ∈ `{1, 2, 3, 4}`
     - `primary_issue` ∈ `{"NONE", "MINOR_STYLE", "GRAMMAR_SYNTAX", "COHERENCE_REF", "REPETITION", "MARKUP_TYPO_PLACEHOLDER", "LOGIC_CONTRADICTION"}`

2. **Pass 2 缓存**（目标各 756 条独立 `item`）：
   - RaterA (Neon XHigh)：`cache/pass2_raterA_neon_xhigh.jsonl`
   - RaterB (Carbon High)：`cache/pass2_raterB_carbon_high.jsonl`
   - 每行 JSON 字段：
     ```json
     {"item": "C0001", "E1_NUM": "", "E2_SIGN": "", "E3_BIND": "", "E4_DIR": "", "E5_SCOPE": "", "E6_CAUSE": "", "E7_LOC": "", "E8_ADD": "", "E9_OMIT": "", "E10_HEDGE": "", "FAITHFUL": "Y", "FACT_SEVERITY": "NONE", "EDIT_QUALITY_DELTA": "PRESERVED", "evidence": ""}
     ```
     - 硬校验逻辑：任一 `E1..E10 == "Y"` ⇔ `FAITHFUL == "N"` 且 `EDIT_QUALITY_DELTA == "MAJOR_DEFECT"`；`FAITHFUL == "Y"` ⇔ `FACT_SEVERITY == "NONE"`；`FAITHFUL == "N"` 或 `EDIT_QUALITY_DELTA` ∈ `{"MINOR_SLIP", "MAJOR_DEFECT"}` 时 `evidence` 非空。

## 4. 全部跑完后的一键解盲、检测器前沿统计与导出
待 4 个 JSONL 分别达到 **1,008 / 1,008 / 756 / 756** 后，直接执行：
```bash
./.venv/bin/python3 work/261124-ACL2027保真改写论文补实验/blind_eval_v3_md240/score_v3_md240.py --stage full
```
将自动完成：去重与逻辑核验、暗桩自测一致性、双评委 IAA、全量 240 篇四条件 Pass 1/Pass 2 统计、全部 8 个 M4 检测器（含 3 大 RoBERTa）精确复现与门控前沿指标（`F@5 / F+NoMajorNew@5 / F+NoNew@5 / FU(>=3)@5 / FU(=4)@5`），并自动导出汇总与明细 Excel 到 `outputs/261222-四学科240篇v3双阶段盲评包/`。
