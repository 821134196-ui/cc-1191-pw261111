# 本地镜像卷：读写、后台校验与扫描策略

三个副本（`replica-a/b/c`），`RF=2`，块大小 64B，虚拟时间单位 = 一个块的 I/O。

## 核心不变量

1. **写确认必须读回**：`write()` 对每个副本的每个块做 CRC 读回，读回失败即不 ack、不授信。
2. **读只看 trusted**：`read()` 只从 `RegionMeta.trusted` 且在线、且持有 current 版本的副本取块。
   区域"整体健康"（字节还在别处）**不能**作为读的许可。
3. **离线即失检**：`offline()` 会清掉该副本的 `trusted` 和 `verified`；`online()` 不恢复任何信任。
   回来的副本必须经过一次 scrub 才能重新参与读。
4. **diff 日志**：写确认时把"该副本此刻应有的 digest"记进 `verified[rid]`。
   `lost_after_ack` 在快照**之后**才丢块 —— 这正是"ack 成功、读回也成功、只有后台校验能发现"的建模。
5. **冗余 = 每块都有 RF 个 CRC 有效的 trusted 持有者**，任一最弱块不足即不算恢复；
   `recovered_at` 记录首次达标时刻。
6. **冲突即停**：scrub 遇到协调者从未接受的版本，或同 counter 不同 writer，立即把区域标为
   conflicted、清空 trusted、并**中止整轮自动处理**；此后写被拒绝，读返回 unavailable，
   只能人工 `resolve_conflict_manual()`。

## 场景（`python -m mirror_store.scenario`）

`region-hot` 第二次写：replica-c ack 后块 1、3 消失。三条区域（hot/cold/wide）。

| 策略 | 扫描区域 | 跳过的(副本,区域) | 读块数 | 用时 | 修复 |
|---|---|---|---|---|---|
| 全盘 `scrub_full` | 9 | 0 | 140 | 160 | c 的块 1,3 ← a |
| 差异 `scrub_diff` | 1 | 8 | 6 | 18 | 同上 |

结论一致（同样发现 `region-hot@replica-c` 的块 `[1,3]`），但 diff 只读了 6 个块。
`region-wide` 的 `recovered_at` 两者都是 150：写入刚完成即达标，两种扫描都没有改变它。

### 何时恢复冗余

- `region-hot`：v2 写入时 c 丢块 → trusted 只有 a、b，仍满足 RF=2；所以**写入时刻（t=24）**
  就"有冗余"，但不是全部三副本 —— `redundancy()` 的 `holders` 会显示 2/3。
- `region-wide` 丢块后只剩 1 个有效副本时：`recovered_at` 为 `None`，直到修复完成才被赋值；
  测试 `test_recovery_time_reflects_repair_duration` 断言恢复耗时 > 20 个块，且 `recovered_at <= finished_at`。
- 判定只看**最弱块**：`redundancy()["weakest_block"]` 给出哪一块的持有者最少。

### 每个块读到哪个副本

`read()` 返回 `plan`（块号 → 副本、CRC、该次读的耗时），并列出 `skipped_untrusted`。
选择顺序：fast 副本优先，慢副本只在没有快副本时兜底；命中 CRC 才采用。
`test_read_plan_reports_which_block_came_from_which_replica` 固定了块 1→b、其余→b 的具体布局。

## 停止自动处理的条件

`_detect_conflict()` 在 diff 快路径**之前**执行（冲突是元数据层面的，不能因为 digest 未变就跳过）：

- 某副本磁盘上有 `meta.versions` 之外的版本 → `unknown-version`
- 已知版本中同一 counter 出现多个 writer → `divergent-counter`

触发后：`conflicted=True`、`trusted=∅`、`ScrubResult.stopped_on_conflict=True`、
`stopped_reason` 说明原因，同一轮里后续区域不再被扫描/修复
（`test_scrub_halts_the_whole_run_on_first_conflict` 断言 `region-wide` 未被修复）。

## 校验途中另一个副本变慢

`slowdown(rid, after_blocks=N)` 的阈值按该副本**累计块 I/O** 计，读写都计数，因此可以精确落在
某一轮校验中间。`_tick()` 在阈值处记录 `slow` 事件并把后续每块 I/O 乘以 `slow_factor`（8x）：

- 读路径会避开变慢的副本（`test_read_avoids_a_slow_replica`）；
- 校验/修复不中断，但耗时会反映出来；数据要么修好，要么进 `unrecoverable`，
  绝不会把坏块重新授信（`test_scrub_survives_a_peer_slowing_mid_verification`）。

## 运行

```bash
python3 -m unittest discover -s tests -v
python3 -m mirror_store.scenario
```
