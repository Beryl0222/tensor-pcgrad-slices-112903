# 多头训练梯度分片

行程与点击目标可通过不同视图作用于同一小组参数，参数区的权限按训练协议登记。

`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见 [交换格式](交换格式.md)。解析交换包不需要设备、模型权重或额外数据。依赖使用 Python 3.11 与 NumPy 2.2.6。

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

已准备的测试检查交换包内容及 NumPy 对这些输入的解读。

## 可复用实现

`pcgrad_slices` 提供训练循环需要的三层接口（仅依赖 NumPy）：

- `bundle`：解析并校验交换包，阻止重复分片身份、非正权重、分区物理坐标重叠等歧义输入。
- `gradient`：按物理坐标做稀疏归约；分片内重复坐标相加，页内未写出的坐标为零，整页缺失或含非有限值时该目标方向不完整。`negotiate` 只在 `cooperate` 的活跃坐标上按 `g·h < −ε‖g‖‖h‖` 判断冲突并做 PCGrad 投影，冻结坐标不参与点积也不写增量。
- `ledger`：按分区版本领取。缺页/非有限值只阻止依赖该目标的分区；独占分区只要物理范围与消费方版本兼容仍可推进；同一请求身份重送返回原领取结果（`replayed=True`），其增量不重复应用。坐标移入冻结区会改变 `cooperate` 的物理范围，旧凭据不再适用，但范围未变且版本匹配的其他分区不受影响。
- `trainer.run_step`：串联以上步骤，返回协商前后的稀疏方向、分区版本、仍然未知的坐标和当前可用的更新；`compare` 汇总两次步骤之间方向、版本、未知集合的变化。

```sh
python3 -m pcgrad_slices --event partial --event joined --event frozen
```

