# 测试记录

使用合并后的独立工作树，CPU 模式。原始日志在本批次的 `integration/logs/tests03/`，以下仅去掉行尾空格。

## 源码和本地环境

原日志 SHA-256 `462ffc65d2add43e6ef1abdb3cb5cf79e0aa9821b31acb3c0ee7dcf5d3900796`

```text
5bc75868c345821da97782a88ea63da16529c55f
Python 3.10.22
pytest 9.1.1
2.7.0+cu128 False
```

## 进程退出码

原日志 SHA-256 `e24d61ff9afd94545a0f2f2b856b905cae912d1377fa53e177a246e0f4b18fb4`

```text
new 0
forward 0
all 0
```

## 专项测试

原日志 SHA-256 `0b7ffa29065ef07c45e8c35025f25ebaa901b302c7f71a65910a10cab39ed727`

```text
........................................................................ [ 86%]
...........                                                              [100%]
83 passed in 2.51s
```

## 默认前向

原日志 SHA-256 `f564afc0df66514e4b74dc982de970bc0f3eb6be91b55fdb7f01bb527f6442c2`

```text
PASS  slot_gradient          slot_emb grad norm = 1.1233e-01
PASS  slot_distinguishable   identical inputs -> max slot difference = 9.1988e-02
PASS  batch_independence     batch permutation changes output by 0.00e+00 (tol 1e-05)
PASS  checkpoint_roundtrip   reload max |delta| = 0.00e+00
PASS  ablation_semantics
PASS  fixed_equals_reuse     max |fixed - reuse| = 0.00e+00
PASS  all_arms
        {'fusion': 'vision', 'read_mode': 'refresh', 'params': 295113, 'finite': True}
        {'fusion': 'vision', 'read_mode': 'fixed', 'params': 295113, 'finite': True}
        {'fusion': 'vision', 'read_mode': 'reuse', 'params': 295113, 'finite': True}
        {'fusion': 'parallel', 'read_mode': 'refresh', 'params': 295113, 'finite': True}
        {'fusion': 'parallel', 'read_mode': 'fixed', 'params': 295113, 'finite': True}
        {'fusion': 'parallel', 'read_mode': 'reuse', 'params': 295113, 'finite': True}
        {'fusion': 'query', 'read_mode': 'refresh', 'params': 295113, 'finite': True}
        {'fusion': 'query', 'read_mode': 'fixed', 'params': 295113, 'finite': True}
        {'fusion': 'query', 'read_mode': 'reuse', 'params': 295113, 'finite': True}
        {'fusion': 'hybrid', 'read_mode': 'refresh', 'params': 295113, 'finite': True}
        {'fusion': 'hybrid', 'read_mode': 'fixed', 'params': 295113, 'finite': True}
        {'fusion': 'hybrid', 'read_mode': 'reuse', 'params': 295113, 'finite': True}

7/7 checks passed
```

## 全部测试

原日志 SHA-256 `a2d3495be071d9314b47c880044fb888389d316693ef6edbe3aba32aeee74c05`

```text
........................................................................ [ 18%]
........................................................................ [ 36%]
........................................................................ [ 54%]
........................................................................ [ 72%]
........................................................................ [ 90%]
......................................                                   [100%]
398 passed in 22.94s
```
