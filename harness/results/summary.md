## Overall Summary

| adapter | runs | success | parse_fail / run | exec_fail / run | avg turns | avg latency (s) | avg tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| **chat** | 57 | 82% | 0.40 | 0.02 | 2.25 | 6.4 | 5,002 |
| **json** | 57 | 54% | 0.72 | 0.00 | 1.21 | 4.7 | 2,068 |
| **xml** | 57 | 100% | 0.11 | 0.00 | 3.21 | 9.8 | 9,677 |
| **dsml** | 57 | 100% | 0.00 | 0.00 | 3.56 | 10.3 | 8,812 |

## Suite: rlm

### Task Success

| scenario | chat | json | xml | dsml |
|---|---:|---:|---:|---:|
| rlm_code_audit | 4/5 (80%) ⚠ | 0/5 (0%) ⚠ | 5/5 (100%) ⚠ | 5/5 (100%) |
| rlm_html_audit | 3/5 (60%) ⚠ | 1/5 (20%) ⚠ | 5/5 (100%) | 5/5 (100%) |
| rlm_log_forensics | 3/5 (60%) ⚠ | 1/5 (20%) ⚠ | 5/5 (100%) | 5/5 (100%) |
| rlm_multihop_docs | 0/5 (0%) ⚠ | 0/5 (0%) ⚠ | 5/5 (100%) | 5/5 (100%) |

### Detailed Metrics

| scenario | adapter | runs | success | parse_fail/run | exec_fail/run | avg turns | avg latency (s) | errors |
|---|---|---:|---:|---:|---:|---:|---:|---|
| rlm_code_audit | chat | 5 | 80% | 0.60 | 0.00 | 3.20 | 8.8 | AdapterParseError |
| rlm_code_audit | json | 5 | 0% | 1.00 | 0.00 | 0.00 | 6.3 | AdapterParseError |
| rlm_code_audit | xml | 5 | 100% | 0.20 | 0.00 | 4.40 | 6.7 |  |
| rlm_code_audit | dsml | 5 | 100% | 0.00 | 0.00 | 5.00 | 6.6 |  |
| rlm_html_audit | chat | 5 | 60% | 0.80 | 0.20 | 1.80 | 3.6 | AdapterParseError |
| rlm_html_audit | json | 5 | 20% | 0.80 | 0.00 | 0.60 | 2.2 | AdapterParseError |
| rlm_html_audit | xml | 5 | 100% | 0.00 | 0.00 | 4.20 | 47.2 |  |
| rlm_html_audit | dsml | 5 | 100% | 0.00 | 0.00 | 3.80 | 4.4 |  |
| rlm_log_forensics | chat | 5 | 60% | 1.20 | 0.00 | 2.60 | 22.0 | AdapterParseError |
| rlm_log_forensics | json | 5 | 20% | 0.80 | 0.00 | 0.80 | 8.2 | AdapterParseError |
| rlm_log_forensics | xml | 5 | 100% | 0.00 | 0.00 | 3.80 | 6.2 |  |
| rlm_log_forensics | dsml | 5 | 100% | 0.00 | 0.00 | 4.00 | 44.8 |  |
| rlm_multihop_docs | chat | 5 | 0% | 2.00 | 0.00 | 0.00 | 1.1 | AdapterParseError |
| rlm_multihop_docs | json | 5 | 0% | 1.00 | 0.00 | 0.00 | 0.8 | AdapterParseError |
| rlm_multihop_docs | xml | 5 | 100% | 0.00 | 0.00 | 6.00 | 11.4 |  |
| rlm_multihop_docs | dsml | 5 | 100% | 0.00 | 0.00 | 6.60 | 22.7 |  |

## Suite: react

### Task Success

| scenario | chat | json | xml | dsml |
|---|---:|---:|---:|---:|
| s10_ten_tools | 3/3 (100%) | 0/3 (0%) ⚠ | 3/3 (100%) | 3/3 (100%) |
| s1_single_tool | 3/3 (100%) | 1/3 (33%) ⚠ | 3/3 (100%) | 3/3 (100%) |
| s3_three_tools | 3/3 (100%) | 3/3 (100%) ⚠ | 3/3 (100%) ⚠ | 3/3 (100%) |
| s_adversarial_echo | 3/3 (100%) | 3/3 (100%) ⚠ | 3/3 (100%) | 3/3 (100%) |
| s_code_write_and_run | 3/3 (100%) | 3/3 (100%) ⚠ | 3/3 (100%) ⚠ | 3/3 (100%) |
| s_deep_trajectory | 3/3 (100%) | 0/3 (0%) ⚠ | 3/3 (100%) | 3/3 (100%) |
| s_multilingual_arg | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| s_sql_quoted_strings | 3/3 (100%) | 3/3 (100%) ⚠ | 3/3 (100%) ⚠ | 3/3 (100%) |
| s_typed_nested_args | 3/3 (100%) | 3/3 (100%) ⚠ | 3/3 (100%) | 3/3 (100%) |

### Detailed Metrics

| scenario | adapter | runs | success | parse_fail/run | exec_fail/run | avg turns | avg latency (s) | errors |
|---|---|---:|---:|---:|---:|---:|---:|---|
| s10_ten_tools | chat | 3 | 100% | 0.00 | 0.00 | 4.00 | 7.1 |  |
| s10_ten_tools | json | 3 | 0% | 1.00 | 0.00 | 2.00 | 3.5 |  |
| s10_ten_tools | xml | 3 | 100% | 0.00 | 0.00 | 4.00 | 7.6 |  |
| s10_ten_tools | dsml | 3 | 100% | 0.00 | 0.00 | 4.00 | 5.4 |  |
| s1_single_tool | chat | 3 | 100% | 0.00 | 0.00 | 2.00 | 4.6 |  |
| s1_single_tool | json | 3 | 33% | 1.67 | 0.00 | 0.67 | 6.2 | AdapterParseError |
| s1_single_tool | xml | 3 | 100% | 0.00 | 0.00 | 2.00 | 1.3 |  |
| s1_single_tool | dsml | 3 | 100% | 0.00 | 0.00 | 2.00 | 0.8 |  |
| s3_three_tools | chat | 3 | 100% | 0.00 | 0.00 | 3.00 | 17.9 |  |
| s3_three_tools | json | 3 | 100% | 1.00 | 0.00 | 2.33 | 11.2 |  |
| s3_three_tools | xml | 3 | 100% | 0.67 | 0.00 | 3.00 | 12.9 |  |
| s3_three_tools | dsml | 3 | 100% | 0.00 | 0.00 | 3.33 | 8.7 |  |
| s_adversarial_echo | chat | 3 | 100% | 0.00 | 0.00 | 3.00 | 2.8 |  |
| s_adversarial_echo | json | 3 | 100% | 1.00 | 0.00 | 2.00 | 6.0 |  |
| s_adversarial_echo | xml | 3 | 100% | 0.00 | 0.00 | 3.00 | 7.4 |  |
| s_adversarial_echo | dsml | 3 | 100% | 0.00 | 0.00 | 3.00 | 8.4 |  |
| s_code_write_and_run | chat | 3 | 100% | 0.00 | 0.00 | 2.67 | 7.5 |  |
| s_code_write_and_run | json | 3 | 100% | 0.67 | 0.00 | 2.33 | 7.4 |  |
| s_code_write_and_run | xml | 3 | 100% | 0.33 | 0.00 | 3.00 | 13.3 |  |
| s_code_write_and_run | dsml | 3 | 100% | 0.00 | 0.00 | 3.00 | 5.0 |  |
| s_deep_trajectory | chat | 3 | 100% | 0.00 | 0.00 | 6.00 | 3.5 |  |
| s_deep_trajectory | json | 3 | 0% | 1.00 | 0.00 | 2.00 | 11.7 |  |
| s_deep_trajectory | xml | 3 | 100% | 0.00 | 0.00 | 6.00 | 8.4 |  |
| s_deep_trajectory | dsml | 3 | 100% | 0.00 | 0.00 | 6.00 | 10.3 |  |
| s_multilingual_arg | chat | 3 | 100% | 0.00 | 0.00 | 2.00 | 1.3 |  |
| s_multilingual_arg | json | 3 | 100% | 0.00 | 0.00 | 2.00 | 2.0 |  |
| s_multilingual_arg | xml | 3 | 100% | 0.00 | 0.00 | 2.00 | 5.2 |  |
| s_multilingual_arg | dsml | 3 | 100% | 0.00 | 0.00 | 2.00 | 1.9 |  |
| s_sql_quoted_strings | chat | 3 | 100% | 0.00 | 0.00 | 2.00 | 9.3 |  |
| s_sql_quoted_strings | json | 3 | 100% | 0.67 | 0.00 | 2.00 | 3.8 |  |
| s_sql_quoted_strings | xml | 3 | 100% | 0.67 | 0.00 | 2.00 | 4.8 |  |
| s_sql_quoted_strings | dsml | 3 | 100% | 0.00 | 0.00 | 6.67 | 14.6 |  |
| s_typed_nested_args | chat | 3 | 100% | 0.00 | 0.00 | 2.00 | 3.2 |  |
| s_typed_nested_args | json | 3 | 100% | 0.67 | 0.00 | 2.00 | 2.0 |  |
| s_typed_nested_args | xml | 3 | 100% | 0.00 | 0.00 | 2.00 | 1.3 |  |
| s_typed_nested_args | dsml | 3 | 100% | 0.00 | 0.00 | 2.00 | 1.8 |  |

## Suite: structured

### Task Success

| scenario | chat | json | xml | dsml |
|---|---:|---:|---:|---:|
| struct_adversarial_extraction | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) |
| struct_code_and_xml | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) |

### Detailed Metrics

| scenario | adapter | runs | success | parse_fail/run | exec_fail/run | avg turns | avg latency (s) | errors |
|---|---|---:|---:|---:|---:|---:|---:|---|
| struct_adversarial_extraction | chat | 5 | 100% | 0.00 | 0.00 | 1.00 | 1.1 |  |
| struct_adversarial_extraction | json | 5 | 100% | 0.00 | 0.00 | 1.00 | 1.7 |  |
| struct_adversarial_extraction | xml | 5 | 100% | 0.00 | 0.00 | 1.00 | 1.5 |  |
| struct_adversarial_extraction | dsml | 5 | 100% | 0.00 | 0.00 | 1.00 | 1.9 |  |
| struct_code_and_xml | chat | 5 | 100% | 0.00 | 0.00 | 1.00 | 1.7 |  |
| struct_code_and_xml | json | 5 | 100% | 0.00 | 0.00 | 1.00 | 1.9 |  |
| struct_code_and_xml | xml | 5 | 100% | 0.00 | 0.00 | 1.00 | 1.3 |  |
| struct_code_and_xml | dsml | 5 | 100% | 0.00 | 0.00 | 1.00 | 2.7 |  |

