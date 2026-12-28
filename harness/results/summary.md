## Overall Summary

| adapter | runs | success | parse_fail / run | exec_fail / run | avg turns | avg latency (s) | avg tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| **chat** | 102 | 83% | 0.37 | 0.06 | 2.75 | 4.8 | 9,183 |
| **json** | 102 | 55% | 0.75 | 0.00 | 1.61 | 3.9 | 4,660 |
| **xml** | 102 | 100% | 0.13 | 0.04 | 3.75 | 7.6 | 14,708 |
| **dsml** | 102 | 100% | 0.00 | 0.03 | 4.12 | 6.0 | 14,259 |

## Suite: rlm

### Task Success

| scenario | chat | json | xml | dsml |
|---|---:|---:|---:|---:|
| rlm_code_audit | 4/6 (67%) ⚠ | 2/6 (33%) ⚠ | 6/6 (100%) | 6/6 (100%) |
| rlm_html_audit | 2/6 (33%) ⚠ | 0/6 (0%) ⚠ | 6/6 (100%) | 6/6 (100%) |
| rlm_log_forensics | 3/6 (50%) ⚠ | 1/6 (17%) ⚠ | 6/6 (100%) | 6/6 (100%) |
| rlm_multihop_docs | 3/6 (50%) ⚠ | 5/6 (83%) ⚠ | 6/6 (100%) | 6/6 (100%) |
| rlm_policy_synthesis | 1/6 (17%) ⚠ | 1/6 (17%) ⚠ | 6/6 (100%) ⚠ | 6/6 (100%) |
| rlm_semantic_triage | 6/6 (100%) ⚠ | 1/6 (17%) ⚠ | 6/6 (100%) ⚠ | 6/6 (100%) |

### Detailed Metrics

| scenario | adapter | runs | success | parse_fail/run | exec_fail/run | avg turns | avg latency (s) | errors |
|---|---|---:|---:|---:|---:|---:|---:|---|
| rlm_code_audit | chat | 6 | 67% | 0.67 | 0.00 | 2.50 | 4.0 | AdapterParseError |
| rlm_code_audit | json | 6 | 33% | 0.67 | 0.00 | 1.67 | 4.5 | AdapterParseError |
| rlm_code_audit | xml | 6 | 100% | 0.00 | 0.00 | 4.33 | 6.9 |  |
| rlm_code_audit | dsml | 6 | 100% | 0.00 | 0.00 | 5.83 | 8.5 |  |
| rlm_html_audit | chat | 6 | 33% | 1.33 | 0.33 | 1.33 | 6.0 | AdapterParseError |
| rlm_html_audit | json | 6 | 0% | 1.00 | 0.00 | 0.00 | 2.3 | AdapterParseError |
| rlm_html_audit | xml | 6 | 100% | 0.00 | 0.33 | 4.33 | 10.0 |  |
| rlm_html_audit | dsml | 6 | 100% | 0.00 | 0.17 | 5.50 | 8.4 |  |
| rlm_log_forensics | chat | 6 | 50% | 1.00 | 0.00 | 1.83 | 9.1 | AdapterParseError |
| rlm_log_forensics | json | 6 | 17% | 0.83 | 0.00 | 0.50 | 4.6 | AdapterParseError |
| rlm_log_forensics | xml | 6 | 100% | 0.00 | 0.00 | 4.33 | 8.6 |  |
| rlm_log_forensics | dsml | 6 | 100% | 0.00 | 0.00 | 4.17 | 6.9 |  |
| rlm_multihop_docs | chat | 6 | 50% | 1.50 | 0.00 | 3.17 | 4.3 | AdapterParseError |
| rlm_multihop_docs | json | 6 | 83% | 0.17 | 0.00 | 5.33 | 7.3 | AdapterParseError |
| rlm_multihop_docs | xml | 6 | 100% | 0.00 | 0.00 | 6.17 | 8.6 |  |
| rlm_multihop_docs | dsml | 6 | 100% | 0.00 | 0.00 | 7.50 | 8.5 |  |
| rlm_policy_synthesis | chat | 6 | 17% | 1.67 | 0.00 | 1.00 | 2.6 | AdapterParseError |
| rlm_policy_synthesis | json | 6 | 17% | 0.83 | 0.00 | 1.17 | 3.4 | AdapterParseError |
| rlm_policy_synthesis | xml | 6 | 100% | 0.17 | 0.00 | 7.33 | 20.3 |  |
| rlm_policy_synthesis | dsml | 6 | 100% | 0.00 | 0.00 | 7.17 | 15.7 |  |
| rlm_semantic_triage | chat | 6 | 100% | 0.17 | 0.67 | 8.00 | 26.2 |  |
| rlm_semantic_triage | json | 6 | 17% | 0.83 | 0.00 | 1.17 | 4.0 | AdapterParseError |
| rlm_semantic_triage | xml | 6 | 100% | 0.33 | 0.33 | 8.00 | 40.3 |  |
| rlm_semantic_triage | dsml | 6 | 100% | 0.00 | 0.33 | 8.00 | 19.4 |  |

## Suite: react

### Task Success

| scenario | chat | json | xml | dsml |
|---|---:|---:|---:|---:|
| s10_ten_tools | 6/6 (100%) | 0/6 (0%) ⚠ | 6/6 (100%) | 6/6 (100%) |
| s1_single_tool | 6/6 (100%) | 3/6 (50%) ⚠ | 6/6 (100%) | 6/6 (100%) |
| s3_three_tools | 6/6 (100%) | 6/6 (100%) ⚠ | 6/6 (100%) ⚠ | 6/6 (100%) |
| s_adversarial_echo | 6/6 (100%) | 6/6 (100%) ⚠ | 6/6 (100%) | 6/6 (100%) |
| s_code_write_and_run | 6/6 (100%) | 6/6 (100%) ⚠ | 6/6 (100%) ⚠ | 6/6 (100%) |
| s_deep_trajectory | 6/6 (100%) | 0/6 (0%) ⚠ | 6/6 (100%) | 6/6 (100%) |
| s_multilingual_arg | 6/6 (100%) | 5/6 (83%) | 6/6 (100%) ⚠ | 6/6 (100%) |
| s_sql_quoted_strings | 6/6 (100%) | 2/6 (33%) ⚠ | 6/6 (100%) ⚠ | 6/6 (100%) |
| s_typed_nested_args | 6/6 (100%) | 6/6 (100%) ⚠ | 6/6 (100%) | 6/6 (100%) |

### Detailed Metrics

| scenario | adapter | runs | success | parse_fail/run | exec_fail/run | avg turns | avg latency (s) | errors |
|---|---|---:|---:|---:|---:|---:|---:|---|
| s10_ten_tools | chat | 6 | 100% | 0.00 | 0.00 | 4.00 | 3.2 |  |
| s10_ten_tools | json | 6 | 0% | 1.17 | 0.00 | 1.67 | 4.2 | AdapterParseError |
| s10_ten_tools | xml | 6 | 100% | 0.00 | 0.00 | 4.00 | 3.7 |  |
| s10_ten_tools | dsml | 6 | 100% | 0.00 | 0.00 | 4.00 | 2.4 |  |
| s1_single_tool | chat | 6 | 100% | 0.00 | 0.00 | 2.00 | 1.8 |  |
| s1_single_tool | json | 6 | 50% | 1.50 | 0.00 | 1.00 | 3.2 | AdapterParseError |
| s1_single_tool | xml | 6 | 100% | 0.00 | 0.00 | 2.00 | 1.8 |  |
| s1_single_tool | dsml | 6 | 100% | 0.00 | 0.00 | 2.00 | 1.6 |  |
| s3_three_tools | chat | 6 | 100% | 0.00 | 0.00 | 3.00 | 4.0 |  |
| s3_three_tools | json | 6 | 100% | 1.00 | 0.00 | 2.00 | 3.2 |  |
| s3_three_tools | xml | 6 | 100% | 1.00 | 0.00 | 3.00 | 3.9 |  |
| s3_three_tools | dsml | 6 | 100% | 0.00 | 0.00 | 3.00 | 2.3 |  |
| s_adversarial_echo | chat | 6 | 100% | 0.00 | 0.00 | 3.00 | 2.7 |  |
| s_adversarial_echo | json | 6 | 100% | 0.83 | 0.00 | 2.33 | 4.3 |  |
| s_adversarial_echo | xml | 6 | 100% | 0.00 | 0.00 | 3.00 | 3.1 |  |
| s_adversarial_echo | dsml | 6 | 100% | 0.00 | 0.00 | 3.00 | 2.3 |  |
| s_code_write_and_run | chat | 6 | 100% | 0.00 | 0.00 | 3.00 | 3.5 |  |
| s_code_write_and_run | json | 6 | 100% | 1.00 | 0.00 | 2.17 | 4.9 |  |
| s_code_write_and_run | xml | 6 | 100% | 0.33 | 0.00 | 3.00 | 5.7 |  |
| s_code_write_and_run | dsml | 6 | 100% | 0.00 | 0.00 | 3.00 | 4.9 |  |
| s_deep_trajectory | chat | 6 | 100% | 0.00 | 0.00 | 6.00 | 4.4 |  |
| s_deep_trajectory | json | 6 | 0% | 1.17 | 0.00 | 1.67 | 8.7 | AdapterParseError |
| s_deep_trajectory | xml | 6 | 100% | 0.00 | 0.00 | 6.00 | 5.0 |  |
| s_deep_trajectory | dsml | 6 | 100% | 0.00 | 0.00 | 6.00 | 3.8 |  |
| s_multilingual_arg | chat | 6 | 100% | 0.00 | 0.00 | 2.00 | 2.4 |  |
| s_multilingual_arg | json | 6 | 83% | 0.00 | 0.00 | 2.00 | 2.1 |  |
| s_multilingual_arg | xml | 6 | 100% | 0.17 | 0.00 | 2.00 | 1.7 |  |
| s_multilingual_arg | dsml | 6 | 100% | 0.00 | 0.00 | 2.00 | 3.1 |  |
| s_sql_quoted_strings | chat | 6 | 100% | 0.00 | 0.00 | 2.00 | 2.8 |  |
| s_sql_quoted_strings | json | 6 | 33% | 1.50 | 0.00 | 0.67 | 2.9 | AdapterParseError |
| s_sql_quoted_strings | xml | 6 | 100% | 0.17 | 0.00 | 2.17 | 3.9 |  |
| s_sql_quoted_strings | dsml | 6 | 100% | 0.00 | 0.00 | 4.83 | 7.0 |  |
| s_typed_nested_args | chat | 6 | 100% | 0.00 | 0.00 | 2.00 | 1.7 |  |
| s_typed_nested_args | json | 6 | 100% | 0.17 | 0.00 | 2.00 | 2.1 |  |
| s_typed_nested_args | xml | 6 | 100% | 0.00 | 0.00 | 2.00 | 2.2 |  |
| s_typed_nested_args | dsml | 6 | 100% | 0.00 | 0.00 | 2.00 | 1.5 |  |

## Suite: structured

### Task Success

| scenario | chat | json | xml | dsml |
|---|---:|---:|---:|---:|
| struct_adversarial_extraction | 6/6 (100%) | 6/6 (100%) | 6/6 (100%) | 6/6 (100%) |
| struct_code_and_xml | 6/6 (100%) | 6/6 (100%) | 6/6 (100%) | 6/6 (100%) |

### Detailed Metrics

| scenario | adapter | runs | success | parse_fail/run | exec_fail/run | avg turns | avg latency (s) | errors |
|---|---|---:|---:|---:|---:|---:|---:|---|
| struct_adversarial_extraction | chat | 6 | 100% | 0.00 | 0.00 | 1.00 | 1.4 |  |
| struct_adversarial_extraction | json | 6 | 100% | 0.00 | 0.00 | 1.00 | 1.9 |  |
| struct_adversarial_extraction | xml | 6 | 100% | 0.00 | 0.00 | 1.00 | 1.3 |  |
| struct_adversarial_extraction | dsml | 6 | 100% | 0.00 | 0.00 | 1.00 | 3.5 |  |
| struct_code_and_xml | chat | 6 | 100% | 0.00 | 0.00 | 1.00 | 1.2 |  |
| struct_code_and_xml | json | 6 | 100% | 0.00 | 0.00 | 1.00 | 1.8 |  |
| struct_code_and_xml | xml | 6 | 100% | 0.00 | 0.00 | 1.00 | 1.7 |  |
| struct_code_and_xml | dsml | 6 | 100% | 0.00 | 0.00 | 1.00 | 1.9 |  |

