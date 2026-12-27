# 規則與把關的檢查

`scripts/check.sh` 一次跑完格式、型別和測試。

| 規則 | 由誰把關 |
|---|---|
| 程式格式、基本錯誤 | ruff |
| 型別 | pyright |
| 不認得的檔名、資料夾就停下來，不猜 | `test_data.py`：`test_unknown_filename_is_not_guessed`、`test_unsafe_or_unknown_entries_stop_the_run` |
| zip 先檢查路徑和大小，圖片不寫出原始檔 | `test_data.py`：`test_unsafe_or_unknown_entries_stop_the_run`、`test_oversized_file_is_refused_before_reading` |
| 同一張大照片只在一組 | `test_data.py`：`test_no_photo_is_in_two_parts` |
| 門檻只用驗證資料決定 | `test_evaluate.py` |
| 訓練時碰不到考試資料 | `test_pipeline.py`：`test_training_works_without_any_exam_file` |
| 誤差範圍以大照片為單位 | `test_metrics.py`：`test_bootstrap_resamples_photos_not_tiles` |
| 「有用／沒用」照設計文件判斷 | `test_metrics.py`：`test_verdict_follows_the_design` |
| 每家公司的程序只讀自己的資料 | `test_client.py`、`test_pipeline.py`：`test_each_company_*` |
| 聯邦用驗證 AP 選模型、依張數加權 | `test_pipeline.py`：`test_server_selects_*`、`test_merging_weights_*` |
| 大照片數要對得上資料集說明 | **沒有自動檢查**，第一次跑時人工看 |
| 假圖片的分數不寫成結果 | **沒有自動檢查**，靠審查 |
