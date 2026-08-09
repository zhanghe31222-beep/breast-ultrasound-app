# 乳腺超声图像良恶性分类系统

这是可直接部署到 Streamlit Community Cloud 的版本。

## 文件
- `app.py`：网页主程序
- `best_breast_model.pkl`：训练好的分类模型
- `best_threshold.pkl`：最佳分类阈值
- `requirements.txt`：部署依赖

## 部署
1. 在 GitHub 新建一个仓库。
2. 将本文件夹内的 4 个核心文件全部上传到仓库根目录。
3. 打开 Streamlit Community Cloud，新建 App。
4. Repository 选择刚才的 GitHub 仓库。
5. Branch 选择 `main`。
6. Main file path 填 `app.py`。
7. 点击 Deploy。
8. 部署成功后复制 `https://xxxx.streamlit.app` 地址给别人即可。

## 重要说明
- 模型文件已经改为相对路径，因此不再依赖你电脑的 `D:` 盘。
- 实际上传模型是 `RandomForestClassifier`，网页中的模型名称已同步修正为 `Random Forest + SMOTE`。
- `scikit-learn` 固定为 1.7.2，以匹配该模型保存时的版本。
- 本系统仅用于科研、课程项目或展示，不用于临床诊断。
