# text-classification-calibration

中文新闻文本分类 —— 置信度校准实验。

## 实验目标

回答一个问题：**「模型说它有 90% 把握时，实际准确率真的是 90% 吗？」**

大多数分类模型只关注 Accuracy 和 F1，但忽略了对**预测概率质量**的评估。本项目引入置信度校准（Confidence Calibration）视角，通过 Expected Calibration Error (ECE) 和可靠性曲线（Reliability Diagram）量化模型的"可信度"，并使用 Isotonic Regression 进行概率校准。

## 方法

| 步骤 | 内容 |
|---|---|
| 特征提取 | TF-IDF（5000 维，unigram+bigram） |
| 分类器 | XGBoost（多分类，10 类） |
| 校准诊断 | 可靠性曲线 + Expected Calibration Error (ECE, 10 bins) |
| 校准方法 | Isotonic Regression（3-fold cross-validation） |

## 结果

| 指标 | 校准前 | 校准后 |
|---|---|---|
| Accuracy | 80.90% | — |
| Macro F1 | 81.00% | — |
| **ECE** | **0.156** | **0.141** |

> 模型在高置信区间的预测概率被系统性高估——当它说"90% 把握"时，实际准确率不到 80%。Isotonic Regression 将 ECE 改善了 9.3%。

![校准可视化](calibration_results.png)

## 运行

```bash
pip install xgboost scikit-learn matplotlib
python news_classification_calibration.py
```

纯 CPU，30 秒内完成。
