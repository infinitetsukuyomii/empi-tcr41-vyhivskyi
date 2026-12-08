import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, accuracy_score, recall_score,
                             precision_score, f1_score, roc_curve, roc_auc_score)

df = pd.read_csv('data_metrics.csv')
print(df.head())

thresh = 0.5
df['predicted_RF'] = (df.model_RF >= 0.5).astype('int')
df['predicted_LR'] = (df.model_LR >= 0.5).astype('int')
print(df.head())

print("\nsklearn confusion_matrix (RF):\n",
      confusion_matrix(df.actual_label.values, df.predicted_RF.values))


def vyhivskyi_find_TP(y_true, y_pred):
    # counts the number of true positives (y_true = 1, y_pred = 1)
    return sum((y_true == 1) & (y_pred == 1))


def vyhivskyi_find_FN(y_true, y_pred):
    # counts the number of false negatives (y_true = 1, y_pred = 0)
    return sum((y_true == 1) & (y_pred == 0))


def vyhivskyi_find_FP(y_true, y_pred):
    # counts the number of false positives (y_true = 0, y_pred = 1)
    return sum((y_true == 0) & (y_pred == 1))


def vyhivskyi_find_TN(y_true, y_pred):
    # counts the number of true negatives (y_true = 0, y_pred = 0)
    return sum((y_true == 0) & (y_pred == 0))


print('\nTP:', vyhivskyi_find_TP(df.actual_label.values, df.predicted_RF.values))
print('FN:', vyhivskyi_find_FN(df.actual_label.values, df.predicted_RF.values))
print('FP:', vyhivskyi_find_FP(df.actual_label.values, df.predicted_RF.values))
print('TN:', vyhivskyi_find_TN(df.actual_label.values, df.predicted_RF.values))


def vyhivskyi_find_conf_matrix_values(y_true, y_pred):
    TP = vyhivskyi_find_TP(y_true, y_pred)
    FN = vyhivskyi_find_FN(y_true, y_pred)
    FP = vyhivskyi_find_FP(y_true, y_pred)
    TN = vyhivskyi_find_TN(y_true, y_pred)
    return TP, FN, FP, TN


def vyhivskyi_confusion_matrix(y_true, y_pred):
    TP, FN, FP, TN = vyhivskyi_find_conf_matrix_values(y_true, y_pred)
    return np.array([[TN, FP], [FN, TP]])


print("\nvyhivskyi_confusion_matrix (RF):\n",
      vyhivskyi_confusion_matrix(df.actual_label.values, df.predicted_RF.values))

assert np.array_equal(vyhivskyi_confusion_matrix(df.actual_label.values, df.predicted_RF.values),
                      confusion_matrix(df.actual_label.values, df.predicted_RF.values)), \
    'vyhivskyi_confusion_matrix() is not correct for RF'
assert np.array_equal(vyhivskyi_confusion_matrix(df.actual_label.values, df.predicted_LR.values),
                      confusion_matrix(df.actual_label.values, df.predicted_LR.values)), \
    'vyhivskyi_confusion_matrix() is not correct for LR'


def vyhivskyi_accuracy_score(y_true, y_pred):
    # calculates the fraction of samples
    TP, FN, FP, TN = vyhivskyi_find_conf_matrix_values(y_true, y_pred)
    return (TP + TN) / (TP + FN + FP + TN)


assert vyhivskyi_accuracy_score(df.actual_label.values, df.predicted_RF.values) == \
    accuracy_score(df.actual_label.values, df.predicted_RF.values), 'accuracy failed on RF'
assert vyhivskyi_accuracy_score(df.actual_label.values, df.predicted_LR.values) == \
    accuracy_score(df.actual_label.values, df.predicted_LR.values), 'accuracy failed on LR'
print('\nsklearn accuracy_score RF:', accuracy_score(df.actual_label.values, df.predicted_RF.values))
print('Accuracy RF: %.3f' % (vyhivskyi_accuracy_score(df.actual_label.values, df.predicted_RF.values)))
print('Accuracy LR: %.3f' % (vyhivskyi_accuracy_score(df.actual_label.values, df.predicted_LR.values)))


def vyhivskyi_recall_score(y_true, y_pred):
    # calculates the fraction of positive samples predicted correctly
    TP, FN, FP, TN = vyhivskyi_find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FN)


assert vyhivskyi_recall_score(df.actual_label.values, df.predicted_RF.values) == \
    recall_score(df.actual_label.values, df.predicted_RF.values), 'recall failed on RF'
assert vyhivskyi_recall_score(df.actual_label.values, df.predicted_LR.values) == \
    recall_score(df.actual_label.values, df.predicted_LR.values), 'recall failed on LR'
print('\nRecall RF: %.3f' % (vyhivskyi_recall_score(df.actual_label.values, df.predicted_RF.values)))
print('Recall LR: %.3f' % (vyhivskyi_recall_score(df.actual_label.values, df.predicted_LR.values)))


def vyhivskyi_precision_score(y_true, y_pred):
    # calculates the fraction of predicted positives samples that are actually positive
    TP, FN, FP, TN = vyhivskyi_find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FP)


assert vyhivskyi_precision_score(df.actual_label.values, df.predicted_RF.values) == \
    precision_score(df.actual_label.values, df.predicted_RF.values), 'precision failed on RF'
assert vyhivskyi_precision_score(df.actual_label.values, df.predicted_LR.values) == \
    precision_score(df.actual_label.values, df.predicted_LR.values), 'precision failed on LR'
print('\nPrecision RF: %.3f' % (vyhivskyi_precision_score(df.actual_label.values, df.predicted_RF.values)))
print('Precision LR: %.3f' % (vyhivskyi_precision_score(df.actual_label.values, df.predicted_LR.values)))


def vyhivskyi_f1_score(y_true, y_pred):
    # calculates the F1 score
    recall = vyhivskyi_recall_score(y_true, y_pred)
    precision = vyhivskyi_precision_score(y_true, y_pred)
    return 2 * (precision * recall) / (precision + recall)


assert np.isclose(vyhivskyi_f1_score(df.actual_label.values, df.predicted_RF.values),
                  f1_score(df.actual_label.values, df.predicted_RF.values)), 'f1 failed on RF'
assert np.isclose(vyhivskyi_f1_score(df.actual_label.values, df.predicted_LR.values),
                  f1_score(df.actual_label.values, df.predicted_LR.values)), 'f1 failed on LR'
print('\nF1 RF: %.3f' % (vyhivskyi_f1_score(df.actual_label.values, df.predicted_RF.values)))
print('F1 LR: %.3f' % (vyhivskyi_f1_score(df.actual_label.values, df.predicted_LR.values)))

print('\nscores with threshold = 0.5')
print('Accuracy RF: %.3f' % (vyhivskyi_accuracy_score(df.actual_label.values, df.predicted_RF.values)))
print('Recall RF: %.3f' % (vyhivskyi_recall_score(df.actual_label.values, df.predicted_RF.values)))
print('Precision RF: %.3f' % (vyhivskyi_precision_score(df.actual_label.values, df.predicted_RF.values)))
print('F1 RF: %.3f' % (vyhivskyi_f1_score(df.actual_label.values, df.predicted_RF.values)))
print('')
pred_025 = (df.model_RF >= 0.25).astype('int').values
print('scores with threshold = 0.25')
print('Accuracy RF: %.3f' % (vyhivskyi_accuracy_score(df.actual_label.values, pred_025)))
print('Recall RF: %.3f' % (vyhivskyi_recall_score(df.actual_label.values, pred_025)))
print('Precision RF: %.3f' % (vyhivskyi_precision_score(df.actual_label.values, pred_025)))
print('F1 RF: %.3f' % (vyhivskyi_f1_score(df.actual_label.values, pred_025)))

fpr_RF, tpr_RF, thresholds_RF = roc_curve(df.actual_label.values, df.model_RF.values)
fpr_LR, tpr_LR, thresholds_LR = roc_curve(df.actual_label.values, df.model_LR.values)

plt.figure()
plt.plot(fpr_RF, tpr_RF, 'r-', label='RF')
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR')
plt.plot([0, 1], [0, 1], 'k-', label='random')
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], 'g-', label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.savefig('fig_task5_roc.png', dpi=110, bbox_inches='tight')
plt.show()

auc_RF = roc_auc_score(df.actual_label.values, df.model_RF.values)
auc_LR = roc_auc_score(df.actual_label.values, df.model_LR.values)
print('\nAUC RF:%.3f' % auc_RF)
print('AUC LR:%.3f' % auc_LR)

plt.figure()
plt.plot(fpr_RF, tpr_RF, 'r-', label='RF AUC: %.3f' % auc_RF)
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR AUC: %.3f' % auc_LR)
plt.plot([0, 1], [0, 1], 'k-', label='random')
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], 'g-', label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.savefig('fig_task5_roc_auc.png', dpi=110, bbox_inches='tight')
plt.show()
