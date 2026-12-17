from __future__ import annotations

import os.path

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, ShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, mean_absolute_error, accuracy_score, f1_score
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, integrated_brier_score, cumulative_dynamic_auc
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from catboost.core import CatBoostClassifier, CatBoostRegressor, Pool
from sksurv.ensemble import (
    RandomSurvivalForest,
    GradientBoostingSurvivalAnalysis,
    ComponentwiseGradientBoostingSurvivalAnalysis,
    ExtraSurvivalTrees
)
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis

from sksurv.kernels import clinical_kernel
from sksurv.svm import FastKernelSurvivalSVM

import torch
import torchtuples as tt
from pycox.datasets import metabric
from pycox.models import CoxPH
from pycox.evaluation import EvalSurv

########################################################################################################################
#   Helper functions
########################################################################################################################


def missing_values(data: pd.DataFrame) -> pd.DataFrame:
    total = data.isnull().sum()
    percent = (data.isnull().sum() / data.isnull().count() * 100)
    temp = pd.concat([total, percent], axis=1, keys=['Total', 'Percent%'])

    types = []
    for column in data.columns:
        types.append(str(data[column].dtype))
    temp['Type'] = types

    return temp.transpose()


def drop_missing_values(df: pd.DataFrame, percentage: float) -> pd.DataFrame:

    missing_df = missing_values(df) \
        .transpose() \
        .reset_index() \
        .rename(columns={'index': 'feature'}) \
        .sort_values(by='Percent%')

    cols_to_drop = missing_df[missing_df['Percent%'] >= percentage]['feature'].unique().tolist()
    return df.drop(columns=cols_to_drop)

# ########################################################################################################################
# #   Imputers
# ########################################################################################################################


# def KNN_imputer(df: pd.DataFrame, columns: List[str]):

#     # Takes as input a dataframe -> df and
#     # the columns from the specific dataframe that we want to impute using the KNN imputer
#     # **Numerical values imputation**

#     imputed_cols = KNNImputer().fit_transform(df[columns])

#     for i, col in enumerate(columns):
#         df[col] = imputed_cols[:, i]
#     return df


# def simple_imputer(df, columns):

#     # Takes as input a dataframe -> df and
#     # the columns from the specific dataframe that we want to impute using the Simple imputer
#     # **Numerical values imputation**

#     imputed_cols = SimpleImputer().fit_transform(df[columns])

#     for i, col in enumerate(columns):
#         df[col] = imputed_cols[:, i]
#     return df


# def iterative_imputer(df, columns):

#     # Takes as input a dataframe -> df and
#     # the columns from the specific dataframe that we want to impute using the Iterative imputer
#     # **Numerical values imputation**

#     imputed_cols = IterativeImputer().fit_transform(df[columns])

#     for i, col in enumerate(columns):
#         df[col] = imputed_cols[:, i]
#     return df

# ########################################################################################################################
# #   Splitting to train and test
# ########################################################################################################################


# def create_train_test_sets(df, target_columns):

#     train_x, test_x, train_y, test_y = train_test_split(
#                                         df.drop(target_columns, axis=1),
#                                         df[target_columns],
#                                         test_size=0.2,
#                                         stratify=df['EVENT'],
#                                         random_state=0
#                                     )

#     return train_x, test_x, train_y, test_y


# def create_train_test_folds(df, target_columns, n_splits=5):

#     return StratifiedKFold(n_splits=n_splits).split(df.drop(target_columns, axis=1), df['EVENT'])

# ########################################################################################################################
# #   Models
# ########################################################################################################################


# def CatBoost_classifier(df, target_columns, train_x, test_x, train_y, test_y):

#     cat_columns = df.drop(target_columns, axis=1).select_dtypes(object).columns.to_list()

#     _train_y = np.where(train_y[target_columns[0]] == str(True), 1, 0)
#     _test_y = np.where(test_y[target_columns[0]] == str(True), 1, 0)

#     classifier = CatBoostClassifier(iterations=500, cat_features=cat_columns, verbose=False)

#     model = classifier.fit(train_x, _train_y)

#     pred = model.predict(test_x)

#     return _train_y, _test_y, pred, model


# def CatBoost_regressor(df, target_columns, train_x, test_x, train_y, test_y):

#     cat_columns = df.drop(target_columns, axis=1).select_dtypes(object).columns.to_list()

#     _reg_train_y = train_y[target_columns[1]]
#     _reg_test_y = test_y[target_columns[1]]

#     regressor = CatBoostRegressor(iterations=500, cat_features=cat_columns, verbose=False)

#     reg_model = regressor.fit(train_x, _reg_train_y)

#     reg_pred = reg_model.predict(test_x)

#     return _reg_train_y, _reg_test_y, reg_pred, reg_model


# def ensemble_survival_model(train_x, test_x, train_y, test_y, model_name):

#     _train_y = train_y.copy()
#     _train_y['EVENT'] = np.where(_train_y['EVENT'] == 'True', True, False)
#     _train_y = np.array(
#         [(e, t) for e, t in zip(_train_y['EVENT'].to_list(), _train_y['TIME_IN_DAYS'].to_list())],
#         dtype=[('Event', 'bool'), ('Time', 'f4')]
#     )

#     _test_y = test_y.copy()
#     _test_y['EVENT'] = np.where(_test_y['EVENT'] == 'True', True, False)
#     _test_y = np.array(
#         [(e, t) for e, t in zip(_test_y['EVENT'].to_list(), _test_y['TIME_IN_DAYS'].to_list())],
#         dtype=[('Event', 'bool'), ('Time', 'f4')]
#     )

#     if model_name == "coxph":
#         model = CoxnetSurvivalAnalysis(l1_ratio=0.9, alpha_min_ratio=0.01, fit_baseline_model=True)
#     elif model_name == "rsf":
#         model = RandomSurvivalForest()
#     elif model_name == "gbsa":
#         model = GradientBoostingSurvivalAnalysis()
#     elif model_name == "xst":
#         model = ExtraSurvivalTrees()
#     elif model_name == "c-gbsa":
#         model = ComponentwiseGradientBoostingSurvivalAnalysis()
#     else:
#         raise ValueError(f"Unknown model name '{model_name}'.")

#     sa_model = model.fit(train_x, _train_y)
#     survival_funcs = sa_model.predict_survival_function(test_x)
#     hazard_funcs = sa_model.predict_cumulative_hazard_function(test_x)
#     risk_scores = model.predict(test_x)
#     shap_values_explainer_model = model.predict

#     # # Calculating SHAP values
#     # data = shap.kmeans(train_x, 20)
#     # explainer = shap.KernelExplainer(model.predict, data, feature_names=train_x.columns.to_list())
#     # shap_values = explainer.shap_values(test_x)
#     # print(f"{model_name} SHAP values")
#     # print(shap.summary_plot(shap_values, test_x))
#     # pd.DataFrame(shap_values, columns=test_x.columns.to_list()).to_csv(f"results/shap_values/{model_name}_feature_shap.csv")

#     return survival_funcs, hazard_funcs, risk_scores, sa_model, shap_values_explainer_model



# ########################################################################################################################
# #   Result Reports
# ########################################################################################################################


# def print_report(
#         y_event_true: List[np.ndarray],
#         y_time_true: List[np.ndarray],
#         y_event_predicted: List[np.ndarray],
#         y_time_predicted: List[np.ndarray],
#         y_event_train: List[np.ndarray] | None = None,
#         y_time_train: List[np.ndarray] | None = None,
#         risk_scores: List[np.ndarray] | None = None,
#         survival_curves: List[np.ndarray] | None = None,
#         hazard_curves: List[np.ndarray] | None = None,
#         time_range: List[np.ndarray] | None = None,
#         tested_model: str | None = None):

#     concat_event_true = np.concatenate(y_event_true)
#     concat_time_true = np.concatenate(y_time_true)
#     concat_event_predicted = np.concatenate(y_event_predicted)
#     concat_time_predicted = np.concatenate(y_time_predicted)

#     # Micro-averaged report across all splits
#     print("\n")
#     print("Micro-averaged classification report:")
#     print("-------------------------------------")
#     print(classification_report(concat_event_true, concat_event_predicted, zero_division=0))
#     ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(concat_event_true, concat_event_predicted)).plot()
#     plt.show()

#     # Micro-averaged MAE
#     sample_weights = np.where((concat_event_true == 0) & (concat_event_predicted == 0), 0, 1)
#     mae = mean_absolute_error(concat_time_true, concat_time_predicted, sample_weight=sample_weights)
#     print(f"Time mean absolute error: {mae:.3f}\n")

#     # Micro-averaged Sensitivity against prediction days
#     scores = [0]
#     days = [0, 90, 180, 270, 360, 540, 720, 900, 1080, 1260]
#     for d in days[1:]:
#         # print(d)
#         correct_pred = 0
#         correct_true = 0

#         for true_event, true_time, predicted_event, predicted_time in \
#                 zip(concat_event_true, concat_time_true, concat_event_predicted, concat_time_predicted):
#             if true_event != 0 and true_time <= d:
#                 correct_true += 1
#                 if predicted_event != 0 and predicted_time <= d:
#                     correct_pred += 1
#                     # print(true_event, true_time, predicted_event, predicted_time)
#         if correct_true == 0:
#             scores.append(0)
#         else:
#             scores.append(correct_pred / correct_true)
#         # print(correct_true, correct_pred, scores)
#         # print()
#         # print()
#         # print(sum(np.where((concat_event_true == 0) and (concat_time_true <= d), 0, 1)))

#     plt.plot(days, scores)
#     plt.xlabel("Days")
#     plt.ylabel("Sensitivity")
#     plt.title("Change in sensitivity as day tolerance increases")
#     plt.ylim(0, 1)
#     plt.show()
#     pd.DataFrame(days, scores).to_csv(f"results/{tested_model}_sensitivity_days.csv")

#     scores = [0]
#     days = [0, 90, 180, 270, 360, 540, 720, 900, 1080, 1260]
#     for d in days[1:]:
#         tp, fp, fn = 0, 0, 0

#         for true_event, true_time, predicted_event, predicted_time in \
#                 zip(concat_event_true, concat_time_true, concat_event_predicted, concat_time_predicted):

#             if true_event == 1 and true_time <= d:
#                 if predicted_event == 1 and predicted_time <= d:
#                     tp += 1
#                 elif predicted_event == 0:
#                     fn += 1
#             elif true_event == 1 and true_time > d or true_event == 0:
#                 if predicted_event == 1 and predicted_time <= d:
#                     fp += 1

#         if tp == 0 or tp + fp == 0 or tp + fn == 0:
#             scores.append(0)
#         else:
#             pr = tp / (tp + fp)
#             re = tp / (tp + fn)
#             f1 = (2 * pr * re) / (pr + re)
#             scores.append(f1)

#     plt.plot(days, scores)
#     plt.xlabel("Days")
#     plt.ylabel("F1-score")
#     plt.title("Change in F1-score as day tolerance increases")
#     plt.ylim(0, 1)
#     plt.show()
#     pd.DataFrame(days, scores).to_csv(f"results/{tested_model}_f1score_days.csv")

#     scores = []
#     for true_event, true_time, predicted_event, predicted_time in \
#             zip(concat_event_true, concat_time_true, concat_event_predicted, concat_time_predicted):

#         if true_event == 1 and predicted_event == 1:
#             time_diff = abs(true_time - predicted_time)
#             scores.append(time_diff)

#     plt.hist(scores, bins=[0, 180, 360, 540, 720, 900, 1080], rwidth=0.5)
#     plt.ylabel("Number of predictions")
#     plt.xlabel("Days")
#     plt.title("Time error in days")
#     plt.xticks([180, 360, 540, 720, 900, 1080])
#     plt.show()
#     pd.DataFrame(scores).to_csv(f"results/{tested_model}_time_diff_days.csv")

#     # # Micro-averaged Sensitivity against prediction days
#     # scores = [0]
#     # days = [0, 180, 360, 540, 720, 900, 1080]
#     # for d in days[1:]:
#     #     # print(d)
#     #     correct_pred = 0
#     #     correct_true = 0
#     #     for true_event, true_time, predicted_event, predicted_time in \
#     #             zip(concat_event_true, concat_time_true, concat_event_predicted, concat_time_predicted):
#     #         if true_event != 0 and true_time <= d:
#     #             correct_true += 1
#     #             if predicted_event != 0 and predicted_time <= d:
#     #                 correct_pred += 1
#     #                 # print(true_event, true_time, predicted_event, predicted_time)
#     #     if correct_true == 0:
#     #         scores.append(0)
#     #     else:
#     #         scores.append(correct_pred / correct_true)
#     #     # print(correct_true, correct_pred, scores)
#     #     # print()
#     #     # print()
#     #     # print(sum(np.where((concat_event_true == 0) and (concat_time_true <= d), 0, 1)))
#     #
#     # plt.plot(days, scores)
#     # plt.xlabel("Days")
#     # plt.ylabel("Sensitivity")
#     # plt.title("Change in sensitivity as day tolerance increases")
#     # plt.show()
#     # pd.DataFrame(days, scores).to_csv(f"results/{tested_model}_sensitivity_days.csv")

#     if risk_scores is not None:
#         print("C-Index Censored:")
#         print("-----------------")

#         c_index_sum = 0
#         for i, (fold_y_event_true, fold_y_time_true, fold_risk_scores) in \
#                 enumerate(zip(y_event_true, y_time_true, risk_scores)):

#             c_index, n_concordant, n_diconcordant, _, _ = concordance_index_censored(
#                 fold_y_event_true == 1, fold_y_time_true.tolist(), fold_risk_scores
#             )
#             c_index_sum += c_index

#             print(f"Fold {i}")
#             print(f"Concordance Index: {c_index:.3f}")
#             print(f"Number of concordant pairs: {n_concordant}")
#             print(f"Number of diconcordant pairs: {n_diconcordant}")

#         print(f"Macro-average Concordance Index: {c_index_sum / len(risk_scores):.3f}")
#         # pd.DataFrame("c-index", c_index_sum / len(risk_scores)).to_csv(f"results/{tested_model}/macro_averaged_c_index.csv")

#         if y_event_train is not None and y_time_train is not None:
#             print("\n")
#             print("C-Index IPCW:")
#             print("-------------")

#             c_index_ipcw_sum = 0
#             for i, (fold_y_event_true, fold_y_time_true, fold_y_event_train, fold_y_time_train, fold_risk_scores) in \
#                     enumerate(zip(y_event_true, y_time_true, y_event_train, y_time_train, risk_scores)):

#                 survival_train = np.array(
#                     [(e, t) for e, t in zip(fold_y_event_train.tolist(), fold_y_time_train.to_list())],
#                     dtype=[('Event', 'bool'), ('Time', 'f4')]
#                 )
#                 survival_test = np.array(
#                     [(e, t) for e, t in zip(fold_y_event_true.tolist(), fold_y_time_true.to_list())],
#                     dtype=[('Event', 'bool'), ('Time', 'f4')]
#                 )

#                 c_index_ipcw, n_concordant_ipcw, n_disconco_ipcw, _, _ = concordance_index_ipcw(
#                     survival_train,
#                     survival_test,
#                     fold_risk_scores
#                 )
#                 c_index_ipcw_sum += c_index_ipcw

#                 print(f"Fold {i}")
#                 print(f"IPCW Concordance Index: {c_index_ipcw:.3f}")
#                 print(f"Number of concordant pairs: {n_concordant_ipcw}")
#                 print(f"Number of diconcordant pairs: {n_disconco_ipcw}")

#             print(f"Macro-average ICPW Concordance Index: {c_index_ipcw_sum / len(risk_scores):.3f}")

#     if survival_curves is not None and time_range is not None:
#         print("\n")
#         print("Integrated Brier Scores:")
#         print("-------------")

#         brier_score_sum = 0
#         for i, (fold_y_event_true, fold_y_time_true, fold_y_event_train, fold_y_time_train, fold_survival_curves, time) in \
#                 enumerate(zip(y_event_true, y_time_true, y_event_train, y_time_train, survival_curves, time_range)):

#             survival_train = np.array(
#                 [(e, t) for e, t in zip(fold_y_event_train.tolist(), fold_y_time_train.to_list())],
#                 dtype=[('Event', 'bool'), ('Time', 'f4')]
#             )
#             survival_test = np.array(
#                 [(e, t) for e, t in zip(fold_y_event_true.tolist(), fold_y_time_true.to_list())],
#                 dtype=[('Event', 'bool'), ('Time', 'f4')]
#             )

#             score = integrated_brier_score(survival_train, survival_test, fold_survival_curves, time)
#             brier_score_sum += score
#             print(f"Fold {i}: {score}")

#         print(f"Macro-average Integrated Brier Score: {brier_score_sum / len(survival_curves):.3f}")

#     if hazard_curves is not None and time_range is not None:
#         print("\n")
#         print("Cumulative Dynamic AUC:")
#         print("-------------")

#         plt.figure(figsize=(15, 10))
#         for i, (fold_y_event_true, fold_y_time_true, fold_y_event_train, fold_y_time_train, fold_hazard_curves, time) in \
#                 enumerate(zip(y_event_true, y_time_true, y_event_train, y_time_train, hazard_curves, time_range)):

#             survival_train = np.array(
#                 [(e, t) for e, t in zip(fold_y_event_train.tolist(), fold_y_time_train.to_list())],
#                 dtype=[('Event', 'bool'), ('Time', 'f4')]
#             )
#             survival_test = np.array(
#                 [(e, t) for e, t in zip(fold_y_event_true.tolist(), fold_y_time_true.to_list())],
#                 dtype=[('Event', 'bool'), ('Time', 'f4')]
#             )

#             auc, mean_auc = cumulative_dynamic_auc(survival_train, survival_test, fold_hazard_curves, time)
#             plt.plot(time, auc, label=f"Fold {i}, Mean={mean_auc:.3f} Aprox Mean={np.nanmean(auc):.3f}")

#         plt.xlabel("Days from enrollment")
#         plt.ylabel("Time-dependent AUC")
#         plt.legend(loc="lower center")
#         plt.show()

# ########################################################################################################################
# #   Pipeline
# ########################################################################################################################


# def run_pipeline(df, target_columns, model_name, folds, columns_to_impute=None, threshold_range: list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]):

#     x = df.drop(target_columns, axis=1)
#     y = df[target_columns]

#     (y_event_true,
#      y_time_true,
#      y_event_train,
#      y_time_train,
#      y_event_prediction,
#      y_time_predictions,
#      risks,
#      survival_curves,
#      hazard_curves,
#      time_range) = [], [], [], [], [], [], [], [], [], []

#     list_shap_values = []
#     list_test_sets = []

#     for i, (train_indices, test_indices) in enumerate(folds):
#         print(f"Running fold {i} ...")

#         if columns_to_impute is not None:
#             x_train = KNN_imputer(x.iloc[train_indices, :], columns=columns_to_impute)
#             x_test = KNN_imputer(x.iloc[test_indices, :], columns=columns_to_impute)
#         else:
#             x_train = x.iloc[train_indices, :]
#             x_test = x.iloc[test_indices, :]

#         # list_test_sets.append(test_indices) # we append the test indices for the plot of the concatenated SHAP values
#         # columns = x_train.columns.to_list()

#         if model_name == "catboost":
#             _train_y, _test_y, predictions, cb_clf = (
#                 CatBoost_classifier(
#                     df, target_columns,
#                     x_train, x_test,
#                     y.iloc[train_indices, :],
#                     y.iloc[test_indices, :])
#             )

#             y_event_true.append(_test_y)
#             y_event_prediction.append(predictions)

#             _reg_train_y, _reg_test_y, reg_predictions, cb_reg = (
#                 CatBoost_regressor(
#                     df, target_columns,
#                     x_train, x_test,
#                     y.iloc[train_indices, :],
#                     y.iloc[test_indices, :])
#             )

#             y_time_true.append(_reg_test_y)
#             y_time_predictions.append(reg_predictions)

#             os.makedirs("results/catboost", exist_ok=True)
#             feature_importance = (
#                 pd.DataFrame({'features': x.columns.to_list(), 'importance': cb_clf.feature_importances_})
#                 .sort_values('importance', ascending=False)
#                 .reset_index(drop=True)
#             )

#             feature_importance.to_csv(f"results/catboost/fold_{i}_feature_importance.csv")

#             cat_features = x_test.select_dtypes(object).columns.to_list()
#             print(cat_features)

#             explainer_clf = shap.TreeExplainer(cb_clf)
#             shap_values_clf = explainer_clf.shap_values(Pool(x_test, _test_y, cat_features=cat_features))
#             list_shap_values.append(shap_values_clf)
#             list_test_sets.append(x_test)
#             print("Classifier SHAP values")
#             print(shap.summary_plot(shap_values_clf, x_test))
#             pd.DataFrame(shap_values_clf, columns=x.columns.to_list()).to_csv(f"results/shap_values/catboost_clf_fold_{i}_feature_shap.csv")
#             pd.DataFrame(shap_values_clf).to_csv(f"results/shap_values/catboost_clf_fold_{i}_shap_values.csv")
#             pd.DataFrame(x_test).to_csv(f"results/shap_values/catboost_clf_fold_{i}_x_test.csv")

#             explainer_reg = shap.TreeExplainer(cb_reg)
#             shap_values_reg = explainer_reg.shap_values(Pool(x_test, _reg_test_y, cat_features=cat_features))
#             list_shap_values.append(shap_values_reg)
#             list_test_sets.append(x_test)
#             print("Regressor SHAP values")
#             print(shap.summary_plot(shap_values_reg, x_test))
#             pd.DataFrame(shap_values_reg, columns=x.columns.to_list()).to_csv(f"results/shap_values/catboost_reg_fold_{i}_feature_shap.csv")
#             pd.DataFrame(shap_values_reg).to_csv(f"results/shap_values/catboost_reg_fold_{i}_shap_values.csv")
#             pd.DataFrame(x_test).to_csv(f"results/shap_values/catboost_reg_fold_{i}_x_test.csv")

#         elif model_name in ["coxph", "rsf", "gbsa", "xst", "c-gbsa"]:

#             # Determining classification threshold
#             mae_th = []
#             acc_th = []
#             f1_th = []
#             for threshold in threshold_range:
#                 survival_funcs_th, hazard_funcs_th, risk_scores_th, model, _ = ensemble_survival_model(
#                     x_train, x_train,
#                     y.iloc[train_indices, :],
#                     y.iloc[train_indices, :],
#                     model_name
#                 )
#                 # Translate to classification predictions
#                 predictions_th = []
#                 reg_predictions_th = []
#                 for j, f in enumerate(survival_funcs_th):
#                     survived = True
#                     for idx, n in enumerate(f(f.x)):
#                         if n < threshold:
#                             predictions_th.append(1)
#                             reg_predictions_th.append(f.x[idx])
#                             survived = False
#                             break
#                     if survived:
#                         predictions_th.append(0)
#                         reg_predictions_th.append(f.x[-1])

#                 sample_weights_th = np.where((np.where(y.iloc[train_indices, 0] == str(True), 1, 0) == 0) & (predictions_th == 0), 0, 1)
#                 mae_th.append(mean_absolute_error(y.iloc[train_indices, 1], reg_predictions_th, sample_weight=sample_weights_th))
#                 acc_th.append(accuracy_score(np.where(y.iloc[train_indices, 0] == str(True), 1, 0), predictions_th))
#                 f1_th.append(accuracy_score(np.where(y.iloc[train_indices, 0] == str(True), 1, 0), predictions_th))

#             best_threshold_mae = threshold_range[mae_th.index(min(mae_th))]
#             best_threshold_acc = threshold_range[acc_th.index(max(acc_th))]
#             best_threshold = (best_threshold_mae + best_threshold_acc)/2
#             print(best_threshold)

#             survival_funcs, hazard_funcs, risk_scores, m, shap_exp = ensemble_survival_model(
#                 x_train, x_test,
#                 y.iloc[train_indices, :],
#                 y.iloc[test_indices, :],
#                 model_name
#             )

#             time = np.arange(
#                 max(y.iloc[test_indices, 1].min(), min(survival_funcs[0].x)),
#                 min(y.iloc[test_indices, 1].max(), max(survival_funcs[0].x))
#             ).tolist()


#             # Translate to classification predictions
#             predictions = []
#             reg_predictions = []
#             for j, f in enumerate(survival_funcs):
#                 survived = True
#                 for idx, n in enumerate(f(f.x)):
#                     if n < best_threshold:
#                         predictions.append(1)
#                         reg_predictions.append(f.x[idx])
#                         survived = False
#                         break
#                 if survived:
#                     predictions.append(0)
#                     reg_predictions.append(f.x[-1])
#             # For visualization of predictions
#                 if y.iloc[j, 0] == str(True):
#                     plt.step(f.x, f(f.x), c='crimson')
#                     plt.axvline(x=y.iloc[j, 1], c='lightblue', linestyle=":")
#                 else:
#                     plt.step(f.x, f(f.x), c='teal')
#             plt.ylabel("Survival probability")
#             plt.xlabel("Time in days")
#             plt.grid(True)
#             plt.show()

#             y_event_true.append(np.where(y.iloc[test_indices, 0] == str(True), 1, 0))
#             y_event_prediction.append(predictions)
#             y_event_train.append(np.where(y.iloc[train_indices, 0] == str(True), 1, 0))
#             y_time_true.append(y.iloc[test_indices, 1])
#             y_time_predictions.append(reg_predictions)
#             y_time_train.append(y.iloc[train_indices, 1])

#             risks.append(risk_scores)
#             survival_curves.append(np.asarray([[f(t) for t in time] for f in survival_funcs]))
#             hazard_curves.append(np.asarray([[f(t) for t in time] for f in hazard_funcs]))
#             time_range.append(time)

#             # Calculating SHAP values
#             data = shap.kmeans(x_train, 20)
#             explainer = shap.KernelExplainer(shap_exp, data, feature_names=x_train.columns.to_list())
#             shap_values = explainer.shap_values(x_test)
#             list_shap_values.append(shap_values)
#             list_test_sets.append(x_test)
#             print(f"{model_name} SHAP values")
#             print(shap.summary_plot(shap_values, x_test))
#             pd.DataFrame(shap_values, columns=x_test.columns.to_list()).to_csv(f"results/shap_values/{model_name}_fold_{i}_feature_shap.csv")
#             pd.DataFrame(shap_values).to_csv(f"results/shap_values/{model_name}_fold_{i}_shap_values.csv")
#             pd.DataFrame(x_test).to_csv(f"results/shap_values/{model_name}_fold_{i}_x_test.csv")
#         else:
#             raise ValueError(f"Unknown model name '{model_name}'.")

#     print_report(
#         y_event_true,
#         y_time_true,
#         y_event_prediction,
#         y_time_predictions,
#         y_event_train if y_event_train else None,
#         y_time_train if y_time_train else None,
#         risks if risks else None,
#         survival_curves if survival_curves else None,
#         hazard_curves if hazard_curves else None,
#         time_range if time_range else None,
#         model_name if model_name else None
#     )


########################################################################################################################
#   Updated code
########################################################################################################################


import os
import warnings
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_absolute_error,
    accuracy_score,
    f1_score,
)
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.ensemble import (
    RandomSurvivalForest,
    GradientBoostingSurvivalAnalysis,
    ExtraSurvivalTrees,
    ComponentwiseGradientBoostingSurvivalAnalysis,
)
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    integrated_brier_score,
)
from scipy.stats import wilcoxon

MODELS_NEEDING_ENCODING = ["coxph", "rsf", "gbsa", "xst", "c-gbsa"]
THRESHOLD_RANGE = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DAYS = [0, 90, 180, 270, 360, 540, 720, 900, 1080, 1260]

def impute_fold(x_train, x_test, columns_to_impute, n_neighbors=5):
    cols = [c for c in columns_to_impute if c in x_train.columns]
    if not cols:
        return x_train.copy(), x_test.copy()
    imputer = KNNImputer(n_neighbors=n_neighbors)
    x_train = x_train.copy()
    x_test = x_test.copy()
    train_cols = x_train.columns.tolist()
    test_cols = x_test.columns.tolist()
    x_train[cols] = imputer.fit_transform(x_train[cols])
    x_test[cols] = imputer.transform(x_test[cols])
    x_train = pd.DataFrame(x_train.values, columns=train_cols)
    x_test = pd.DataFrame(x_test.values, columns=test_cols)
    return x_train, x_test


def encode_categoricals(x_train, x_test, categorical_cols):
    cat_cols = [c for c in categorical_cols if c in x_train.columns]
    if not cat_cols:
        return x_train.copy(), x_test.copy()
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_train = x_train.copy()
    x_test = x_test.copy()
    train_cols = x_train.columns.tolist()
    test_cols = x_test.columns.tolist()
    x_train[cat_cols] = enc.fit_transform(x_train[cat_cols].astype(str))
    x_test[cat_cols] = enc.transform(x_test[cat_cols].astype(str))
    x_train = pd.DataFrame(x_train.values, columns=train_cols)
    x_test = pd.DataFrame(x_test.values, columns=test_cols)
    return x_train, x_test


def make_survival_array(event_series, time_series):
    events = np.where(
        event_series.astype(str).str.strip() == "True", True, False
    )
    times = time_series.astype(float).values
    return np.array(
        [(e, t) for e, t in zip(events, times)],
        dtype=[("Event", "bool"), ("Time", "f4")]
    )


def get_time_range(survival_funcs, y_time_test):
    all_times = np.concatenate([f.x for f in survival_funcs])
    t_min = max(float(y_time_test.min()), float(all_times.min()))
    t_max = min(float(y_time_test.max()), float(all_times.max()))
    return np.linspace(t_min, t_max, 100)

def build_model(model_name):
    if model_name == "coxph":
        return make_pipeline(
            StandardScaler(with_mean=False),
            CoxnetSurvivalAnalysis(
                l1_ratio=0.9,
                alpha_min_ratio=0.01,
                fit_baseline_model=True,
                normalize=False,
            )
        )
    elif model_name == "rsf":
        return RandomSurvivalForest(n_estimators=100, random_state=42)
    elif model_name == "gbsa":
        return GradientBoostingSurvivalAnalysis(n_estimators=100, random_state=42)
    elif model_name == "xst":
        return ExtraSurvivalTrees(n_estimators=100, random_state=42)
    elif model_name == "c-gbsa":
        return ComponentwiseGradientBoostingSurvivalAnalysis(n_estimators=100)
    else:
        raise ValueError("Unknown model name: " + str(model_name))


def fit_predict(model, x_train, x_test, surv_train):
    model.fit(x_train, surv_train)
    survival_funcs = model.predict_survival_function(x_test)
    hazard_funcs = model.predict_cumulative_hazard_function(x_test)
    risk_scores = model.predict(x_test)
    return survival_funcs, hazard_funcs, risk_scores


def apply_threshold(survival_funcs, threshold):
    preds_event, preds_time = [], []
    for f in survival_funcs:
        survived = True
        for idx, val in enumerate(f(f.x)):
            if val < threshold:
                preds_event.append(1)
                preds_time.append(float(f.x[idx]))
                survived = False
                break
        if survived:
            preds_event.append(0)
            preds_time.append(float(f.x[-1]))
    return np.array(preds_event), np.array(preds_time)


def find_best_threshold(survival_funcs, y_train, threshold_range):
    event_train = np.where(
        y_train["EVENT"].astype(str).str.strip() == "True", 1, 0
    )
    time_train = y_train["TIME_IN_DAYS"].astype(float).values
    mae_list, acc_list = [], []
    for threshold in threshold_range:
        ep, tp = apply_threshold(survival_funcs, threshold)
        sw = np.where((event_train == 0) & (ep == 0), 0, 1)
        mae_list.append(mean_absolute_error(time_train, tp, sample_weight=sw))
        acc_list.append(accuracy_score(event_train, ep))
    best_mae = threshold_range[mae_list.index(min(mae_list))]
    best_acc = threshold_range[acc_list.index(max(acc_list))]
    return (best_mae + best_acc) / 2

def compute_sensitivity_curve(event_true, time_true, event_pred, time_pred, days):
    scores = [0]
    for d in days[1:]:
        correct_true, correct_pred = 0, 0
        for te, tt, pe, pt in zip(event_true, time_true, event_pred, time_pred):
            if te != 0 and tt <= d:
                correct_true += 1
                if pe != 0 and pt <= d:
                    correct_pred += 1
        scores.append(correct_pred / correct_true if correct_true > 0 else 0)
    return np.array(scores)


def compute_f1_curve(event_true, time_true, event_pred, time_pred, days):
    scores = [0]
    for d in days[1:]:
        tp, fp, fn = 0, 0, 0
        for te, tt, pe, pt in zip(event_true, time_true, event_pred, time_pred):
            if te == 1 and tt <= d:
                if pe == 1 and pt <= d:
                    tp += 1
                else:
                    fn += 1
            elif te == 0 or tt > d:
                if pe == 1 and pt <= d:
                    fp += 1
        if tp == 0 or (tp + fp) == 0 or (tp + fn) == 0:
            scores.append(0)
        else:
            pr = tp / (tp + fp)
            re = tp / (tp + fn)
            scores.append((2 * pr * re) / (pr + re))
    return np.array(scores)


def bootstrap_curves(event_true, time_true, event_pred, time_pred,
                     days, n_bootstrap=1000, ci=0.95):
    n = len(event_true)
    rng = np.random.default_rng(42)
    boot_sens, boot_f1 = [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_sens.append(compute_sensitivity_curve(
            event_true[idx], time_true[idx], event_pred[idx], time_pred[idx], days
        ))
        boot_f1.append(compute_f1_curve(
            event_true[idx], time_true[idx], event_pred[idx], time_pred[idx], days
        ))
    boot_sens = np.array(boot_sens)
    boot_f1 = np.array(boot_f1)
    alpha = (1 - ci) / 2
    return (
        np.quantile(boot_sens, alpha, axis=0),
        np.quantile(boot_sens, 1 - alpha, axis=0),
        np.quantile(boot_f1, alpha, axis=0),
        np.quantile(boot_f1, 1 - alpha, axis=0),
    )

def compute_fold_metrics(event_true, time_true, event_pred, time_pred,
                         risk_scores, surv_train, surv_test,
                         surv_matrix, time_points):
    metrics = {}
    sw = np.where((event_true == 0) & (event_pred == 0), 0, 1)
    metrics["mae"] = round(float(mean_absolute_error(time_true, time_pred, sample_weight=sw)), 3)
    metrics["accuracy"] = round(float(accuracy_score(event_true, event_pred)), 3)
    metrics["f1"] = round(float(f1_score(event_true, event_pred, zero_division=0)), 3)
    try:
        ci_val, n_con, n_dis, _, _ = concordance_index_censored(
            event_true == 1, time_true, risk_scores
        )
        metrics["c_index"] = round(float(ci_val), 3)
    except Exception:
        metrics["c_index"] = np.nan
    try:
        ci_ipcw, _, _, _, _ = concordance_index_ipcw(surv_train, surv_test, risk_scores)
        metrics["c_index_ipcw"] = round(float(ci_ipcw), 3)
    except Exception:
        metrics["c_index_ipcw"] = np.nan
    try:
        ibs = integrated_brier_score(surv_train, surv_test, surv_matrix, time_points)
        metrics["ibs"] = round(float(ibs), 3)
    except Exception:
        metrics["ibs"] = np.nan
    return metrics


def bootstrap_metrics(event_true, time_true, event_pred, time_pred,
                      risk_scores, surv_train, surv_test,
                      surv_matrix, time_points, n_bootstrap=1000, ci=0.95):
    n = len(event_true)
    rng = np.random.default_rng(42)
    boot_ci, boot_ibs, boot_mae = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        et, tt = event_true[idx], time_true[idx]
        ep, tp = event_pred[idx], time_pred[idx]
        rs = risk_scores[idx]
        sc = surv_matrix[idx]
        st = surv_test[idx]
        try:
            v, _, _, _, _ = concordance_index_censored(et == 1, tt, rs)
            boot_ci.append(float(v))
        except Exception:
            pass
        try:
            boot_ibs.append(float(integrated_brier_score(surv_train, st, sc, time_points)))
        except Exception:
            pass
        try:
            sw = np.where((et == 0) & (ep == 0), 0, 1)
            boot_mae.append(float(mean_absolute_error(tt, tp, sample_weight=sw)))
        except Exception:
            pass
    alpha = (1 - ci) / 2
    def bounds(vals):
        if not vals:
            return np.nan, np.nan
        return round(float(np.quantile(vals, alpha)), 3), round(float(np.quantile(vals, 1 - alpha)), 3)
    lo_ci, hi_ci = bounds(boot_ci)
    lo_ibs, hi_ibs = bounds(boot_ibs)
    lo_mae, hi_mae = bounds(boot_mae)
    return {
        "c_index_lo": lo_ci, "c_index_hi": hi_ci,
        "ibs_lo": lo_ibs, "ibs_hi": hi_ibs,
        "mae_lo": lo_mae, "mae_hi": hi_mae,
        "n_bootstrap": n_bootstrap, "ci_level": ci,
    }

from catboost import CatBoostClassifier, CatBoostRegressor, Pool


def fit_predict_catboost(x_train, x_test, y_train, y_test, categorical_cols):
    cat_cols = [c for c in categorical_cols if c in x_train.columns]

    event_train = np.where(
        y_train["EVENT"].astype(str).str.strip() == "True", 1, 0
    )
    event_test = np.where(
        y_test["EVENT"].astype(str).str.strip() == "True", 1, 0
    )
    time_train = y_train["TIME_IN_DAYS"].astype(float).values
    time_test = y_test["TIME_IN_DAYS"].astype(float).values

    clf = CatBoostClassifier(iterations=500, cat_features=cat_cols, verbose=False)
    clf.fit(x_train, event_train)
    event_pred = clf.predict(x_test).astype(int)
    event_prob = clf.predict_proba(x_test)[:, 1]

    reg = CatBoostRegressor(iterations=500, cat_features=cat_cols, verbose=False)
    reg.fit(x_train, time_train)
    time_pred = reg.predict(x_test)

    return (
        event_test, event_pred, event_prob,
        time_test, time_pred,
        event_train, time_train,
        clf, reg
    )


def compute_catboost_fold_metrics(
    event_true, time_true, event_pred, time_pred, event_prob):
    metrics = {}
    sw = np.where((event_true == 0) & (event_pred == 0), 0, 1)
    metrics["mae"] = round(float(mean_absolute_error(time_true, time_pred, sample_weight=sw)), 3)
    metrics["accuracy"] = round(float(accuracy_score(event_true, event_pred)), 3)
    metrics["f1"] = round(float(f1_score(event_true, event_pred, zero_division=0)), 3)
    try:
        ci_val, n_con, n_dis, _, _ = concordance_index_censored(
            event_true == 1, time_true, event_prob
        )
        metrics["c_index"] = round(float(ci_val), 3)
    except Exception:
        metrics["c_index"] = np.nan
    metrics["c_index_ipcw"] = np.nan
    metrics["ibs"] = np.nan
    return metrics

def bootstrap_catboost(event_true, time_true, event_pred, time_pred,
                       event_prob, n_bootstrap=1000, ci=0.95):
    n = len(event_true)
    rng = np.random.default_rng(42)
    boot_ci, boot_mae = [], []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        et = event_true[idx]
        tt = time_true[idx]
        ep = event_pred[idx]
        tp = time_pred[idx]
        prob = event_prob[idx]
        try:
            v, _, _, _, _ = concordance_index_censored(et == 1, tt, prob)
            boot_ci.append(float(v))
        except Exception:
            pass
        try:
            sw = np.where((et == 0) & (ep == 0), 0, 1)
            boot_mae.append(float(mean_absolute_error(tt, tp, sample_weight=sw)))
        except Exception:
            pass

    alpha = (1 - ci) / 2
    
def bounds(vals):
    if not vals:
        return np.nan, np.nan
    return round(float(np.quantile(vals, alpha)), 3), round(float(np.quantile(vals, 1 - alpha)), 3)

    lo_ci, hi_ci = bounds(boot_ci)
    lo_mae, hi_mae = bounds(boot_mae)
    return {
        "c_index_lo": lo_ci, "c_index_hi": hi_ci,
        "ibs_lo": np.nan, "ibs_hi": np.nan,
        "mae_lo": lo_mae, "mae_hi": hi_mae,
        "n_bootstrap": n_bootstrap, "ci_level": ci,
    }

def print_report(
    y_event_true, y_time_true, y_event_pred, y_time_pred,
    y_event_train, y_time_train, risks,
    surv_curves_all, time_range_all,
    surv_train_all, surv_test_all,
    fold_metrics_df, fold_bootstrap_df,
    model_name, n_bootstrap=1000
):
    et = np.concatenate(y_event_true)
    tt = np.concatenate(y_time_true)
    ep = np.concatenate(y_event_pred)
    tp = np.concatenate(y_time_pred)

    print("=" * 60)
    print("RESULTS - " + str(model_name))
    print("=" * 60)

    print("")
    print("Per-fold metrics:")
    print(fold_metrics_df.to_string(index=False))

    print("")
    print("Macro-average across folds:")
    for metric in ["c_index", "c_index_ipcw", "ibs", "mae", "accuracy", "f1"]:
        if metric in fold_metrics_df.columns:
            vals = fold_metrics_df[metric].dropna()
            if len(vals) > 0:
                print("  " + metric + " : " + str(round(vals.mean(), 3)) + " +/- " + str(round(vals.std(), 3)))

    print("")
    print("Bootstrap 95% CI (mean across folds):")
    for metric in ["c_index", "ibs", "mae"]:
        lo_col = metric + "_lo"
        hi_col = metric + "_hi"
        if lo_col in fold_bootstrap_df.columns:
            lo = fold_bootstrap_df[lo_col].dropna()
            hi = fold_bootstrap_df[hi_col].dropna()
            if len(lo) > 0:
                print("  " + metric + " : [" + str(round(lo.mean(), 3)) + ", " + str(round(hi.mean(), 3)) + "]")

    print("")
    print("Micro-averaged classification report:")
    print(classification_report(et, ep, zero_division=0))
    ConfusionMatrixDisplay(confusion_matrix(et, ep)).plot()
    plt.title(model_name + " - Confusion matrix")
    plt.tight_layout()
    plt.savefig("results/" + model_name + "/confusion_matrix.png", dpi=150)
    plt.show()

    sw = np.where((et == 0) & (ep == 0), 0, 1)
    print("Micro-averaged MAE: " + str(round(float(mean_absolute_error(tt, tp, sample_weight=sw)), 3)))

    # Time diff histogram
    diffs = [abs(tt_i - tp_i) for te, tt_i, pe, tp_i in zip(et, tt, ep, tp) if te == 1 and pe == 1]
    if diffs:
        plt.hist(diffs, bins=[0, 180, 360, 540, 720, 900, 1080], rwidth=0.5)
        plt.ylabel("Number of predictions")
        plt.xlabel("Days")
        plt.title(model_name + " - Time error in days")
        plt.xticks([180, 360, 540, 720, 900, 1080])
        plt.tight_layout()
        plt.savefig("results/" + model_name + "/time_error_hist.png", dpi=150)
        plt.show()
        pd.DataFrame({"time_diff_days": diffs}).to_csv(
            "results/" + model_name + "/time_diff_days.csv", index=False
        )
        
# Sensitivity and F1 curves with bootstrap CI
    print("")
    print("Computing bootstrap CIs for sensitivity and F1 curves (" + str(n_bootstrap) + " iterations)...")
    sens = compute_sensitivity_curve(et, tt, ep, tp, DAYS)
    f1_curve = compute_f1_curve(et, tt, ep, tp, DAYS)
    sens_lo, sens_hi, f1_lo, f1_hi = bootstrap_curves(
        et, tt, ep, tp, DAYS, n_bootstrap=n_bootstrap
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(DAYS, sens, color="#1D9E75", linewidth=2, label="Sensitivity")
    ax.fill_between(DAYS, sens_lo, sens_hi, alpha=0.25, color="#1D9E75", label="95% CI")
    ax.set_xlabel("Day tolerance")
    ax.set_ylabel("Sensitivity")
    ax.set_title(model_name + " - Sensitivity with 95% bootstrap CI")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/" + model_name + "/sensitivity_ci.png", dpi=150)
    plt.show()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(DAYS, f1_curve, color="#378ADD", linewidth=2, label="F1-score")
    ax.fill_between(DAYS, f1_lo, f1_hi, alpha=0.25, color="#378ADD", label="95% CI")
    ax.set_xlabel("Day tolerance")
    ax.set_ylabel("F1-score")
    ax.set_title(model_name + " - F1-score with 95% bootstrap CI")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/" + model_name + "/f1_ci.png", dpi=150)
    plt.show()

    pd.DataFrame({
        "days": DAYS,
        "sensitivity": sens, "sensitivity_lo": sens_lo, "sensitivity_hi": sens_hi,
        "f1": f1_curve, "f1_lo": f1_lo, "f1_hi": f1_hi,
    }).to_csv("results/" + model_name + "/curves_with_ci.csv", index=False)
    
def run_pipeline(
    df,
    target_columns,
    model_name,
    folds,
    categorical_cols=None,
    columns_to_impute=None,
    n_bootstrap=1000,
    threshold_range=None,
    save_shap=True,
):
    if threshold_range is None:
        threshold_range = THRESHOLD_RANGE
    if categorical_cols is None:
        categorical_cols = []

    x = df.drop(target_columns, axis=1)
    y = df[target_columns]

    os.makedirs("results/shap_values", exist_ok=True)
    os.makedirs("results/" + model_name, exist_ok=True)

    fold_metrics_list = []
    fold_bootstrap_list = []

    y_event_true, y_time_true = [], []
    y_event_train, y_time_train = [], []
    y_event_pred, y_time_pred = [], []
    risks, surv_curves_all, time_range_all = [], [], []
    surv_train_all, surv_test_all = [], []
    list_shap_values, list_test_sets = [], []

    for i, (train_idx, test_idx) in enumerate(folds):
        print("Running fold " + str(i) + " ...")

        x_train = x.iloc[train_idx].copy()
        x_test = x.iloc[test_idx].copy()
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        if columns_to_impute is not None:
            x_train, x_test = impute_fold(x_train, x_test, columns_to_impute)

        if model_name in MODELS_NEEDING_ENCODING:
            x_train, x_test = encode_categoricals(x_train, x_test, categorical_cols)

        surv_train = make_survival_array(y_train["EVENT"], y_train["TIME_IN_DAYS"])
        surv_test = make_survival_array(y_test["EVENT"], y_test["TIME_IN_DAYS"])

        # Tune threshold on training data only
        model_th = build_model(model_name)
        surv_funcs_train, _, _ = fit_predict(model_th, x_train, x_train, surv_train)
        best_threshold = find_best_threshold(surv_funcs_train, y_train, threshold_range)
        print("  Best threshold: " + str(round(best_threshold, 3)))

        # Fit on train predict on test
        model = build_model(model_name)
        surv_funcs, hazard_funcs, risk_scores = fit_predict(model, x_train, x_test, surv_train)

        time_points = get_time_range(surv_funcs, y_test["TIME_IN_DAYS"].astype(float))
        surv_matrix = np.array([[f(t) for t in time_points] for f in surv_funcs])

        event_pred, time_pred = apply_threshold(surv_funcs, best_threshold)
        event_true = np.where(
            y_test["EVENT"].astype(str).str.strip() == "True", 1, 0
        )
        time_true = y_test["TIME_IN_DAYS"].astype(float).values
        event_true_train = np.where(
            y_train["EVENT"].astype(str).str.strip() == "True", 1, 0
        )
        time_true_train = y_train["TIME_IN_DAYS"].astype(float).values
        
        fold_m = compute_fold_metrics(
            event_true, time_true, event_pred, time_pred,
            risk_scores, surv_train, surv_test, surv_matrix, time_points
        )
        fold_m["fold"] = i
        fold_m["threshold"] = round(best_threshold, 3)
        fold_metrics_list.append(fold_m)

        boot_m = bootstrap_metrics(
            event_true, time_true, event_pred, time_pred,
            risk_scores, surv_train, surv_test, surv_matrix, time_points,
            n_bootstrap=n_bootstrap
        )
        boot_m["fold"] = i
        fold_bootstrap_list.append(boot_m)

        y_event_true.append(event_true)
        y_time_true.append(time_true)
        y_event_train.append(event_true_train)
        y_time_train.append(time_true_train)
        y_event_pred.append(event_pred)
        y_time_pred.append(time_pred)
        risks.append(risk_scores)
        surv_curves_all.append(surv_matrix)
        time_range_all.append(time_points)
        surv_train_all.append(surv_train)
        surv_test_all.append(surv_test)

        if save_shap:
            try:
                data = shap.kmeans(x_train, min(20, len(x_train)))
                explainer = shap.KernelExplainer(
                    model.predict, data,
                    feature_names=x_train.columns.tolist()
                )
                shap_vals = explainer.shap_values(x_test)
                list_shap_values.append(shap_vals)
                list_test_sets.append(x_test)
                pd.DataFrame(shap_vals, columns=x_test.columns.tolist()).to_csv(
                    "results/shap_values/" + model_name + "_fold_" + str(i) + "_feature_shap.csv"
                )
                pd.DataFrame(x_test).to_csv(
                    "results/shap_values/" + model_name + "_fold_" + str(i) + "_x_test.csv"
                )
            except Exception as e:
                print("SHAP failed fold " + str(i) + ": " + str(e))

        for j, f in enumerate(surv_funcs):
            color = "crimson" if y_test.iloc[j]["EVENT"] == str(True) else "teal"
            plt.step(f.x, f(f.x), c=color, alpha=0.5)
            if y_test.iloc[j]["EVENT"] == str(True):
                plt.axvline(x=float(y_test.iloc[j]["TIME_IN_DAYS"]), c="lightblue", linestyle=":")
        plt.ylabel("Survival probability")
        plt.xlabel("Time in days")
        plt.title(model_name + " - Fold " + str(i))
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("results/" + model_name + "/fold_" + str(i) + "_curves.png", dpi=150)
        plt.show()

    fold_metrics_df = pd.DataFrame(fold_metrics_list)
    fold_bootstrap_df = pd.DataFrame(fold_bootstrap_list)
    fold_metrics_df.to_csv("results/" + model_name + "/fold_metrics.csv", index=False)
    fold_bootstrap_df.to_csv("results/" + model_name + "/fold_bootstrap_ci.csv", index=False)

    print_report(
        y_event_true, y_time_true, y_event_pred, y_time_pred,
        y_event_train, y_time_train, risks,
        surv_curves_all, time_range_all,
        surv_train_all, surv_test_all,
        fold_metrics_df, fold_bootstrap_df, model_name,
        n_bootstrap=n_bootstrap
    )

    return fold_metrics_df, fold_bootstrap_df, list_shap_values, list_test_sets


def run_catboost_pipeline(
    df,
    target_columns,
    folds,
    categorical_cols=None,
    columns_to_impute=None,
    n_bootstrap=1000,
):
    if categorical_cols is None:
        categorical_cols = []

    x = df.drop(target_columns, axis=1)
    y = df[target_columns]
    model_name = "catboost"

    os.makedirs("results/shap_values", exist_ok=True)
    os.makedirs("results/" + model_name, exist_ok=True)

    fold_metrics_list = []
    fold_bootstrap_list = []

    y_event_true, y_time_true = [], []
    y_event_train, y_time_train = [], []
    y_event_pred, y_time_pred = [], []
    y_event_prob = []
    list_shap_values, list_test_sets = [], []

    for i, (train_idx, test_idx) in enumerate(folds):
        print("Running fold " + str(i) + " ...")

        x_train = x.iloc[train_idx].copy()
        x_test = x.iloc[test_idx].copy()
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Impute inside fold - fit on train only
        if columns_to_impute is not None:
            x_train, x_test = impute_fold(x_train, x_test, columns_to_impute)

        # CatBoost handles categoricals natively - no OrdinalEncoder needed
        cat_cols = [c for c in categorical_cols if c in x_train.columns]
        for col in cat_cols:
            x_train[col] = x_train[col].astype(str)
            x_test[col] = x_test[col].astype(str)

        (event_test, event_pred, event_prob,
         time_test, time_pred,
         event_train, time_train,
         clf, reg) = fit_predict_catboost(
            x_train, x_test, y_train, y_test, categorical_cols
        )

        fold_m = compute_catboost_fold_metrics(
            event_test, time_test, event_pred, time_pred, event_prob
        )
        fold_m["fold"] = i
        fold_metrics_list.append(fold_m)

        boot_m = bootstrap_catboost(
            event_test, time_test, event_pred, time_pred, event_prob,
            n_bootstrap=n_bootstrap
        )
        boot_m["fold"] = i
        fold_bootstrap_list.append(boot_m)

        y_event_true.append(event_test)
        y_time_true.append(time_test)
        y_event_train.append(event_train)
        y_time_train.append(time_train)
        y_event_pred.append(event_pred)
        y_time_pred.append(time_pred)
        y_event_prob.append(event_prob)
        
    # SHAP - CatBoost uses TreeExplainer directly
        try:
            pool_test = Pool(x_test, event_test, cat_features=cat_cols)
            explainer_clf = shap.TreeExplainer(clf)
            shap_clf = explainer_clf.shap_values(pool_test)
            list_shap_values.append(shap_clf)
            list_test_sets.append(x_test)
            pd.DataFrame(shap_clf, columns=x_test.columns.tolist()).to_csv(
                "results/shap_values/catboost_clf_fold_" + str(i) + "_feature_shap.csv"
            )
            pd.DataFrame(x_test).to_csv(
                "results/shap_values/catboost_clf_fold_" + str(i) + "_x_test.csv"
            )
            print("Classifier SHAP - fold " + str(i))
            shap.summary_plot(shap_clf, x_test, show=True)

            pool_reg = Pool(x_test, time_test, cat_features=cat_cols)
            explainer_reg = shap.TreeExplainer(reg)
            shap_reg = explainer_reg.shap_values(pool_reg)
            pd.DataFrame(shap_reg, columns=x_test.columns.tolist()).to_csv(
                "results/shap_values/catboost_reg_fold_" + str(i) + "_feature_shap.csv"
            )
            print("Regressor SHAP - fold " + str(i))
            shap.summary_plot(shap_reg, x_test, show=True)

        except Exception as e:
            print("SHAP failed fold " + str(i) + ": " + str(e))
    
    fold_metrics_df = pd.DataFrame(fold_metrics_list)
    fold_bootstrap_df = pd.DataFrame(fold_bootstrap_list)
    fold_metrics_df.to_csv("results/catboost/fold_metrics.csv", index=False)
    fold_bootstrap_df.to_csv("results/catboost/fold_bootstrap_ci.csv", index=False)

    et = np.concatenate(y_event_true)
    tt = np.concatenate(y_time_true)
    ep = np.concatenate(y_event_pred)
    tp = np.concatenate(y_time_pred)
    prob = np.concatenate(y_event_prob)

    print("=" * 60)
    print("RESULTS - catboost")
    print("=" * 60)
    print("")
    print("Per-fold metrics:")
    print(fold_metrics_df.to_string(index=False))

    print("")
    print("Macro-average across folds:")
    for metric in ["c_index", "mae", "accuracy", "f1"]:
        if metric in fold_metrics_df.columns:
            vals = fold_metrics_df[metric].dropna()
            if len(vals) > 0:
                print("  " + metric + " : " + str(round(vals.mean(), 3)) + " +/- " + str(round(vals.std(), 3)))

    print("")
    print("Bootstrap 95% CI (mean across folds):")
    for metric in ["c_index", "mae"]:
        lo_col = metric + "_lo"
        hi_col = metric + "_hi"
        if lo_col in fold_bootstrap_df.columns:
            lo = fold_bootstrap_df[lo_col].dropna()
            hi = fold_bootstrap_df[hi_col].dropna()
            if len(lo) > 0:
                print("  " + metric + " : [" + str(round(lo.mean(), 3)) + ", " + str(round(hi.mean(), 3)) + "]")

    print("")
    print("Micro-averaged classification report:")
    print(classification_report(et, ep, zero_division=0))
    ConfusionMatrixDisplay(confusion_matrix(et, ep)).plot()
    plt.title("CatBoost - Confusion matrix")
    plt.tight_layout()
    plt.savefig("results/catboost/confusion_matrix.png", dpi=150)
    plt.show()

    sw = np.where((et == 0) & (ep == 0), 0, 1)
    print("Micro-averaged MAE: " + str(round(float(mean_absolute_error(tt, tp, sample_weight=sw)), 3)))

    # Sensitivity and F1 curves with CI
    print("")
    print("Computing bootstrap CIs for sensitivity and F1 curves...")
    sens = compute_sensitivity_curve(et, tt, ep, tp, DAYS)
    f1_curve = compute_f1_curve(et, tt, ep, tp, DAYS)
    sens_lo, sens_hi, f1_lo, f1_hi = bootstrap_curves(
        et, tt, ep, tp, DAYS, n_bootstrap=n_bootstrap
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(DAYS, sens, color="#1D9E75", linewidth=2, label="Sensitivity")
    ax.fill_between(DAYS, sens_lo, sens_hi, alpha=0.25, color="#1D9E75", label="95% CI")
    ax.set_xlabel("Day tolerance")
    ax.set_ylabel("Sensitivity")
    ax.set_title("CatBoost - Sensitivity with 95% bootstrap CI")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/catboost/sensitivity_ci.png", dpi=150)
    plt.show()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(DAYS, f1_curve, color="#378ADD", linewidth=2, label="F1-score")
    ax.fill_between(DAYS, f1_lo, f1_hi, alpha=0.25, color="#378ADD", label="95% CI")
    ax.set_xlabel("Day tolerance")
    ax.set_ylabel("F1-score")
    ax.set_title("CatBoost - F1-score with 95% bootstrap CI")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/catboost/f1_ci.png", dpi=150)
    plt.show()

    pd.DataFrame({
        "days": DAYS,
        "sensitivity": sens, "sensitivity_lo": sens_lo, "sensitivity_hi": sens_hi,
        "f1": f1_curve, "f1_lo": f1_lo, "f1_hi": f1_hi,
    }).to_csv("results/catboost/curves_with_ci.csv", index=False)

    return fold_metrics_df, fold_bootstrap_df, list_shap_values, list_test_sets


def compare_models(model_results, metric="c_index", alpha=0.05):
    model_names = list(model_results.keys())
    print("=" * 60)
    print("MODEL COMPARISON - " + metric)
    print("=" * 60)

    summary_rows = []
    for name, fold_df in model_results.items():
        vals = fold_df[metric].dropna().values
        if len(vals) == 0:
            print("WARNING: " + name + " has no valid values for " + metric)
            summary_rows.append({
                "model": name, "mean": np.nan, "std": np.nan,
                "median": np.nan, "min": np.nan, "max": np.nan, "n_folds": 0,
            })
            continue
        summary_rows.append({
            "model"  : name,
            "mean"   : round(float(np.mean(vals)), 3),
            "std"    : round(float(np.std(vals)), 3),
            "median" : round(float(np.median(vals)), 3),
            "min"    : round(float(np.min(vals)), 3),
            "max"    : round(float(np.max(vals)), 3),
            "n_folds": len(vals),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("mean", ascending=False)
    print(summary_df.to_string(index=False))
    summary_df.to_csv("results/model_comparison_" + metric + ".csv", index=False)

    print("")
    print("Pairwise tests (Wilcoxon with sign test fallback, Bonferroni corrected):")
    print("Note: with 5 folds tests have low power - treat as indicative.")

    n_pairs = max(1, len(model_names) * (len(model_names) - 1) // 2)
    pairwise_rows = []

    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            m1, m2 = model_names[i], model_names[j]
            v1 = model_results[m1][metric].dropna().values
            v2 = model_results[m2][metric].dropna().values
            min_len = min(len(v1), len(v2))

            if min_len < 2:
                pairwise_rows.append({
                    "model_1": m1, "model_2": m2, "p_value": np.nan,
                    "p_bonferroni": np.nan, "test": "insufficient data", "significant": False,
                })
                print("  " + m1 + " vs " + m2 + " : insufficient data")
                continue

            v1, v2 = v1[:min_len], v2[:min_len]
            diff = v1 - v2
            p, test_used = np.nan, ""

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    _, p = wilcoxon(v1, v2, method="exact")
                    test_used = "Wilcoxon"
            except Exception:
                pass

            if np.isnan(p):
                try:
                    from scipy.stats import binom_test
                    n_pos = int(np.sum(diff > 0))
                    n_neg = int(np.sum(diff < 0))
                    n_nz = n_pos + n_neg
                    if n_nz > 0:
                        p = float(binom_test(min(n_pos, n_neg), n_nz, 0.5))
                        test_used = "sign test"
                    else:
                        test_used = "all ties"
                except Exception:
                    test_used = "failed"

            pc = min(float(p) * n_pairs, 1.0) if not np.isnan(p) else np.nan
            sig = (not np.isnan(pc)) and (pc < alpha)
            pairwise_rows.append({
                "model_1": m1, "model_2": m2,
                "p_value": round(float(p), 4) if not np.isnan(p) else np.nan,
                "p_bonferroni": round(float(pc), 4) if not np.isnan(pc) else np.nan,
                "test": test_used, "significant": sig,
            })
            print("  " + m1 + " vs " + m2 + " : p=" + str(round(float(p), 4) if not np.isnan(p) else float("nan")) + "  corrected=" + str(round(float(pc), 4) if not np.isnan(pc) else float("nan")) + "  test=" + test_used + "  sig=" + ("YES" if sig else "no"))

    pairwise_df = pd.DataFrame(pairwise_rows)
    pairwise_df.to_csv("results/model_comparison_pairwise_" + metric + ".csv", index=False)

    valid = [n for n in model_names if model_results[n][metric].dropna().shape[0] > 0]
    if valid:
        fig, ax = plt.subplots(figsize=(max(6, len(valid) * 1.5), 5))
        ax.boxplot([model_results[n][metric].dropna().values for n in valid], labels=valid, patch_artist=True)
        ax.set_ylabel(metric)
        ax.set_title("Model comparison - " + metric)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig("results/model_comparison_" + metric + ".png", dpi=150)
        plt.show()

    return summary_df, pairwise_df
    
def shap_values_feature_importance(model, folds):
    model_shap = set()
    model_df = pd.DataFrame()
    fold_sets = {}

    for i in range(folds):
        path = "results/shap_values/" + model + "_fold_" + str(i) + "_feature_shap.csv"
        if not os.path.exists(path):
            continue
        current_df = pd.read_csv(path)
        if "Unnamed: 0" in current_df.columns:
            current_df = current_df.drop(columns="Unnamed: 0")
        vals = np.abs(current_df.values).mean(0)
        shap_imp = pd.DataFrame(
            list(zip(current_df.columns.tolist(), vals)),
            columns=["col_name", "importance"]
        ).sort_values("importance", ascending=False)
        top10 = shap_imp["col_name"].head(10).tolist()
        model_df["fold_" + str(i + 1)] = top10
        model_shap.update(top10)
        fold_sets[i] = set(top10)

    summary_df = pd.DataFrame(list(model_shap), columns=["Features"])
    for i in range(folds):
        col = "fold_" + str(i + 1)
        summary_df[col] = summary_df["Features"].apply(
            lambda f: 1 if i in fold_sets and f in fold_sets[i] else 0
        )
    summary_df = summary_df.set_index("Features")
    summary_df["sum"] = summary_df.sum(axis=1)
    summary_df = summary_df.sort_values("sum", ascending=False)
    return model_shap, model_df, summary_df

    
    
        


