import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn import model_selection
from utilities import visualize_classifier

# Вхідний файл, який містить дані
input_file = 'data_multivar_nb.txt'

# Завантаження даних із вхідного файлу
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# Створення наївного байєсовського класифікатора
classifier = GaussianNB()

# Тренування класифікатора
classifier.fit(X, y)

# Прогнозування значень для тренувальних даних
y_pred = classifier.predict(X)

# Обчислення якості класифікатора
accuracy = 100.0 * (y == y_pred).sum() / X.shape[0]
print("Accuracy of Naive Bayes classifier =", round(accuracy, 2), "%")

# Візуалізація результатів роботи класифікатора
visualize_classifier(classifier, X, y, 'Naive Bayes: all data', 'fig_task4_all.png')

# Розбивка даних на навчальний та тестовий набори
# (у методичці: train_test_split.train_test_split -> виправлено на model_selection.train_test_split)
X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X, y, test_size=0.2, random_state=3)
classifier_new = GaussianNB()
classifier_new.fit(X_train, y_train)
y_test_pred = classifier_new.predict(X_test)

# Обчислення якості класифікатора
accuracy = 100.0 * (y_test == y_test_pred).sum() / X_test.shape[0]
print("Accuracy of the new classifier =", round(accuracy, 2), "%")

# Візуалізація роботи класифікатора
visualize_classifier(classifier_new, X_test, y_test,
                     'Naive Bayes: test set (random_state=3)', 'fig_task4_test.png')

num_folds = 3
accuracy_values = model_selection.cross_val_score(classifier,
                                                  X, y, scoring='accuracy', cv=num_folds)
print("Accuracy: " + str(round(100 * accuracy_values.mean(), 2)) + "%")

precision_values = model_selection.cross_val_score(classifier,
                                                   X, y, scoring='precision_weighted', cv=num_folds)
print("Precision: " + str(round(100 * precision_values.mean(), 2)) + "%")

recall_values = model_selection.cross_val_score(classifier,
                                                X, y, scoring='recall_weighted', cv=num_folds)
print("Recall: " + str(round(100 * recall_values.mean(), 2)) + "%")

f1_values = model_selection.cross_val_score(classifier,
                                            X, y, scoring='f1_weighted', cv=num_folds)
print("F1: " + str(round(100 * f1_values.mean(), 2)) + "%")

# Другий прогін: інше розбиття вибірки
X_train2, X_test2, y_train2, y_test2 = model_selection.train_test_split(
    X, y, test_size=0.2, random_state=17)
classifier_2 = GaussianNB().fit(X_train2, y_train2)
accuracy2 = 100.0 * (y_test2 == classifier_2.predict(X_test2)).sum() / X_test2.shape[0]
print("\nSecond run (random_state=17): accuracy =", round(accuracy2, 2), "%")
visualize_classifier(classifier_2, X_test2, y_test2,
                     'Naive Bayes: test set (random_state=17)', 'fig_task4_run2.png')
