import numpy as np
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn import model_selection
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utilities import visualize_classifier

# Завантаження даних
data = np.loadtxt('data_multivar_nb.txt', delimiter=',')
X, y = data[:, :-1], data[:, -1]

# Розбивка на навчальний і тестовий набори (як у завданні 2.4)
X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X, y, test_size=0.2, random_state=3)

models = {
    'SVM (rbf)': SVC(kernel='rbf', gamma='scale', C=1.0),
    'Naive Bayes': GaussianNB(),
}

print("%-14s %9s %10s %8s %6s %10s" % ('Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'CV-acc(10)'))
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    cv = model_selection.cross_val_score(model, X, y, scoring='accuracy', cv=10).mean()
    print("%-14s %8.2f%% %9.2f%% %7.2f%% %5.2f%% %9.2f%%" %
          (name, 100 * acc, 100 * prec, 100 * rec, 100 * f1, 100 * cv))

# Візуалізація меж SVM на тестовому наборі
visualize_classifier(models['SVM (rbf)'], X_test, y_test, 'SVM (rbf): test set', 'fig_task6_svm.png')
