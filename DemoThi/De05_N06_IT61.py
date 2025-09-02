import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.svm import SVC
plt.style.use('dark_background')
df = pd.read_csv("feedback_data_with_user.csv")
print(df)
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='Sentiment', palette='Set1')
plt.title('Tần số các loại cảm xúc trong dữ liệu phản hồi')
plt.xlabel('Loại cảm xúc')
plt.ylabel('Số lượng phản hồi')
plt.tight_layout()
plt.show()
# Thêm cột độ dài phản hồi
df['Text_Length'] = df['Feedback'].apply(lambda x: len(x.split()))
# Mô tả thống kê cơ bản
desc_stats = df['Text_Length'].describe()
print(desc_stats)
# Encode target labels (Emotion)
label_encoder = LabelEncoder()
df['Sentiment_encoded'] = label_encoder.fit_transform(df['Sentiment'])
print(df)

# TF-IDF vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['Feedback'])
y = df['Sentiment_encoded']
X



# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Classification report
report = classification_report(y_test, y_pred, target_names=label_encoder.classes_, output_dict=True)
report_df = pd.DataFrame(report).transpose()

# Confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)

# Plot confusion matrix
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Logistic Regression")
plt.tight_layout()
plt.show()



# Return classification report
print(report_df)
# Giảm chiều dữ liệu TF-IDF xuống 2 chiều bằng PCA để trực quan hóa
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X.toarray())

# Thêm nhãn cảm xúc vào để vẽ scatter plot
df_plot = pd.DataFrame({
    'PCA1': X_reduced[:, 0],
    'PCA2': X_reduced[:, 1],
    'Sentiment': df['Sentiment']
})

# Vẽ biểu đồ phân tán
plt.figure(figsize=(10, 7))
sns.scatterplot(data=df_plot, x='PCA1', y='PCA2', hue='Sentiment', palette='Set1', alpha=0.8)
plt.title("Biểu đồ phân tán phản hồi theo cảm xúc (giảm chiều bằng PCA)")
plt.xlabel("Thành phần chính 1")
plt.ylabel("Thành phần chính 2")
plt.legend(title='Cảm xúc')
plt.tight_layout()
plt.show()
from sklearn.linear_model import LogisticRegression

# Train lại mô hình hồi quy logistic trên dữ liệu đã giảm chiều (chỉ để vẽ đường phân chia)
model_2d = LogisticRegression()
model_2d.fit(X_reduced, df['Sentiment_encoded'])

# Tạo lưới điểm cho không gian PCA để vẽ boundary
import numpy as np
x_min, x_max = X_reduced[:, 0].min() - 1, X_reduced[:, 0].max() + 1
y_min, y_max = X_reduced[:, 1].min() - 1, X_reduced[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                     np.linspace(y_min, y_max, 500))
grid = np.c_[xx.ravel(), yy.ravel()]

# Dự đoán nhãn trên lưới
Z = model_2d.predict(grid)
Z = Z.reshape(xx.shape)

# Vẽ đường phân chia và scatter plot
plt.figure(figsize=(10, 7))
plt.contourf(xx, yy, Z, alpha=0.3, cmap='Set1')  # vùng phân chia
sns.scatterplot(data=df_plot, x='PCA1', y='PCA2', hue='Sentiment', palette='Set2', alpha=0.9, edgecolor='k')
plt.title("Biểu đồ phân tán phản hồi và đường phân chia (Logistic Regression)")
plt.xlabel("Thành phần chính 1")
plt.ylabel("Thành phần chính 2")
plt.legend(title='Cảm xúc')
plt.tight_layout()
plt.show()
# Huấn luyện mô hình SVM (Linear Support Vector Classifier)
svm_model = LinearSVC()
svm_model.fit(X_train, y_train)

# Dự đoán trên tập kiểm tra
y_pred_svm = svm_model.predict(X_test)

# Báo cáo đánh giá mô hình SVM
svm_report = classification_report(y_test, y_pred_svm, target_names=label_encoder.classes_, output_dict=True)
svm_report_df = pd.DataFrame(svm_report).transpose()

# Confusion matrix cho SVM
svm_conf_matrix = confusion_matrix(y_test, y_pred_svm)

# Vẽ biểu đồ confusion matrix cho SVM
plt.figure(figsize=(6, 5))
sns.heatmap(svm_conf_matrix, annot=True, fmt="d", cmap="hot",
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - SVM")
plt.tight_layout()
plt.show()
# Trả kết quả đánh giá
print(svm_report_df)
# Giảm chiều TF-IDF xuống 2D để huấn luyện mô hình SVM 2D
X_2D = pca.transform(X.toarray())

# Mã hóa cảm xúc thành số để huấn luyện mô hình
y_numeric = df['Sentiment']

# Huấn luyện lại SVM trên dữ liệu đã giảm chiều
svm_2d = SVC(kernel='linear', decision_function_shape='ovr')
svm_2d.fit(X_2D, y_numeric)

# Tạo lưới điểm để vẽ đường phân chia
h = 0.02
x_min, x_max = X_2D[:, 0].min() - 1, X_2D[:, 0].max() + 1
y_min, y_max = X_2D[:, 1].min() - 1, X_2D[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))
Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Vẽ biểu đồ phân tán với đường phân chia
plt.figure(figsize=(10, 7))
plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.Paired)
sns.scatterplot(x=X_2D[:, 0], y=X_2D[:, 1], hue=df['Sentiment'], palette='Set3', edgecolor='k', alpha=0.9)
plt.title("Biểu đồ phân tán + đường phân chia (SVM, PCA 2D)")
plt.xlabel("PCA thành phần 1")
plt.ylabel("PCA thành phần 2")
plt.legend(title="Cảm xúc")
plt.tight_layout()
plt.show()