# Weather Condition Classification using Support Vector Machine (SVM)

## Objective

The objective of this project is to develop a Support Vector Machine (SVM) classification model to classify weather conditions as **Warm** or **Cool** using meteorological data obtained from the Open-Meteo API. The model is trained using weather parameters such as temperature, relative humidity, surface pressure, and wind speed.

---

## API Documentation

- Open-Meteo API: https://open-meteo.com/

Historical Weather API used:

```
https://archive-api.open-meteo.com/v1/archive
```

---

## Libraries Used

- pandas
- requests
- matplotlib
- seaborn
- scikit-learn

---

## Methodology

1. Retrieved historical weather data from the Open-Meteo API.
2. Converted the JSON response into a Pandas DataFrame.
3. Created a target column named **Weather_Class**:
   - Warm → Temperature ≥ 25°C
   - Cool → Temperature < 25°C
4. Checked for missing values.
5. Encoded the target variable using LabelEncoder.
6. Selected Temperature, Relative Humidity, Surface Pressure, and Wind Speed as input features.
7. Split the dataset into 80% training and 20% testing.
8. Standardized the features using StandardScaler.
9. Trained an SVM classifier with the RBF kernel.
10. Evaluated the model using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

---

## Results

| Metric | Value |
|---------|-------|
| Accuracy | **99.43%** |
| Precision | **99.13%** |
| Recall | **99.90%** |
| F1-Score | **99.52%** |

The confusion matrix shows very few misclassifications, indicating excellent classification performance.

---

## Project Structure

```
Weather-Condition-Classification-SVM/
│
├── Assignment-6.py
├── README.md
├── requirements.txt
├── .gitignore
└── .venv/
```

---

## Conclusion

This project successfully classified weather conditions into Warm and Cool categories using a Support Vector Machine (SVM) classifier. Weather data collected from the Open-Meteo API was preprocessed, standardized, and used to train the model. The classifier achieved an accuracy of **99.43%**, demonstrating excellent prediction performance. Feature scaling proved essential because SVM relies on distance-based calculations, allowing all features to contribute equally during training. One major advantage of SVM is its ability to produce highly accurate classifications, especially with non-linear decision boundaries using the RBF kernel. However, one limitation is that SVM can become computationally expensive and slower to train when handling very large datasets.

---

## Repository

This repository contains:

- Assignment-6.py
- README.md
- requirements.txt
- .gitignore

---

## Author

**Tanishk Dhyani**