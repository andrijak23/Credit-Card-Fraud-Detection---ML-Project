# Credit Card Fraud Detection 

Mini ML projekat urađen preko vikenda.

## Dataset
Koristio sam [Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).  
Radi se o transakcijama iz 2013. sa oznakom da li su **normalne (0)** ili **prevarantske (1)**.

## Šta sam radio
- Analiza distribucije klasa (spoiler: fraud je jako rijedak).
- Logistic Regression i Random Forest za klasifikaciju.
- ROC krive.
- Bonus: undersampling da balansiram podatke.

## Rezultati
Sve slike su u folderu `results/`:
- `class_distribution.png` → odnos normal/fraud
- `roc_curves.png` → poređenje Logistic vs. Random Forest
- `roc_balanced.png` → Random Forest na balansiranom setu

