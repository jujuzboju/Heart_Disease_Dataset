import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc, \
    ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

#brak pokazywania sie wykresow - dziala czy nie dziala?
plt.ioff()
show_plot = True
if show_plot:
    plt.show()

#wizualizacja tekstu
start_bold = "\033[1;92m"
end_bold = "\033[0m"
plt.style.use('dark_background')
#kolory: lime + purpule
color_violet = "#7b2cbf"  #ciemny fiolet
color_lime   = "#70e000"  #limonkowy
BG_DARK    = "#121212"  #tło
TEXT_COL   = "#e0e0e0"

#wyswietlanie pelnych wierszy i kolumn przez pandas
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 20) #temp

#wczytanie danych csv
filename = 'heart_disease_combined.csv'
if not os.path.exists(filename):
    raise FileNotFoundError(filename+' nie istnieje')
else:
    data =pd.read_csv(filename)
#podglad
print(data.head())
print("Łączna ilośc wierszy i kolumn: ")
print(data.shape)

#todo??
dictionary = {
    'age': 'Age of the patient',
    'sex': 'Gender of the patient',
    'cp': 'Chest pain, (scale: 1-4)',
    'trestbps': 'Blood pressure in mm Hg'
    #1 - male 0 - female
}

#nw o co chodzi #todo
#data.describe().T.style.background_gradient(cmap='Blues')

#weryfikacja ilosci wartosci non-null w kolumnach
print(start_bold+ "Weryfikacja ilosci wartosci non-null + typ: "+ end_bold)
data.info()
non_null_before = data.notnull().sum()
info_before = pd.DataFrame({
    "Column": data.columns,
    "Non-Null Count": non_null_before.astype(str) + " non-null",
    "Dtype": data.dtypes.astype(str)
})
#brakujace wartosci w zbiorze
missing_data = data.isnull().sum()
missing_data = missing_data[missing_data > 0]
print(start_bold+f"Wskazanie brakujących wartosci + ilosc: "+end_bold)
print(missing_data)
#uzupelnienie pustych wartosci w zbiorach
#todo brakujących wartości i uzupełnionych wartości na wykresie
if filename == 'heart_disease_cleveland.csv':
    for col in missing_data.index:
        #data[col] = pd.to_numeric(data[col], errors='coerce')
        data[col]=data[col].fillna(data[col].median())
        data_filled = data[col]
if filename == 'heart_disease_combined.csv':
    if 'source' in data.columns:
        data = data.drop('source', axis=1, errors='ignore')
    #corr = data.corr(numeric_only=True)
    data_before = data.copy()
    #data = data.apply(pd.to_numeric, errors='coerce')
    missing_positions = {}
    for col in data.columns:
        missing_positions[col] = data[data[col].isnull()].index.tolist()
    
    #imputowanie danych za pomocą KNN
    imputer = KNNImputer(n_neighbors=5)
    data_imputed = imputer.fit_transform(data)
    data_imputed_df = pd.DataFrame(data_imputed, columns=data.columns)
    #skalowanie danych do PCA
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data_imputed_df)
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(data_scaled)
    pca_df = pd.DataFrame(
        pca_result,
        columns=['PC1', 'PC2']
    )
    #wykresy z oznaczeniem brakujacych danych 
    for col in missing_positions:
        missing_rows = missing_positions[col]
        if len(missing_rows) == 0:
            continue
        plt.figure(figsize=(8,6))
        # wszystkie punkty
        plt.scatter(
            pca_df['PC1'],
            pca_df['PC2'],
            alpha=0.3,
            color = color_violet,
            label='Pozostałe rekordy'
        )
        # rekordy z brakami
        plt.scatter(
            pca_df.loc[missing_rows, 'PC1'],
            pca_df.loc[missing_rows, 'PC2'],
            s=150,
            marker='X',
            color = color_lime,
            label=f'Braki w {col}'
        )
        plt.title(f'Imputacja KNN dla kolumny {col}')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.legend()
        plt.show()
    
#wykresy sprawdzające poprawnośc uzupełnienia danych
data_before = data.copy()
if filename == 'heart_disease_cleveland.csv':
    data_after = data_filled.copy()
else:
    data_after = data_imputed_df.copy()

non_null_before = data_before.notnull().sum()
non_null_after = data_after.notnull().sum()

info_before = pd.DataFrame({
    '#': range(len(data_before.columns)),
    "Column": data_before.columns,
    "Non-Null Count": [
        f"{data_before[col].notnull().sum()} non-null" for col in data_before.columns
    ],
    "Dtype": data_before.dtypes.astype(str).values      
})
info_after = pd.DataFrame({
    '#': range(len(data_after.columns)),
    "Column": data_after.columns,
    "Non-Null Count": [
        f"{data_after[col].notnull().sum()} non-null" for col in data_after.columns
    ],
    "Dtype": data_after.dtypes.astype(str).values      
})

fig, axes = plt.subplots(1, 2, figsize=(18,8))
z = len(info_before.columns)
colors_before = []
for col in data_before.columns:
    if data_before[col].isnull().sum() > 0:
        colors_before.append([color_violet]*z)
    else:
        colors_before.append([color_lime]*z)
colors_after = []
for col in data_after.columns:
    if data_after[col].isnull().sum() > 0:
        colors_after.append([color_violet]*z)
    else:
        colors_after.append([color_lime]*z)
table1 = axes[0].table(
    cellText=info_before.values,
    colLabels=info_before.columns,
    cellColours=colors_before,
    loc='center'
)

table1.auto_set_font_size(False)
table1.set_fontsize(9)
table1.scale(1, 1.8)

axes[0].set_title(
    "Przed uzupełnieniem danych",
    fontsize=13,
    fontweight='bold'
)
table2 = axes[1].table(
    cellText=info_after.values,
    colLabels=info_after.columns,
    cellColours=colors_after,
    loc='center'
)

table2.auto_set_font_size(False)
table2.set_fontsize(9)
table2.scale(1, 1.8)

axes[1].set_title(
    "Po uzupełnieniu danych",
    fontsize=13,
    fontweight='bold'
)
for table in [table1, table2]:

    for (row, col), cell in table.get_celld().items():
        cell.get_text().set_color("black")
plt.show()
plt.savefig("uzupelnienie_danych.png")


#wykresy #1m statystyki dotyczace chorob medycznych
print(start_bold+"Tworzenie wykresów przed implementacja sieci neuronowej"+end_bold)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.patch.set_facecolor(BG_DARK)
axes = axes.flatten()

#tło i ramki dla każdego wykresu
for ax in axes:
    ax.set_facecolor("#1e1e1e")
    ax.tick_params(colors=TEXT_COL)
    for spine in ax.spines.values():
        spine.set_color('#333333')

#pacjenci zdrowi i chorzy
target_counts = data["target"].value_counts().sort_index()
axes[0].bar(["Zdrowi", "Chorzy"], target_counts.values, color=[color_lime, color_violet], alpha=0.9)
axes[0].set_title("Status pacjentów w zbiorze", fontsize=13, fontweight="bold", color=color_lime)
axes[0].set_ylim(0, len(data))
axes[0].set_ylabel("Liczba pacjentów")

#Chorzy i zdrowi podział na płcie
sex_counts = pd.crosstab(data['sex'], data['target'])
x = np.arange(len(sex_counts.index))
width = 0.35
bars1 = axes[1].bar(x - width/2, sex_counts[0], width, label="Zdrowi", color=color_lime)
bars2 = axes[1].bar(x + width/2, sex_counts[1], width, label="Chorzy", color=color_violet)
axes[1].set_title("Rozkład pacjentów chorych i zdrowych w zależności od płci", fontsize=13, fontweight="bold", color=color_lime)
axes[1].set_xticks(x)
axes[1].set_xticklabels(["Kobiety", "Mężczyźni"], rotation=0)
axes[1].set_ylim(0, len(data))
axes[1].set_ylabel("Liczba pacjentów")
axes[1].legend(["Zdrowi", "Chorzy"], loc='upper right', facecolor="#1e1e1e", edgecolor="#333333", labelcolor="white")

#histogram - rozklad wieku we wszystkich plciach
axes[2].hist(data[data["target"] == 0]["age"], bins=15, alpha=0.5, label="Zdrowi", color=color_lime, edgecolor="white")
axes[2].hist(data[data["target"] == 1]["age"], bins=15, alpha=0.5, label="Chorzy", color=color_violet, edgecolor="white")
axes[2].set_title("Histogram wieku wszystkich płci", fontsize=13, fontweight="bold", color=color_lime)
axes[2].set_xlabel("Wiek pacjentów")
axes[2].set_ylabel("Liczba obserwacji")
axes[2].legend()

#histogram chorych pacjnetów w zależności od płci
women = data[data["sex"]==0]
men = data[data["sex"]==1]
axes[3].hist(men[men["target"]== 1]["age"], bins=15, alpha=0.5, label="Mężczyźni", color=color_violet, edgecolor="white")
axes[3].hist(women[women["target"]== 1]["age"], bins=15, alpha=0.5, label="Kobiety", color=color_lime, edgecolor="white")
axes[3].set_title("Histogram chorych pacjentów wg płci", fontsize=13, fontweight ="bold", color=color_lime)
axes[3].set_xlabel("Wiek pacjentów")
axes[3].set_ylabel("Liczba obserwacji")
axes[3].legend()

#tytuł wykresu
fig.suptitle("STATYSTYKI MEDYCZNE DOTYCZĄCE CHORÓB SERCA", fontsize=20, fontweight="bold", color=color_lime, y=0.98)

# Dopasowanie układu
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("Statystyki_med_dot_chorob_serca.png")

#Wykres 2
#Cecha medyczna oraz jej powiązanie z chorobą serca
fig, axes = plt.subplots(3, 4, figsize=(16, 11))
fig.patch.set_facecolor(BG_DARK)
axes = axes.flatten()

# Stylizacja tła i ramek dla każdego wykresu
for ax in axes:
    ax.set_facecolor("#1e1e1e")
    ax.tick_params(colors=TEXT_COL)
    for spine in ax.spines.values():
        spine.set_color('#333333')

#bol klatki piersiowej
cp_counts = pd.crosstab(data["cp"], data["target"])
cp_labels = {1:"Typical", 2:"Atypical", 3:"Non-anginal", 4:"Asympt."}
x = np.arange(len(cp_counts.index))
#slupki
width = 0.35
bars1 = axes[0].bar(x - width/2, cp_counts[0], width, label="Zdrowi", color=color_lime)
bars2 = axes[0].bar(x + width/2, cp_counts[1], width, label="Chorzy", color=color_violet)
#ilosc
for bars in [bars1, bars2]:
    for bar in bars:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2, yval + 1, int(yval), ha='center', color='white')
axes[0].set_title("Status pacjentów wg bólu klatki piersiowej", fontsize=9, fontweight="bold", color=color_lime)
axes[0].set_xticks(x)
axes[0].set_xticklabels([cp_labels.get(int(k), str(k)) for k in cp_counts.index], rotation=0)
axes[0].set_ylim(0, len(data))
axes[0].set_ylabel("Liczba pacjentów")
axes[0].legend()

#Ciśnienie krwi w spoczynku w mm HG
for i, color, name in zip([0,1], [color_lime, color_violet], ["Zdrowi", "Chorzy"]):
    data[data["target"]==i]["trestbps"].plot.kde(ax=axes[1], label=name, color=color, linewidth=2)
    #fill pod linią - ma być czy nie??
    #x = data[data["target"]==i]["trestbps"].plot.kde().get_lines()[-1].get_xdata()
    #y = data[data["target"]==i]["trestbps"].plot.kde().get_lines()[-1].get_ydata()
axes[1].axvline(120,color='white', linestyle='dashed', linewidth=1)
axes[1].axvline(139,color='white', linestyle='dashed', linewidth=1)
axes[1].set_title("Rozdkład ciśnienia krwi w spoczynku w mm Hg", fontsize=9, fontweight="bold", color=color_lime)
axes[1].set_xlabel("Ciśnienie (mm Hg)")
axes[1].set_xlim(min(data["trestbps"]-10),max(data["trestbps"]+10))
axes[1].set_ylabel("Gęstość (KDE)")
axes[1].legend()

#Stęzenie cholesterolu w surowicy w mg/dl
for i, color, name in zip([0, 1], [color_lime, color_violet], ["Healthy", "Disease"]):
    data[data["target"] == i]["chol"].plot.kde(ax=axes[2], label=name, color=color, linewidth=3)
axes[2].axvline(190,color='white', linestyle='dashed', linewidth=1)
axes[2].axvline(200,color='white', linestyle='dashed', linewidth=1)
axes[2].set_title("Stężenie cholesterolu w surowicy w mg/dl", fontsize=9, fontweight="bold", color=color_lime)
axes[2].set_xlabel("Stężenie cholesterolu (mg/dl)")
axes[2].set_xlim(min(data["chol"]-10),max(data["chol"]+10))
axes[2].set_ylabel("Gęstość (KDE)")
axes[2].legend()

#poziom cukru we krwi na czczo -fbs
fbs_counts = pd.crosstab(data["fbs"], data["target"])
fbs_labels = {0: "Poziom cukru < 120", 1: "Poziom cukru > 120"}
x = np.arange(len(fbs_counts.index))
width = 0.35
bars1 = axes[3].bar(x-width/2, fbs_counts[0], width, label= "Zdrowi", color=color_lime)
bars2 = axes[3].bar(x+width/2, fbs_counts[1], width, label= "Chorzy", color=color_violet)
for bars in [bars1, bars2]:
    for bar in bars:
        yval = bar.get_height()
        axes[3].text(bar.get_x() + bar.get_width() / 2, yval + 1, int(yval), ha='center', color='white')
axes[3].set_title("Status pacjentów wg poziomu cukru na czczo", fontsize=9, fontweight="bold", color=color_lime)
axes[3].set_xticks(x)
axes[3].set_xticklabels([fbs_labels.get(int(k), str(k)) for k in fbs_counts.index], rotation=0)
axes[3].set_ylim(0, len(data))
axes[3].set_ylabel("Liczba pacjentów")
axes[3].legend()

#resting ECG results -spoczynkowe EKG
ecg_counts = pd.crosstab(data["restecg"], data["target"])
ecg_labels = {0:"Normal", 1:"ST-T abnorm.", 2:"LVH"}
x = np.arange(len(ecg_counts.index))  #pozycje słupków
width = 0.35
#slupki
bars1 = axes[4].bar(x - width/2, ecg_counts[0], width, label="Zdrowi", color=color_lime)
bars2 = axes[4].bar(x + width/2, ecg_counts[1], width, label="Chorzy", color=color_violet)
#ilosc
for bars in [bars1, bars2]:
    for bar in bars:
        yval = bar.get_height()
        axes[4].text(bar.get_x() + bar.get_width()/2, yval + 1, int(yval), ha='center', color='white')
axes[4].set_title("Status pacjentów wg spoczynkowego EKG", fontsize=9, fontweight="bold", color=color_lime)
axes[4].set_xticks(x)
axes[4].set_xticklabels([ecg_labels.get(int(k), str(k)) for k in ecg_counts.index], rotation=0)
axes[4].set_ylim(0, len(data))
axes[4].set_ylabel("Liczba pacjentów")
axes[4].legend()

#Tętno maksymalne
for i, color, name in zip([0, 1], [color_lime, color_violet], ["Zdrowi", "Chorzy"]):
    data[data["target"] == i]["thalach"].plot.kde(ax=axes[5], label=name, color=color, linewidth=3)
axes[5].set_title("Tętno maksymalne", fontsize=9, fontweight="bold", color=color_lime)
axes[5].set_xlabel("Tętno maksymalne")
axes[5].set_xlim(min(data["thalach"]), max(data["thalach"]))
axes[5].set_ylabel("Gęstość (KDE)")
axes[5].legend()

#dlawica piersiowa wyolana wysilek fiz
exang_counts = pd.crosstab(data["exang"], data["target"])
exang_labels = {0:"Nie", 1:"Tak"}
x = np.arange(len(exang_counts.index))  #pozycje słupków
width = 0.35
#slupki
bars1 = axes[6].bar(x - width/2, exang_counts[0], width, label="Zdrowi", color=color_lime)
bars2 = axes[6].bar(x + width/2, exang_counts[1], width, label="Chorzy", color=color_violet)
#ilosc
for bars in [bars1, bars2]:
    for bar in bars:
        yval = bar.get_height()
        axes[6].text(bar.get_x() + bar.get_width()/2, yval + 1, int(yval), ha='center', color='white')
axes[6].set_title("Status pacjentów wg dławicy piersiowej po wys. fiz.", fontsize=9, fontweight="bold", color=color_lime)
axes[6].set_xticks(x)
axes[6].set_xticklabels([exang_labels.get(int(k), str(k)) for k in exang_counts.index], rotation=0)
axes[6].set_ylim(0, len(data))
axes[6].set_ylabel("Liczba pacjentów")
axes[6].legend()

#Obniżenie odcinka ST wywołąne wys. fiz. w porównaniu do spoczynku
for i, color, name in zip([0, 1], [color_lime, color_violet], ["Zdrowi", "Chorzy"]):
    data[data["target"] == i]["oldpeak"].plot.kde(ax=axes[7], label=name, color=color, linewidth=3)
axes[7].set_title("Obniż. odc. ST wywołane wys. fiz.", fontsize=9, fontweight="bold", color=color_lime)
axes[7].set_xlabel("Obniż. odc. ST wywołane wys. fiz.")
axes[7].set_xlim(min(data["oldpeak"]-5), max(data["oldpeak"]+5))
axes[7].set_ylabel("Gęstość (KDE)")
axes[7].legend()

#nachylenie szczytowego odicnka ST po wysiłku
slope_counts = pd.crosstab(data["slope"], data["target"])
slope_labels = {1:"Upsloping", 2:"Flat", 3:"Downsloping"}
x = np.arange(len(slope_counts.index))  #pozycje słupków
width = 0.35
#slupki
bars1 = axes[8].bar(x - width/2, slope_counts[0], width, label="Zdrowi", color=color_lime)
bars2 = axes[8].bar(x + width/2, slope_counts[1], width, label="Chorzy", color=color_violet)
#ilosc
for bars in [bars1, bars2]:
    for bar in bars:
        yval = bar.get_height()
        axes[8].text(bar.get_x() + bar.get_width()/2, yval + 1, int(yval), ha='center', color='white')
axes[8].set_title("Nachylenie szyt. odc. po wysiłku", fontsize=9, fontweight="bold", color=color_lime)
axes[8].set_xticks(x)
axes[8].set_xticklabels([slope_labels.get(int(k), str(k)) for k in slope_counts.index], rotation=0)
axes[8].set_ylim(0, len(data))
axes[8].set_ylabel("Liczba pacjentów")
axes[8].legend()

#liczba glownych naczyn krwionosnych zabarwionych fluoroskopia
ca_counts = pd.crosstab(data["ca"], data["target"])
ca_labels = {0:"0", 1: "1", 2:"2", 3:"3"}
x = np.arange(len(ca_counts.index))  #pozycje słupków
width = 0.35
#slupki
bars1 = axes[9].bar(x - width/2, ca_counts[0], width, label="Zdrowi", color=color_lime)
bars2 = axes[9].bar(x + width/2, ca_counts[1], width, label="Chorzy", color=color_violet)
#ilosc
for bars in [bars1, bars2]:
    for bar in bars:
        yval = bar.get_height()
        axes[9].text(bar.get_x() + bar.get_width()/2, yval + 1, int(yval), ha='center', color='white')
axes[9].set_title("Nachylenie szyt. odc. po wysiłku", fontsize=9, fontweight="bold", color=color_lime)
axes[9].set_xticks(x)
axes[9].set_xticklabels([ca_labels.get(int(k), str(k)) for k in ca_counts.index], rotation=0)
axes[9].set_ylim(0, len(data))
axes[9].set_ylabel("Liczba pacjentów")
axes[9].legend()

#talasemia
thal_counts = pd.crosstab(data["thal"], data["target"])
thal_labels = {3:"prawidłowa", 6: "wada stała", 7:"wada odwrac."}
x = np.arange(len(thal_counts.index))  #pozycje słupków
width = 0.35
#slupki
bars1 = axes[10].bar(x - width/2, thal_counts[0], width, label="Zdrowi", color=color_lime)
bars2 = axes[10].bar(x + width/2, thal_counts[1], width, label="Chorzy", color=color_violet)
#ilosc
for bars in [bars1, bars2]:
    for bar in bars:
        yval = bar.get_height()
        axes[10].text(bar.get_x() + bar.get_width()/2, yval + 1, int(yval), ha='center', color='white')
axes[10].set_title("Talasemia", fontsize=9, fontweight="bold", color=color_lime)
axes[10].set_xticks(x)
axes[10].set_xticklabels([thal_labels.get(int(k), str(k)) for k in thal_counts.index], rotation=0)
axes[10].set_ylim(0, len(data))
axes[10].set_ylabel("Liczba pacjentów")
axes[10].legend()

fig.delaxes(axes[11])

#tytuł wykresu
fig.suptitle("CECHA MEDYCZNA ORAZ JEJ POWIĄZANIE Z CHOROBĄ SERCA", fontsize=20, fontweight="bold", color=color_lime, y=0.98)
# Dopasowanie układu
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("Cecha_med_powiaz_choroba_serca.png")

#uczenie
# Oddzielenie cech od zmiennej docelowej
data = data_imputed_df.copy()
X = data.drop("target", axis=1)
y = data["target"]


#zbior temp 80% i zbior test 20%
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
#ze zbioru temp -> zbió train (60%) i zbiór valid(20%) do dopasowania hiperparametrow
X_train, X_valid, y_train, y_valid = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(start_bold+f"Rozmiar zbioru testowego: {X_test.shape[0]} wierszy i {X_test.shape[1]} kolumn"+end_bold)
print(start_bold+f"Rozmiar zbioru walidacyjnego: {X_valid.shape[0]} wierszy i {X_valid.shape[1]} kolumn"+end_bold)
print(start_bold+f"Rozmiar zbioru treningowego: {X_train.shape[0]} wierszy i {X_train.shape[1]} kolumn"+end_bold)

#Przeskalowanie danych do prawidłowego dzialania
feature_scaling = StandardScaler()
feature_scaling.fit(X_train)
X_train_scaled = pd.DataFrame(feature_scaling.transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(feature_scaling.transform(X_test), columns=X_test.columns)

#modele
models = {}

#sieć neuronowa
print("sieć neuronowa: ")
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam', #lub 'lbfgs'
    early_stopping=True, #zatrzymanie uczenia jesli model nie poprawi sie wiecej niz wynosi tol
    n_iter_no_change=10, #10 epok bez poprawy do przerwania uczenia
    tol=1e-4,
    learning_rate_init=0.001,
    max_iter=2000, #duze iteracje, ale early_stopping zatrzyma siec wczesniej
    batch_size='auto',
    random_state=42,
    alpha=0.01,
    verbose=True
)

""" early stopping - potwierdzić!!!
duza liczba ieracji ustawic na sztywno i jesli wartosci beda sie malo zmieniac (ustawic na sztywno) to tez do zmiany
poprawa powyzej pewnego progu
ealry stopping
"""

print("\nTrenowanie sieci neuronowej: ")
mlp.fit(X_train_scaled, y_train)

#wykres strat dla sieci nueronowej
plt.figure(figsize=(10, 5))
plt.style.use('dark_background')
plt.plot(mlp.loss_curve_, color=color_lime, linewidth=2)
plt.title("KRZYWA STRAT DLA SIECI NEURONOWEJ", color=color_lime)
plt.xlabel("Ilość iteracji")
plt.ylabel("Loss")
plt.grid(color="#333333", linestyle='--')
plt.savefig("Wykres strat dla sieci neuronowej.png")

#ewaluacja
print("Zobacz co to")
y_pred_mlp = mlp.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred_mlp)
print(f"\nWynik sieci neuronowej na zbiorze testowym: ")
print(f"Accuracy: {accuracy:.4f}")

#regresja logistyczna
print(start_bold+"Trenowanie: Regresja Logistyczna"+end_bold)
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_scaled, y_train)
models['Logistic Regression'] = lr

#KNN z GridSearchCV
print(start_bold+"Trenowanie i optymalizacja: K-Nearest Neighbors (KNN)"+end_bold)
knn_params = {'n_neighbors': [3, 5, 7, 9, 11], 'weights': ['uniform', 'distance']}
knn_grid = GridSearchCV(KNeighborsClassifier(), knn_params, cv=5, scoring='accuracy')
knn_grid.fit(X_train_scaled, y_train)
models['KNN'] = knn_grid.best_estimator_

#random_forest
print(start_bold+"Trenowanie i optymalizacja: Random Forest"+end_bold)
rf_params = {'n_estimators': [50, 100, 200], 'max_depth': [None, 5, 10, 15]}
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=5, scoring='accuracy')
rf_grid.fit(X_train_scaled, y_train)
models['Random Forest'] = rf_grid.best_estimator_



from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred_mlp))

results = {}
results_metrics = {}
results_full = {}

for name, model in models.items():
    y_pred = model.predict(X_test_scaled)
    # Wymagane dla krzywej ROC
    y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)

    results[name] = {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
        #'y_pred': y_pred,
        #'y_proba': y_proba,
        #'model_obj': model
    }

    results_metrics[name] = {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1
    }
    #po co to 
    # results_full[name] = {
    #     'y_pred': y_pred,
    #     'y_proba': y_proba,
    #     'model_obj': model
    # }

# 1. Raport końcowy w konsoli
print(start_bold+"Raport końcowy - porównanie modeli według metryk"+end_bold)
#lista metryk w słowniku
metrics_list = list(list(results.values())[0].keys())
#moze do usuniecia
for metric in metrics_list:
    print(start_bold+f"{metric}"+end_bold)
    for model_name in results.keys():
        value = results[model_name][metric]
        if isinstance(value, (int, float, np.number)):
            rounded_value = np.round(value, 4)
        else:
            rounded_value = value
        print(f"{model_name}: {rounded_value}")
    print()

# 2. Wykres słupkowy
# Usuwamy ".T" z końca, dzięki czemu metryki wylądują na osi X!
"""
data = pd.DataFrame(results).T
data = data.select_dtypes(include=['number'])
print(data.dtypes)
data.info()
fig, ax = plt.subplots(figsize=(12, 6))
data.plot(kind='bar', ax=ax, colormap='viridis', edgecolor='black', width=0.8)
plt.show()

for p in ax.patches:
    value = p.get_height()
    if value > 0:
        ax.annotate(f"{value:.3f}",
                    (p.get_x() + p.get_width() / 2., value),
                    ha='center', va='center',
                    xytext=(0, 10),
                    textcoords='offset points',
                    fontsize=9,
                    fontweight='bold')

plt.title('Porównanie skuteczności modeli', fontsize=16, fontweight='bold', pad=20)
# Zmieniamy nazwy osi X oraz tytuł legendy
plt.xlabel('Metryka', fontsize=12, fontweight='bold')
plt.ylabel('Wartość', fontsize=12, fontweight='bold')
plt.ylim(0, 1.15)
plt.xticks(rotation=0, fontsize=11)
# Zmieniamy tytuł legendy na 'Modele'
plt.legend(title='Modele', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10)
plt.tight_layout()

# Opcjonalny zapis
plt.savefig("porownanie_metryk.png", dpi=300, bbox_inches='tight')

plt.show()
"""
data = pd.DataFrame(results_metrics).T

# zostaw tylko liczby
data = data.select_dtypes(include=['number'])

print(data)
print(data.dtypes)

fig, ax = plt.subplots(figsize=(12, 6))

data.plot(
    kind='bar',
    ax=ax,
    colormap='viridis',
    edgecolor='black',
    width=0.8
)

# wartości nad słupkami
for p in ax.patches:
    value = p.get_height()
    if value > 0:
        ax.annotate(
            f"{value:.3f}",
            (p.get_x() + p.get_width() / 2., value),
            ha='center',
            va='bottom',
            xytext=(0, 5),
            textcoords='offset points',
            fontsize=9,
            fontweight='bold'
        )

ax.set_title('Porównanie skuteczności modeli', fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('Modele', fontsize=12, fontweight='bold')
ax.set_ylabel('Wartość', fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.15)
ax.tick_params(axis='x', rotation=0, labelsize=11)
ax.legend(title='Metryki', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.savefig("porownanie_metryk.png", dpi=300, bbox_inches='tight')

#Wybór najlepszego modelu na podstawie Accuracy
best_model_name = max(results, key=lambda k: results[k]['Accuracy'])
print(start_bold+f"NAJLEPSZY MODEL UCZENIA MASZYNOWEGO: {best_model_name} z dokładnością {results[best_model_name]['Accuracy']:.4f}!\n"+end_bold)

#Zestawienie Accuracy wszystkich modeli
plt.figure(figsize=(10, 6))
model_names = list(results.keys())
accuracies = [results[name]['Accuracy'] for name in model_names]
colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
bars = plt.bar(model_names, accuracies, color=colors[:len(model_names)], edgecolor='black')
plt.title("Porównanie dokładności (Accuracy) wdrożonych modeli", fontsize=14, pad=15)
plt.ylabel("Accuracy (0.0 - 1.0)")
plt.ylim(0, 1.1)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.01, f'{yval:.3f}',
             ha='center', va='bottom', fontweight='bold', fontsize=11, color='white')
plt. savefig("Zestawienie Accuracy wszystkich modeli.png")

#Macierz pomyłek dla najlepszego modelu (best_model_name) modelu
best_pred = results[best_model_name]['y_pred']
cm = confusion_matrix(y_test, best_pred)

fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Healthy (0)", "Disease (1)"])
# Możesz zmienić cmap np. na 'Blues', 'Purples' albo zostawić domyślną
disp.plot(cmap='Purples', ax=ax, colorbar=True, values_format='d')
plt.title(f"Macierz pomyłek - Najlepszy model ({best_model_name})", fontsize=14, pad=15)
plt.xlabel("Przewidziana kategoria", fontsize=12)
plt.ylabel("Rzeczywista kategoria", fontsize=12)
plt.grid(False)  # Wyłączenie siatki dla czystości macierzy
plt.savefig("Macierz pomyłek dla najlepszego modelu.png")
plt.show()

#Krzywe ROC dla wszystkich modeli

#zbior walidacyjny
#potwierdzenie uczenia sie
#macierz pomylek
#recall\
plt.figure(figsize=(10, 8))

for name, metrics in results.items():
    if metrics['y_proba'] is not None:
        fpr, tpr, _ = roc_curve(y_test, metrics['y_proba'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Losowo (AUC = 0.50)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specyficzność)')
plt.ylabel('True Positive Rate (Czułość)')
plt.title('Porównanie krzywych ROC', fontsize=14)
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.savefig("Krzywa ROC dla wszystkich modeli.png")


# --- Wykres Macierz pomyłek dla NAJLEPSZEGO modelu ---
# (Wstaw to zamiast obecnej sekcji 'Macierz pomyłek' w swoim kodzie)

# 1. Obliczenia macierzy pomyłek dla najlepszego modelu
best_pred = results[best_model_name]['y_pred']
cm = confusion_matrix(y_test, best_pred)

# 2. Przygotowanie danych do wykresu (normalizacja do procentów)
cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
true_pos_perc = cm_perc[1, 1] * 100
true_neg_perc = cm_perc[0, 0] * 100

# 3. Konfiguracja wykresu
fig, ax = plt.subplots(figsize=(8, 8))
fig.patch.set_facecolor('#0a0a0a') # Bardzo ciemne tło poza wykresem
ax.set_facecolor('#0a0a0a')       # Bardzo ciemne tło samego wykresu

# Kolory z Twojej palety
color_violet = "#7b2cbf"  # Fiolet dla 'Healthy'
color_lime   = "#70e000"  # Zieleń dla 'Disease'

# 4. Rysowanie słupków
# Słupek 'Healthy' (True Negative)
ax.bar(0, true_neg_perc, color=color_violet, edgecolor=color_violet, linewidth=2, width=0.6, label='Skuteczność: Zdrowi')

# Słupek 'Disease' (True Positive)
ax.bar(1, true_pos_perc, color=color_lime, edgecolor=color_lime, linewidth=2, width=0.6, label='Skuteczność: Chorzy')

# 5. Stylizacja osi i siatki
ax.set_title(f"Skuteczność predykcji wg kategorii\nNajlepszy model: {best_model_name}",
             color=color_lime, fontsize=16, fontweight='bold', pad=20)

ax.set_xticks([0, 1])
ax.set_xticklabels(['Zdrowi\n(Prawdziwie Negatywni)', 'Chorzy\n(Prawdziwie Pozytywni)'],
                   color='#e0e0e0', fontsize=12)

ax.set_ylabel("Skuteczność (%)", color='#e0e0e0', fontsize=12)
ax.set_ylim(0, 110) # Trochę miejsca na etykiety tekstowe

# Etykiety osi Y
ax.tick_params(axis='y', colors='#e0e0e0', labelsize=10)

# Ciemna siatka
ax.grid(axis='y', color='#333333', linestyle='--', alpha=0.7)

# Ukrycie ramek wykresu (spines) dla czystego wyglądu
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#333333')
ax.spines['bottom'].set_color('#333333')

# 6. Dodanie etykiet tekstowych z wartościami procentowymi nad słupkami
for i, perc in enumerate([true_neg_perc, true_pos_perc]):
    color = color_violet if i == 0 else color_lime
    ax.text(i, perc + 3, f"{perc:.1f}%",
            ha='center', va='bottom',
            color=color, fontsize=14, fontweight='bold')

# 7. Dodanie legendy
# Tworzymy niestandardowe rączki do legendy, żeby kolory pasowały idealnie
healthy_patch = mpatches.Patch(color=color_violet, label='Poprawnie zidentyfikowani ZDROWI')
disease_patch = mpatches.Patch(color=color_lime, label='Poprawnie zidentyfikowani CHORZY')

leg = ax.legend(handles=[healthy_patch, disease_patch],
                loc='upper left',
                facecolor='#1e1e1e',     # Ciemne tło legendy
                edgecolor='#333333',     # Ciemna ramka legendy
                fontsize=10,
                labelcolor='#e0e0e0')    # Jasny tekst legendy

# Wyświetlenie wykresu
plt.tight_layout()
plt.savefig("coto.png")
plt.show()

# TEXT_COL = "#e0e0e0"
# color_lime  = "#70e000"
# heatmap = LinearSegmentedColormap.from_list("cyber_heart", [color_violet, "#1e1e1e", color_lime])
# plt.figure(figsize=(12, 10))
# plt.style.use('default')
# corr_matrix = data.corr()
# sns.heatmap(corr_matrix,
#             annot=True,                # Wyświetla wartości (liczby)
#             fmt=".3f",                 # Formatowanie do 3 miejsc po przecinku
#             cmap='Blues',              # Paleta odcieni niebieskiego
#             linewidths=0.5,            # Białe linie między komórkami
#             linecolor='white',         # Kolor linii oddzielających
#             cbar_kws={"shrink": .8},   # Skalowanie paska bocznego
#             square=True)               # Komórki w kształcie kwadratów
#
# plt.title("Macierz Korelacji Cech Medycznych", fontsize=18, fontweight='bold', color=color_lime, pad=25)
# plt.xticks(rotation=45, ha='right', color=TEXT_COL)
# plt.yticks(rotation=0, color=TEXT_COL)
# ax_cbar = heatmap.collections[0].colorbar.ax
# ax_cbar.set_ylabel('Siła korelacji', color=color_lime, fontsize=12, fontweight='bold')
# ax_cbar.tick_params(labelcolor=TEXT_COL)
#
# print(f"\n{start_bold}INTERPRETACJA MACIERZY KORELACJI:{end_bold}")
# print("1. Kolor ZIELONY wskazuje na silną korelację dodatnią - gdy jedna cecha rośnie, ryzyko choroby wzrasta.")
# print("2. Kolor FIOLETOWY wskazuje na korelację ujemną - wzrost cechy wiąże się ze spadkiem ryzyka (np. tętno).")
# print("3. Wartości bliskie 0.000 (Ciemne tło) oznaczają brak istotnego związku statystycznego między parametrami.")
#
# plt.tight_layout()
# plt.show()

# Upewnij się, że masz zaimportowane narzędzia do 3D (zazwyczaj ładują się automatycznie z mplot3d)
from mpl_toolkits.mplot3d import Axes3D

for col in missing_data.index:
    print(f"\n{start_bold}--- Analiza braków dla kolumny: {col} ---{end_bold}")

    # 1. Znalezienie DÓCH najbardziej skorelowanych cech (pomijając samą siebie, stąd index[1:3])
    top_features = corr[col].abs().sort_values(ascending=False).index[1:3].tolist()
    print(f"Dwie najbliższe cechy wybrane do predykcji: {top_features[0]} oraz {top_features[1]}")

    # Podział danych na te z wartościami i te bez
    df_notnull = data[data[col].notnull()]
    df_null = data[data[col].isnull()]

    # Jeśli nie ma braków, pomiń
    if df_null.shape[0] == 0:
        continue

    # Usunięcie wierszy, które mają braki w naszych cechach predykcyjnych (dla bezpieczeństwa)
    df_notnull = df_notnull.dropna(subset=top_features)
    df_null = df_null.dropna(subset=top_features)

    # 2. Przygotowanie danych do trenowania
    X_train = df_notnull[top_features]
    y_train = df_notnull[col]
    X_pred = df_null[top_features]

    # 3. Modelowanie
    model_imputer = LinearRegression()
    model_imputer.fit(X_train, y_train)

    # Wygenerowanie brakujących wartości
    predicted_values = model_imputer.predict(X_pred)

    # 4. WIZUALIZACJA: Wykres 3D pokazujący oryginalne vs wygenerowane dane
    fig = plt.figure(figsize=(10, 8))
    fig.patch.set_facecolor(BG_DARK)
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor(BG_DARK)

    # Oś X: pierwsza skorelowana cecha, Oś Y: druga skorelowana cecha, Oś Z: cecha uzupełniana
    x_orig = X_train[top_features[0]]
    y_orig_feat = X_train[top_features[1]]
    z_orig = y_train

    x_pred_feat = X_pred[top_features[0]]
    y_pred_feat = X_pred[top_features[1]]
    z_pred = predicted_values

    # Punkty oryginalne (limonkowe)
    ax.scatter(x_orig, y_orig_feat, z_orig, c=color_lime, s=30, alpha=0.5, label='Oryginalne dane')

    # Punkty wygenerowane (fioletowe krzyżyki)
    ax.scatter(x_pred_feat, y_pred_feat, z_pred, c=color_violet, marker='X', s=150, alpha=1.0,
               label='Wygenerowane braki')

    # Stylizacja wykresu
    ax.set_xlabel(top_features[0], color=TEXT_COL, fontweight='bold')
    ax.set_ylabel(top_features[1], color=TEXT_COL, fontweight='bold')
    ax.set_zlabel(col, color=TEXT_COL, fontweight='bold')
    ax.set_title(f"Imputacja cechy: {col} na bazie {top_features[0]} i {top_features[1]}", color=color_lime,
                 fontweight='bold')

    # Stylizacja osi dla ciemnego motywu
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    ax.zaxis.label.set_color(TEXT_COL)
    ax.tick_params(axis='x', colors=TEXT_COL)
    ax.tick_params(axis='y', colors=TEXT_COL)
    ax.tick_params(axis='z', colors=TEXT_COL)

    # Dodanie legendy
    leg = ax.legend(facecolor="#1e1e1e", edgecolor="#333333", labelcolor="white")

    plt.tight_layout()
    plt.savefig(f"Imputacja_{col}.png")
    if show_plot:
        plt.show()

    # 5. Podmiana wartości w oryginalnym DataFrame
    data.loc[data[col].isnull(), col] = predicted_values

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.neighbors import NearestNeighbors

    # Kolory z Twojego projektu
    color_violet = "#7b2cbf"
    color_lime = "#70e000"
    BG_DARK = "#121212"
    TEXT_COL = "#e0e0e0"

    # 1. Tworzymy sztuczne dane pacjentów
    np.random.seed(42)
    data = pd.DataFrame({
        'age': np.random.randint(30, 80, 40),
        'chol': np.random.randint(150, 300, 40),
        'trestbps': np.random.randint(100, 180, 40)
    })

    # 2. CELOWO psujemy ciśnienie trzem pacjentom, żeby algorytm miał co naprawiać
    data.loc[0:2, 'trestbps'] = np.nan

    # 3. Rozdzielamy dane na kompletne i te z brakami
    df_valid = data.dropna()
    df_missing = data[data['trestbps'].isnull()]

    print(f"Znaleziono {len(df_missing)} braki. Rysuję wykres...")

    # 4. Szukamy 2 najbliższych sąsiadów na podstawie wieku i cholesterolu
    X_valid = df_valid[['age', 'chol']].values
    y_valid = df_valid['trestbps'].values
    X_missing = df_missing[['age', 'chol']].values

    knn = NearestNeighbors(n_neighbors=2)
    knn.fit(X_valid)
    distances, indices = knn.kneighbors(X_missing)

    # 5. Rysujemy wykres
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor("#1e1e1e")

    # Rysujemy znanych pacjentów (limonkowi)
    ax.scatter(X_valid[:, 0], X_valid[:, 1], c=color_lime, alpha=0.5, label='Znani pacjenci', s=50)

    # Uzupełniamy i rysujemy braki (fioletowi)
    for i in range(len(X_missing)):
        n1_idx, n2_idx = indices[i][0], indices[i][1]

        # Współrzędne sąsiadów
        n1_coords = X_valid[n1_idx]
        n2_coords = X_valid[n2_idx]

        # Wyliczamy brakujące ciśnienie (średnia z 2 sąsiadów)
        calculated_val = (y_valid[n1_idx] + y_valid[n2_idx]) / 2

        # Rysujemy brakujący punkt
        ax.scatter(X_missing[i, 0], X_missing[i, 1], c=color_violet, marker='X', s=150,
                   label='Uzupełniany brak' if i == 0 else "")

        # Rysujemy linie łączące go z sąsiadami
        ax.plot([X_missing[i, 0], n1_coords[0]], [X_missing[i, 1], n1_coords[1]], color='white', linestyle='--')
        ax.plot([X_missing[i, 0], n2_coords[0]], [X_missing[i, 1], n2_coords[1]], color='white', linestyle='--')

        # Wartość tekstowa nad punktem
        ax.text(X_missing[i, 0], X_missing[i, 1] + 3, f"{calculated_val:.1f}",
                color=color_violet, fontweight='bold', fontsize=11, ha='center')

    # Stylizacja
    ax.set_title("Uzupełnianie braków na podstawie najbliższych pacjentów", color=color_lime, fontsize=14,
                 fontweight='bold')
    ax.set_xlabel("Wiek", color=TEXT_COL)
    ax.set_ylabel("Cholesterol", color=TEXT_COL)
    ax.tick_params(colors=TEXT_COL)
    ax.legend(facecolor="#1e1e1e", edgecolor="#333333", labelcolor="white")

    plt.tight_layout()
    plt.savefig("")
    plt.show()





    # Wywołanie funkcji na koniec skryptu
    # Sposób użycia dla drugiego zbioru:
    # data2_przed = pd.read_csv('drugi_zbior.csv')
    # data2_po = data2_przed.copy()
    # ... [tutaj Twój algorytm wypełniania braków dla data2_po] ...
    # rysuj_tabele_brakow(data2_przed, data2_po, "Zbiór Walidacyjny")
#TODO
#sprawdzenie poprawnych wartosci korelacji
#wykresy podsumowujacy porownanie modeli ['Accuracy\n(Dokładność)', 'Precision\n(Precyzja)', 'Recall\n(Czułość)', 'F1-Score\n(F1)']

#Analiza porównawcza i wnioski końcowe:Zestawienie wyników wszystkich wdrożonych modeli w ujednoliconym,środowisku testowym oraz sporządzenie raportu końcowego podsumowującego,
#który algorytm najlepiej sprawdza się w wybranym medycznym zadaniu klasyfikacyjnym

# # --- 1. WYKRES: GŁÓWNE MIARY JAKOŚCI ---
# acc = accuracy_score(y_test, y_pred)
# prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
#
# metrics_names = ['Accuracy\n(Dokładność)', 'Precision\n(Precyzja)', 'Recall\n(Czułość)', 'F1-Score\n(F1)']
# metrics_values = [acc, prec, rec, f1]
#
# plt.figure(figsize=(10, 6))
# colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
# bars = plt.bar(metrics_names, metrics_values, color=colors, edgecolor='black')
#
# plt.title("Ocena jakości modelu - Drzewo Decyzyjne", fontsize=14, pad=15)
# plt.ylabel("Wartość (0.0 - 1.0)")
# plt.ylim(0, 1.1)
#
# for bar in bars:
#     yval = bar.get_height()
#     plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.3f}',
#              ha='center', va='bottom', fontweight='bold', fontsize=11)
# plt.tight_layout()
# plt.show()
#
# # --- 2. WYKRES: MACIERZ POMYŁEK ---
# cm = confusion_matrix(y_test, y_pred)
# fig, ax = plt.subplots(figsize=(8, 7))
# # model.classes_ zadziała, jeśli 'model' został wcześniej wytrenowany
# disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
# disp.plot(cmap='Blues', ax=ax, colorbar=False, values_format='d')
#
# plt.title("Macierz pomyłek - Drzewo Decyzyjne", fontsize=14, pad=15)
# plt.xlabel("Przewidziana kategoria", fontsize=12)
# plt.ylabel("Rzeczywista kategoria", fontsize=12)
# plt.grid(False)
# plt.show()
#

#
# # Obsługa przypadku binarnego i wieloklasowego
# if n_classes == 1:
#     fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
#     roc_auc = auc(fpr, tpr)
#     plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {roc_auc:.2f})')
# else:
#     for i in range(n_classes):
#         fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
#         roc_auc = auc(fpr, tpr)
#         plt.plot(fpr, tpr, lw=2, label=f'Klasa {classes[i]} (AUC = {roc_auc:.2f})')
#
# plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Losowo (AUC = 0.50)')
# plt.xlim([0.0, 1.0])
# plt.ylim([0.0, 1.05])
# plt.xlabel('False Positive Rate (1 - Specyficzność)')
# plt.ylabel('True Positive Rate (Czułość)')
# plt.title('Krzywe ROC dla klastrów chorób', fontsize=14)
# plt.legend(loc="lower right")
# plt.show()