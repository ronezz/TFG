import pandas as pd
import numpy as np
from sklearn.feature_selection import RFECV
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

from Anexos.remove_columns import remove_columns

# Establemento da semilla
np_random_seed = 2
np.random.seed(2)

# Carga e filtrado dos datasets
normalDt = pd.read_csv("normalDt/normalDt.csv")
columns_to_remove_normal = remove_columns(normalDt, 0.9)
normalDt['label'] = 0
print("Número de row de normal data:", len(normalDt))

anomalyDt = pd.read_csv("anomalyDt/anomalyDt.csv")
columns_to_remove_anomaly = remove_columns(anomalyDt, 0.9)
anomalyDt['label'] = 1
print("Número de row de metasploit:", len(anomalyDt))

columns_to_remove = columns_to_remove_normal | columns_to_remove_anomaly
print(columns_to_remove)
print("Número de columnas a eliminar:", len(columns_to_remove))

# Concatenación dos datasets
dt = pd.concat([normalDt, anomalyDt], axis=0, ignore_index=True)
dt_new = dt.drop(columns_to_remove, axis=1)
print("Número de filas fusionadas:", len(dt))

# Limpeza de columnas irrelevantes
dt_new = dt_new.drop(['Flow ID', 'Src IP', 'Dst IP', 'Timestamp'], axis=1)

dt_new = dt_new[dt_new['Flow Duration'] >= 0]


print("Atributos a entrenar: ", set(dt_new.columns))



variable1 = ['Flow Duration', 'Flow Byts/s', 'Flow Pkts/s', 'Flow IAT Mean', 
            'Flow IAT Min', 'Flow IAT Max', 'Flow IAT Std','TotLen Fwd Pkts', 'TotLen Bwd Pkts', 
            'Tot Fwd Pkts', 'Tot Bwd Pkts']

variable2 = ['Fwd Pkt Len Mean', 'Fwd Pkt Len Max', 'Fwd Pkt Len Std', 
            'Bwd Pkt Len Mean', 'Bwd Pkt Len Std', 'Bwd Pkt Len Max', 
            'Pkt Len Std', 'Pkt Len Mean', 'Pkt Len Max', 'Pkt Size Avg', 
            'Pkt Len Var']

variable3 = ['SYN Flag Cnt', 'FIN Flag Cnt', 'PSH Flag Cnt', 'ACK Flag Cnt', 
            'Protocol', 'Dst Port', 'Src Port', 'Down/Up Ratio']

variable4 = ['Init Fwd Win Byts', 'Init Bwd Win Byts', 'Fwd Seg Size Avg', 
            'Fwd Seg Size Min', 'Bwd Seg Size Avg', 
            'Fwd IAT Mean', 'Fwd IAT Min', 'Fwd IAT Max', 'Fwd IAT Std', 
            'Fwd Act Data Pkts', 'Subflow Fwd Byts', 'Subflow Bwd Byts']


# Isolation Forest
model = IsolationForest(n_estimators=50, max_samples='auto', contamination=0.01, max_features=8, random_state=1)

# Aplicación de Isolation Forest por grupos
for group in [variable1, variable2, variable3, variable4]:
    model.fit(dt_new[group])
    dt_new['anomaly'] = model.predict(dt_new[group])
    dt_new = dt_new[dt_new['anomaly'] == 1]  
    dt_new = dt_new.drop(['anomaly'], axis=1) 


#dt_new.to_csv(r"dt-pre-matrix.csv", encoding='utf-8', index=False)

# Matriz de Correlación

# Flow Duration -> Duración total do fluxo
# ------ Flow Duration - 0.99 -> Redundante con Bwd IAT Tot, que representa o tiempo total entre paquetes de resposta
dt_new = dt_new.drop(['Flow Duration'], axis=1)

# Fwd Header Len -> Lonxitude total dos encabezados dos paquetes de reenvío
# ------ Fwd Header Len - 0.99 -> Redundante con Tot Fwd Pkts, xa que contén a cantidade total de paquetes reenviados
dt_new = dt_new.drop(['Fwd Header Len'], axis=1)

# Bwd Header Len -> Lonxitude total dos encabezados dos paquetes de resposta
# ------ Bwd Header Len - 0.98 -> Redundante con Tot Bwd Pkts, xa que mide o total de paquetes de resposta
dt_new = dt_new.drop(['Bwd Header Len'], axis=1)

# Fwd Act Data Pkts -> Número de paquetes de datos activos enviados en dirección forward
# ------ Fwd Act Data Pkts - 0.99 -> Redundante con TotLen Fwd Pkts, que representa o tamaño total dos paquetes reenviados
dt_new = dt_new.drop(['Fwd Act Data Pkts'], axis=1)

# Fwd Seg Size Avg -> Tamaño promedio dos segmentos reenviados
# ------ Fwd Seg Size Avg - 1.00 -> Redundante con Fwd Pkt Len Mean, xa que mide o tamaño promedio dos paquetes reenviados
dt_new = dt_new.drop(['Fwd Seg Size Avg'], axis=1)

# Bwd Seg Size Avg -> Tamaño promedio dos segmentos de resposta
# ------ Bwd Seg Size Avg - 1.00 -> Redundante con Bwd Pkt Len Mean, que mide o tamaño promedio dos paquetes de resposta
dt_new = dt_new.drop(['Bwd Seg Size Avg'], axis=1)

# Flow Pkts/s -> Número de paquetes por segundo no fluxo
# ------ Flow Pkts/s - 0.99 -> Redundante con Fwd Pkts/s e Bwd Pkts/s, que separan a velocidade de envío e recepción
dt_new = dt_new.drop(['Flow Pkts/s'], axis=1)

# Flow IAT Max -> Maior tempo entre paquetes no fluxo
# ------ Flow IAT Max - 0.99 -> Redundante con Fwd IAT Max e Bwd IAT Max, que desglosan os tiempos de inactividade por dirección
dt_new = dt_new.drop(['Flow IAT Max'], axis=1)

# Fwd IAT Tot -> Tempo total entre paquetes en dirección forward
# ------ Fwd IAT Tot - 0.99 -> Redundante con Fwd IAT Max e Bwd IAT Tot, que ofrecen unha mellor distribución do tempo
dt_new = dt_new.drop(['Fwd IAT Tot'], axis=1)

# Idle Mean -> Tempo medio de inactividade na conexión
# ------ Idle Mean - 0.99 -> Redundante con Idle Max e Idle Min, que ofrecen valores más representativos da inactividad
dt_new = dt_new.drop(['Idle Mean'], axis=1)

# Pkt Size Avg -> Tamaño medio de los paquetes
# ------ Pkt Size Avg - 0.99 -> Redundante con Pkt Len Mean, que xa mide o tamaño promedio dos paquetes de maneira estándar
dt_new = dt_new.drop(['Pkt Size Avg'], axis=1)

# Reemplazar inf e -inf por NaN e eliminar filas con NaN
dt_post_rf = dt_new.replace([np.inf, -np.inf], np.nan)

dt_post_rf = dt_post_rf.dropna()  # Eliminar filas con NaN



target = dt_post_rf['label']  
X = dt_post_rf.drop('label', axis=1)

# RFECV 
rfecv = RFECV(
    estimator=RandomForestClassifier(random_state=0),
    step=1, 
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=3), 
    scoring='accuracy', 
    verbose=4, 
    min_features_to_select=13  
)

rfecv.fit(X, target)

selected_columns = X.columns[rfecv.support_].tolist()

if len(selected_columns) > 13:
    selected_columns = selected_columns[:13]

selected_columns.append('label') 

print("Columnas seleccionadas por RFECV:", selected_columns)

dt_post_matrix = dt_post_rf[selected_columns]

dt_post_matrix.reset_index(inplace=True, drop=True)

dt_post_matrix.to_csv(r"Output/resultado.csv", encoding='utf-8', index=False)
print("Gárdase o dataset final")