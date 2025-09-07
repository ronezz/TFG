import pandas as pd
import numpy as np
import seaborn as sns    
import matplotlib.pyplot as plt

def encontrar_correlaciones_altas(archivo_csv, umbral=0.9, graficar=False):
    try:
        dt = pd.read_csv(archivo_csv)
        
        if 'label' in dt.columns:
            dt = dt.drop(['label'], axis=1)

        correlation_matrix = dt.corr()

        high_corr_pairs = (
            correlation_matrix
            .where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))  
            .stack()
            .reset_index()
        )
        high_corr_pairs.columns = ['Feature1', 'Feature2', 'Correlation']

        high_corr_pairs = high_corr_pairs[high_corr_pairs['Correlation'] >= umbral]
        if graficar:
            plt.figure(figsize=(10, 8))
            sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
            plt.title("Matriz de Correlación")
            plt.show()

        return high_corr_pairs

    except FileNotFoundError:
        print(f"Error: Non se atopou o arquivo'{archivo_csv}'.")
        return None
    except Exception as e:
        print(f"Error inesperado: {e}")
        return None

pares_correlacionados = encontrar_correlaciones_altas('dt_pre_matrix.csv', umbral=0.9, graficar=True)
print(pares_correlacionados)
