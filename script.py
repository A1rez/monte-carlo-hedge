# Bibliotecas
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# Leitura da base de dados
caminho = your_path
BaseCompleta = pd.read_excel(caminho)

# Preparando a base
base['Mês'] = base['Data'].dt.to_period('M')
base = base.groupby('Mês', as_index = False).agg({'Chumbo':'mean'})
base.head()

# Parâmetros
n_sim = 20000         # número de simulações
horizonte = 3         # 3 meses
ratio = 0.8           # relação hedge: spot
size = 1.0            # toneladas por contrato
expo = 100.0          # exposição spot

# Estimar Retornos
prices = base.set_index("Mês")
rets = np.log(prices).diff().dropna()
mu_m = rets.mean().item()
sigma_m = rets.std(ddof=1).item()

print(f"Drift mensal (μ): {mu_m:.4f}")
print(f"Volatilidade mensal (σ): {sigma_m:.4f}")

# GBM
s0 = prices.iloc[-1]
n_steps = horizonte
eps = np.random.normal(0, 1, size = (n_sim, n_steps)) #cria uma matriz de números aleatórios — cada linha é uma simulação e cada coluna é um mês
paths = np.zeros((n_sim, n_steps+1))
paths[:,0] = s0
for t in range(1, n_steps + 1):
    paths[:, t] = paths[:, t - 1] * np.exp((mu_m - 0.5 * sigma_m**2) + sigma_m * eps[:, t - 1])
# preço no horizonte final
S_T = paths[:,-1]

# Calculo P&l
S0 = s0
s0 = s0.iloc[0]
pnl_unhedged = (S_T - s0) * expo
n_contracts = (expo / size) * ratio
pnl_hedge = pnl_unhedged + (s0 - S_T) * n_contracts #ganho/perda do contrato futuro que o preço do futuro foi fixado em S0

#Métricas

def metrics(pnl):
    return{
        "mean": pnl.mean(),
        "std": pnl.std(),
        "VaR_95": -np.percentile(pnl, 5),
        "CVaR_95": -pnl[pnl <= np.percentile(pnl, 5)].mean(),
        "min": pnl.min(),
        "max": pnl.max(),
    }

print("\n📊 Métricas (sem hedge):")
print(metrics(pnl_unhedged))
print("\n📊 Métricas (com hedge):")
print(metrics(pnl_hedge))

#Visualização
plt.figure(figsize=(10, 5))
plt.hist(S_T, bins=60)
plt.title("Distribuição simulada do preço do chumbo (LME) em 3 meses")
plt.xlabel("Preço (USD/ton)")
plt.ylabel("Frequência")
plt.show()

plt.figure(figsize=(10, 5))
plt.hist(pnl_unhedged, bins=60, alpha=0.6, label="Sem Hedge")
plt.hist(pnl_hedge, bins=60, alpha=0.6, label="Com Hedge")
plt.legend()
plt.title("Distribuição do P&L - Sem e Com Hedge (3 meses)")
plt.show()
