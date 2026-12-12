# Métodos de ML para detecção de fraude: um teste simples

Experimento reproduzível com **dados sintéticos** para verificar, na prática, quatro afirmações comuns sobre detecção de fraude.

> Os dados são gerados no próprio script. Os números mostram o comportamento dos métodos neste cenário artificial, **não** o desempenho em dados reais de nenhuma empresa.

## Como rodar

```bash
pip install -r requirements.txt
python fraud_experiment.py   # uma execução, com detalhes
python run_seeds.py          # 5 sementes, com médias (usado nos resultados abaixo; gera results_all_seeds.json)
```

Leva cerca de 1,5 minuto.

## Os dados

300 mil transações ao longo de 12 meses, com cerca de 0,5% de fraude. Seis variáveis: valor, hora, transações na última hora, dispositivo novo, distância de casa e idade da conta.

A fraude segue três padrões de interação, e **o padrão muda no tempo**:

| Padrão | Quando ocorre |
|---|---|
| Dispositivo novo + valor alto | só nos meses 0 a 6 |
| Madrugada + rajada de transações | só nos meses 6 a 12 |
| Longe de casa + conta nova | o ano todo |

Nenhuma variável sozinha identifica a fraude, só as combinações. O treino usa os meses 0 a 8 e o teste usa os meses 8 a 12.

## Resultados (média de 5 sementes)

### 1. A acurácia engana
Um "modelo" que responde sempre "não é fraude" tem **99,63% de acurácia** e **0% de recall**: não pega nenhuma fraude.

### 2. Comparação de métodos (split temporal)

| Modelo | ROC-AUC | PR-AUC | Recall no 1% mais suspeito |
|---|---|---|---|
| LightGBM (boosting) | **0,909** | **0,032** | 0,038 |
| Isolation Forest (sem rótulo) | 0,801 | 0,013 | 0,058 |
| Regressão logística | 0,774 | 0,010 | 0,063 |

- O boosting ordena melhor no geral (ROC-AUC e PR-AUC mais altas).
- O resultado não é uniforme: no recall do 1% mais suspeito, a regressão logística e o Isolation Forest ficaram à frente.
- O Isolation Forest **não usa rótulo** e mesmo assim ficou próximo da logística.
- Todos os PR-AUC são baixos. Uma causa provável é que o padrão dominante no período de teste aparece no treino só nos meses 6 a 8, mas isso não foi testado isoladamente.

### 3. Validação aleatória infla o resultado
Mesmo modelo (LightGBM), mesmos dados:

| Validação | PR-AUC |
|---|---|
| Aleatória | 0,090 ± 0,007 |
| No tempo | 0,032 ± 0,002 |

A validação aleatória mostrou um desempenho cerca de **2,8 vezes maior**, porque o modelo "vê" o futuro durante o treino.

### 4. O ponto de corte deve vir do custo
Custo: fraude não detectada custa o valor da transação, e cada alerta falso custa R$ 5 de atrito. O corte é escolhido numa validação separada e aplicado no teste.

**Sem drift (split aleatório):**

| Estratégia | Custo médio no teste |
|---|---|
| Sem modelo | 88.603 |
| Corte padrão 0,5 | 87.329 |
| Corte escolhido por custo | **32.956** (cerca de 63% menor) |

Os cortes escolhidos ficaram entre 0,003 e 0,010, muito abaixo de 0,5.

**Com drift (split temporal):** o modelo quase não reduz o custo (34.468 sem modelo, 34.268 com corte 0,5, 34.274 com corte por custo). Aqui o corte quase não ajuda, porque o modelo mal reduz o custo.

## Limitações

- Os dados são sintéticos e simples. Fraude real é mais bagunçada e tem rótulos atrasados e ruidosos.
- Os resultados dependem dos parâmetros do gerador. Mudar os padrões pode mudar a comparação entre modelos.
- O item 4 mostra o efeito do corte só no cenário sem drift. Com drift forte, o problema principal é o modelo envelhecer, e isso se resolve com monitoramento e retreino.
- Este teste **não cobre** grafos nem comportamento em janelas de tempo detalhadas. Essas afirmações do post não são comprovadas aqui.
- Não há ajuste fino de hiperparâmetros. Os modelos usam configurações razoáveis, sem busca.

## Arquivos

- `fraud_experiment.py`: gera os dados, treina os modelos e calcula as métricas.
- `run_seeds.py`: repete com 5 sementes e agrega.
