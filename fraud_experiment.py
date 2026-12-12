"""
Experimento simples: métodos de ML para detecção de fraude em dados sintéticos.

Objetivo: mostrar na prática quatro afirmações comuns sobre fraude.
  1. Acurácia engana quando a fraude é rara.
  2. Boosting, regressão logística e detecção de anomalias se comportam de formas diferentes.
  3. Validação aleatória e validação no tempo podem dar resultados diferentes.
  4. O ponto de corte deve ser escolhido pelo custo dos erros, não por 0,5.

Os dados são SINTÉTICOS (gerados aqui). Os números provam o comportamento dos métodos
nesse cenário artificial, não o desempenho em dados reais de nenhuma empresa.
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

SEED = 42
N = 300_000
rng = np.random.default_rng(SEED)


def make_data(n: int) -> pd.DataFrame:
    """Transações ao longo de 12 'meses'. O padrão de fraude muda no tempo (drift)."""
    t = np.sort(rng.uniform(0, 12, n))  # mês (0 a 12)
    amount = rng.lognormal(mean=4.0, sigma=1.0, size=n)
    hour = rng.integers(0, 24, n)
    tx_1h = rng.poisson(1.0, n)
    new_device = rng.binomial(1, 0.15, n)
    dist_home = rng.lognormal(1.5, 1.2, n)
    acct_age = rng.exponential(700, n)

    night = ((hour <= 5) | (hour >= 23)).astype(float)
    big = (amount > np.quantile(amount, 0.8)).astype(float)
    far = (dist_home > np.quantile(dist_home, 0.9)).astype(float)
    young = (acct_age < 60).astype(float)
    burst = (tx_1h >= 3).astype(float)

    late = (t >= 6).astype(float)  # a segunda metade do ano tem outro padrão dominante
    logit = (
        -8.0
        + 6.5 * new_device * big * (1 - late)          # padrão A (1º semestre)
        + 6.0 * night * burst * late                    # padrão B (2º semestre)
        + 5.0 * far * young                             # padrão C (o ano todo)
    )
    p = 1 / (1 + np.exp(-logit))
    fraud = rng.binomial(1, p)
    return pd.DataFrame(dict(
        t=t, amount=amount, hour=hour, tx_1h=tx_1h, new_device=new_device,
        dist_home=dist_home, acct_age=acct_age, fraud=fraud,
    ))


def recall_at_top(y, score, frac=0.01):
    """Recall se revisarmos só o 1% de transações mais suspeitas."""
    k = max(1, int(len(y) * frac))
    idx = np.argsort(-score)[:k]
    return y[idx].sum() / max(1, y.sum())


def fit_models(Xtr, ytr):
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    lr.fit(Xtr, ytr)
    gbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                             subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    gbm.fit(Xtr, ytr)
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=SEED)
    iso.fit(Xtr)  # NÃO usa o rótulo
    return lr, gbm, iso


def scores(models, X):
    lr, gbm, iso = models
    return {
        "Regressão logística": lr.predict_proba(X)[:, 1],
        "LightGBM (boosting)": gbm.predict_proba(X)[:, 1],
        "Isolation Forest (sem rótulo)": -iso.score_samples(X),
    }


def report(name, y, s):
    return dict(
        modelo=name,
        roc_auc=round(roc_auc_score(y, s), 3),
        pr_auc=round(average_precision_score(y, s), 3),
        recall_top1pct=round(recall_at_top(y, s, 0.01), 3),
    )


def main():
    df = make_data(N)
    feats = ["amount", "hour", "tx_1h", "new_device", "dist_home", "acct_age"]
    out = {"taxa_fraude": round(df.fraud.mean(), 5), "n": N}
    print(f"Transações: {N:,} | taxa de fraude: {df.fraud.mean():.3%}")

    # ---- Split temporal: treina nos 8 primeiros meses, testa nos 4 últimos
    tr = df[df.t < 8]
    te = df[df.t >= 8]
    Xtr, ytr, Xte, yte = tr[feats], tr.fraud.values, te[feats], te.fraud.values

    # 1) Armadilha da acurácia
    never = np.zeros_like(yte)
    out["acuracia_modelo_que_nunca_acha_fraude"] = round(accuracy_score(yte, never), 4)
    out["recall_modelo_que_nunca_acha_fraude"] = 0.0
    print(f"\n[1] 'Modelo' que diz sempre 'não é fraude': acurácia {out['acuracia_modelo_que_nunca_acha_fraude']:.2%}, recall 0%")

    # 2) Comparação de métodos (split temporal)
    models = fit_models(Xtr, ytr)
    sc = scores(models, Xte)
    rows = [report(k, yte, v) for k, v in sc.items()]
    out["comparacao_split_temporal"] = rows
    print("\n[2] Comparação de métodos (treino: meses 0-8, teste: meses 8-12)")
    print(pd.DataFrame(rows).to_string(index=False))

    # 3) Split aleatório vs temporal (mesmo modelo, mesmos dados)
    Xa, Xb, ya, yb = train_test_split(df[feats], df.fraud.values, test_size=0.33,
                                      random_state=SEED, stratify=df.fraud.values)
    gbm_rand = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                  subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    gbm_rand.fit(Xa, ya)
    pr_rand = average_precision_score(yb, gbm_rand.predict_proba(Xb)[:, 1])
    pr_time = rows[1]["pr_auc"]
    out["lightgbm_pr_auc_split_aleatorio"] = round(pr_rand, 3)
    out["lightgbm_pr_auc_split_temporal"] = pr_time
    print(f"\n[3] LightGBM, PR-AUC com split aleatório: {pr_rand:.3f} | com split temporal: {pr_time:.3f}")

    # 4) Ponto de corte pelo custo (FN = valor da transação fraudada; FP = R$ 5 de atrito)
    #    O corte é escolhido numa validação (últimos 20% do treino), e aplicado no teste.
    cut = int(len(tr) * 0.8)
    fit_df, val_df = tr.iloc[:cut], tr.iloc[cut:]
    g = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                           subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    g.fit(fit_df[feats], fit_df.fraud.values)
    FP_COST = 5.0

    def cost(y, p, amt, th):
        flag = p >= th
        fn = ((~flag) & (y == 1)) * amt
        fp = (flag & (y == 0)) * FP_COST
        return float(fn.sum() + fp.sum())

    pv = g.predict_proba(val_df[feats])[:, 1]
    grid = np.linspace(0.001, 0.9, 400)
    costs = [cost(val_df.fraud.values, pv, val_df.amount.values, th) for th in grid]
    th_best = float(grid[int(np.argmin(costs))])
    pt = g.predict_proba(te[feats])[:, 1]
    c_05 = cost(yte, pt, te.amount.values, 0.5)
    c_best = cost(yte, pt, te.amount.values, th_best)
    c_none = float((te.amount.values * yte).sum())  # sem modelo: perde todas as fraudes
    out["custo_teste"] = dict(sem_modelo=round(c_none), corte_0_5=round(c_05),
                               corte_otimizado=round(c_best), corte_escolhido=round(th_best, 3))
    print(f"\n[4] Custo no teste (menor é melhor): sem modelo {c_none:,.0f} | corte 0,5: {c_05:,.0f} | "
          f"corte por custo ({th_best:.3f}): {c_best:,.0f}")

    # 4b) Mesmo teste de custo, mas num cenário em que o modelo funciona (split aleatório, sem drift)
    ia, ib = train_test_split(np.arange(len(df)), test_size=0.33, random_state=SEED, stratify=df.fraud.values)
    ia_fit, ia_val = train_test_split(ia, test_size=0.2, random_state=SEED, stratify=df.fraud.values[ia])
    g2 = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                            subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    g2.fit(df.iloc[ia_fit][feats], df.fraud.values[ia_fit])
    v = df.iloc[ia_val]; w = df.iloc[ib]
    pv2 = g2.predict_proba(v[feats])[:, 1]
    costs2 = [cost(v.fraud.values, pv2, v.amount.values, th) for th in grid]
    th2 = float(grid[int(np.argmin(costs2))])
    pw = g2.predict_proba(w[feats])[:, 1]
    out["custo_teste_aleatorio"] = dict(
        sem_modelo=round(float((w.amount.values * w.fraud.values).sum())),
        corte_0_5=round(cost(w.fraud.values, pw, w.amount.values, 0.5)),
        corte_otimizado=round(cost(w.fraud.values, pw, w.amount.values, th2)),
        corte_escolhido=round(th2, 3))
    print(f"[4b] Cenário sem drift: {out['custo_teste_aleatorio']}")

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
