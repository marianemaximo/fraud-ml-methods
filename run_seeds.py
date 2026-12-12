"""Roda o experimento com várias sementes e agrega média e desvio. Uso: python run_seeds.py"""
import io, json, contextlib
import numpy as np, pandas as pd
import fraud_experiment as fe

SEEDS = [1, 2, 3, 4, 5]
runs = []
for s in SEEDS:
    fe.SEED = s
    fe.rng = np.random.default_rng(s)
    with contextlib.redirect_stdout(io.StringIO()):
        fe.main()
    runs.append(json.load(open("results.json", encoding="utf-8")))

rows = []
for i, nome in enumerate([r["modelo"] for r in runs[0]["comparacao_split_temporal"]]):
    for m in ["roc_auc", "pr_auc", "recall_top1pct"]:
        v = [r["comparacao_split_temporal"][i][m] for r in runs]
        rows.append((nome, m, np.mean(v), np.std(v)))
df = pd.DataFrame(rows, columns=["modelo", "metrica", "media", "desvio"])
tab = df.pivot(index="modelo", columns="metrica", values="media").round(3)
print(f"Média de {len(SEEDS)} sementes (split temporal)\n", tab.to_string(), "\n")

acc = np.mean([r["acuracia_modelo_que_nunca_acha_fraude"] for r in runs])
print(f"[1] Acurácia de quem nunca detecta fraude: {acc:.2%} (recall 0%)")

pa = [r["lightgbm_pr_auc_split_aleatorio"] for r in runs]
pt = [r["lightgbm_pr_auc_split_temporal"] for r in runs]
print(f"[3] LightGBM PR-AUC: aleatório {np.mean(pa):.3f} ± {np.std(pa):.3f} | temporal {np.mean(pt):.3f} ± {np.std(pt):.3f}")

c0 = [r["custo_teste"]["sem_modelo"] for r in runs]
c5 = [r["custo_teste"]["corte_0_5"] for r in runs]
cb = [r["custo_teste"]["corte_otimizado"] for r in runs]
print(f"[4] Custo médio no teste: sem modelo {np.mean(c0):,.0f} | corte 0,5 {np.mean(c5):,.0f} | corte por custo {np.mean(cb):,.0f}")
print("    custo por semente (sem modelo / 0,5 / otimizado):")
for s, a, b, c in zip(SEEDS, c0, c5, cb):
    print(f"      semente {s}: {a:,} / {b:,} / {c:,}")
json.dump(dict(seeds=SEEDS, runs=runs), open("results_all_seeds.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("\n[4b] Cenário SEM drift (split aleatório), custo médio no teste:")
k=lambda n:[x["custo_teste_aleatorio"][n] for x in runs]
print(f"      sem modelo {np.mean(k('sem_modelo')):,.0f} | corte 0,5 {np.mean(k('corte_0_5')):,.0f} | corte por custo {np.mean(k('corte_otimizado')):,.0f}")
print("      corte escolhido por semente:", k('corte_escolhido'))
for s_,a,b,c in zip(SEEDS,k('sem_modelo'),k('corte_0_5'),k('corte_otimizado')):
    print(f"      semente {s_}: {a:,} / {b:,} / {c:,}")
