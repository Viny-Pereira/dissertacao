import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 15,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14
})

# Paleta da dissertação (alto contraste + marcadores distintos)
ESTILOS_DECODERS = {
    "consistent":        {"color": "#0077BB", "marker": "o", "label": "Consistent"},
    "dense":             {"color": "#CC3311", "marker": "^", "label": "Dense"},
    "sparse":            {"color": "#009988", "marker": "v", "label": "Sparse"},
    "sparse_normalized": {"color": "#009988", "marker": "v", "label": "Sparse norm."},
    "point":             {"color": "#AA3377", "marker": "D", "label": "Point"},
}


def imprimir_relatorio_auditoria(auditoria: dict, decoders: list[str], lista_n_pts: list[int], seeds: list[int]):
    total_esperado = len(decoders) * len(lista_n_pts) * len(seeds)
    total_carregado = sum(len(auditoria[d][n]["ok"]) for d in decoders for n in lista_n_pts)

    print("\n" + "=" * 76)
    print(f"AUDITORIA DE ARQUIVOS ({total_carregado}/{total_esperado} treinos válidos)")
    print("=" * 76)

    tudo_ok = True
    for dec in decoders:
        pts_ausentes, pts_incompletos, erros_leitura = [], [], []
        for n_pts in lista_n_pts:
            info = auditoria[dec][n_pts]
            if len(info["ok"]) == 0:
                pts_ausentes.append(n_pts)
                tudo_ok = False
            elif len(info["ok"]) < len(seeds):
                pts_incompletos.append((n_pts, info["faltando"]))
                tudo_ok = False
            if info["corrompidos"]:
                erros_leitura.extend(info["corrompidos"])
                tudo_ok = False

        if not pts_ausentes and not pts_incompletos and not erros_leitura:
            print(f"[OK] '{dec}': 100% completo ({len(lista_n_pts)} configs x {len(seeds)} seeds).")
        else:
            print(f"[!] '{dec}':")
            if pts_ausentes:
                print(f"    -> Pontos AUSENTES: {pts_ausentes}")
            for n_pts, faltantes in pts_incompletos:
                print(f"    -> Pts = {n_pts:2d}: faltam {len(faltantes)}/{len(seeds)} seeds -> {faltantes}")
            if erros_leitura:
                print(f"    -> Falhas de leitura: {erros_leitura}")

    if tudo_ok:
        print("-" * 76)
        print("SUCESSO: Todos os pontos e seeds foram processados sem falhas!")
    print("=" * 76 + "\n")


def analisar_erro_rede(
    pasta_dados: str,
    tipo_treino: str,
    lista_n_pts: list[int],
    decoders: list[str],
    seeds: list[int],
    metrica_erro: str = "rmse",
    usar_melhor_epoca: bool = True,
    escala_log: bool = False,
    metrica_central: str = "median",
    tensao_ref_mpa: float | None = None,
    nome_saida: str | None = None,
    salvar_csv: str | None = None
):
    tipo_err = metrica_erro.strip().lower()
    if tipo_err not in ("rmse", "mse"):
        raise ValueError("Parâmetro 'metrica_erro' deve ser 'rmse' ou 'mse'.")

    if nome_saida is None:
        nome_saida = f"{tipo_err}_rede_por_pontos.png"
    if salvar_csv is None:
        salvar_csv = f"tabela_{tipo_err}_rede.csv"

    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    auditoria = {
        dec: {n: {"ok": [], "faltando": [], "corrompidos": []} for n in lista_n_pts}
        for dec in decoders
    }
    registros_tabela = []

    n_dec = len(decoders)
    if n_dec > 1:
        espaco_min = min(np.diff(sorted(lista_n_pts))) if len(lista_n_pts) > 1 else 1.0
        offsets = np.linspace(-0.20 * espaco_min, 0.20 * espaco_min, n_dec)
    else:
        offsets = [0.0]

    for idx_dec, dec in enumerate(decoders):
        estilo = ESTILOS_DECODERS.get(dec.lower(), {"color": f"C{idx_dec}", "marker": "o", "label": dec})
        cor, marcador, rotulo = estilo["color"], estilo["marker"], estilo["label"]
        dx = offsets[idx_dec]

        x_validos, y_central = [], []

        for n_pts in lista_n_pts:
            valores_seeds = []
            seeds_validas = []

            for seed in seeds:
                padrao = os.path.join(pasta_dados, f"{tipo_treino}-history_pts{n_pts}_{dec}_seed{seed}*")
                arquivos = glob.glob(padrao)
                if not arquivos:
                    auditoria[dec][n_pts]["faltando"].append(seed)
                    continue

                try:
                    dados = np.loadtxt(arquivos[0], delimiter=',', comments='#')
                    if dados.size == 0:
                        raise ValueError("Arquivo vazio")
                    if dados.ndim == 1:
                        dados = dados.reshape(1, -1)

                    val_mse = dados[:, 1]
                    if np.all(np.isnan(val_mse)):
                        raise ValueError("Coluna de validação só contém NaNs")

                    mse_escolhido = np.nanmin(val_mse) if usar_melhor_epoca else val_mse[-1]
                    if np.isnan(mse_escolhido) or mse_escolhido < 0:
                        raise ValueError(f"MSE inválido ({mse_escolhido})")

                    if tipo_err == "rmse":
                        valor = np.sqrt(mse_escolhido)
                        if tensao_ref_mpa:
                            valor = (valor / tensao_ref_mpa) * 100.0
                    else:
                        valor = mse_escolhido

                    valores_seeds.append(valor)
                    seeds_validas.append(seed)
                    auditoria[dec][n_pts]["ok"].append(seed)

                except Exception as e:
                    auditoria[dec][n_pts]["faltando"].append(seed)
                    auditoria[dec][n_pts]["corrompidos"].append(f"pts{n_pts}_seed{seed} ({e})")

            if not valores_seeds:
                continue

            arr = np.array(valores_seeds)
            best_idx = int(np.argmin(arr))
            col_prefix = tipo_err.upper()

            registros_tabela.append({
                "Arquitetura": rotulo,
                "Pts": n_pts,
                "N_Seeds": len(arr),
                f"{col_prefix}_Medio": np.mean(arr),
                f"{col_prefix}_Std": np.std(arr),
                f"{col_prefix}_Mediana": np.median(arr),
                f"Melhor_{col_prefix}": arr[best_idx],
                "Melhor_Seed": seeds_validas[best_idx],
            })

            # Pontos individuais das seeds mantêm o leve deslocamento lateral (n_pts + dx)
            x_scatter = n_pts + dx
            ax.scatter(
                np.full_like(arr, x_scatter, dtype=float),
                arr,
                color=cor,
                marker=marcador,
                edgecolors="white",
                linewidths=0.5,
                s=26,
                alpha=0.75,
                zorder=3
            )

            # Marcador principal (média ou mediana) fica rigorosamente alinhado em n_pts
            val_centro = np.median(arr) if metrica_central == "median" else np.mean(arr)
            x_validos.append(n_pts)
            y_central.append(val_centro)

        if x_validos:
            ax.plot(
                x_validos,
                y_central,
                color=cor,
                linewidth=2.1,
                marker=marcador,
                markersize=8.5,
                markerfacecolor=cor,
                markeredgecolor="black",
                markeredgewidth=1.2,
                label=rotulo,
                zorder=5
            )

    imprimir_relatorio_auditoria(auditoria, decoders, lista_n_pts, seeds)

    if registros_tabela:
        df_res = pd.DataFrame(registros_tabela)
        unidade = "%" if (tipo_err == "rmse" and tensao_ref_mpa) else ("MPa" if tipo_err == "rmse" else "MPa²")
        print(f"RESUMO ESTATÍSTICO DO {tipo_err.upper()} DA REDE [{unidade}]:")
        print(df_res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print("-" * 76 + "\n")
        if salvar_csv:
            df_res.to_csv(salvar_csv, index=False, float_format="%.6f")
            print(f"[OK] Tabela salva em: {salvar_csv}")

    if escala_log:
        ax.set_yscale("log")
    else:
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))

    if tipo_err == "rmse":
        if tensao_ref_mpa:
            ax.set_ylabel(rf"Network Validation RMSE / $\sigma_{{\mathrm{{ref}}}}$ [%]", fontweight="bold")
        else:
            ax.set_ylabel(r"Network Validation RMSE [MPa]", fontweight="bold")
    else:
        ax.set_ylabel(r"Network Validation MSE [MPa$^2$]", fontweight="bold")

    ax.set_xlabel("Material layer size [fictitious mat. points]", fontweight="bold")
    ax.set_xticks(lista_n_pts)
    ax.set_xticklabels([str(n) for n in lista_n_pts])
    #ax.set_ylim([6,20])
    ax.grid(True, which="major", linestyle=":", color="#CCCCCC", linewidth=0.8, zorder=0)
    ax.grid(True, which="minor", linestyle=":", color="#EAEAEA", linewidth=0.5, zorder=0)
    ax.tick_params(which="both", direction="in", top=True, right=True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=min(4, len(decoders)),
        frameon=False,
        fontsize=15
    )

    plt.tight_layout()
    plt.savefig(nome_saida, dpi=300, bbox_inches="tight")
    print(f"[OK] Gráfico salvo como: {nome_saida}")
    plt.show()


# ==============================================================================
# EXECUÇÃO
# ==============================================================================
if __name__ == "__main__":
    pasta = "benchmark_points"
    configs_comuns = dict(
        pasta_dados=pasta,
        tipo_treino="GP",
        lista_n_pts=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        decoders=["consistent_normalized", "dense_normalized", "sparse_normalized", "point_normalized"],
        #decoders=["consistent"],
        seeds=[1, 7, 12, 24, 30, 42, 51, 68, 77, 100],
        usar_melhor_epoca=True,
        metrica_central="mean",
    )

    analisar_erro_rede(
        **configs_comuns,
        metrica_erro="rmse",
        escala_log=False
    )

    analisar_erro_rede(
        **configs_comuns,
        metrica_erro="mse",
        escala_log=True
    )