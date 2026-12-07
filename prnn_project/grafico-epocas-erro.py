import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

def plot_comparativo_convergencia(
    pasta_dados: str, 
    tipo_treino: str, 
    lista_n_pts: list, 
    decoder: str, 
    seeds: list,
    ignorar_iniciais: int = 100,
    plotar_treino: bool = True,
    plotar_bandas: bool = True
):
    """
    Plota a convergência agregada para múltiplas configurações de pontos materiais.
    Permite recortar épocas iniciais e alternar a exibição de treino e bandas de dispersão 
    para evitar poluição visual.
    """
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 12
    })
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Gera um gradiente de cores distinto para cada configuração de pontos
    cores = cm.tab10(np.linspace(0, 1, max(10, len(lista_n_pts))))

    for idx_cor, n_pts in enumerate(lista_n_pts):
        train_losses_list = []
        val_losses_list = []
        
        for seed in seeds:
            padrao = os.path.join(pasta_dados, f"{tipo_treino}-history_pts{n_pts}_{decoder}_seed{seed}*")
            arquivos = glob.glob(padrao)
            
            if not arquivos:
                continue
                
            arquivo = arquivos[0]
            try:
                dados = np.loadtxt(arquivo, delimiter=',', comments='#')
                train_losses_list.append(dados[:, 0])
                val_losses_list.append(dados[:, 1])
            except Exception as e:
                print(f"[Erro] Falha ao ler {arquivo}: {e}")

        if not train_losses_list:
            print(f"Nenhum dado válido para Pts: {n_pts}.")
            continue

        # Alinhamento de arrays para lidar com early stopping
        max_epochs = max(len(t) for t in train_losses_list)
        
        train_padded = np.full((len(train_losses_list), max_epochs), np.nan)
        val_padded = np.full((len(val_losses_list), max_epochs), np.nan)
        
        for i, (t_loss, v_loss) in enumerate(zip(train_losses_list, val_losses_list)):
            train_padded[i, :len(t_loss)] = t_loss
            val_padded[i, :len(v_loss)] = v_loss

        # Aplica o recorte das iterações iniciais
        if ignorar_iniciais >= max_epochs:
            print(f"[Aviso] 'ignorar_iniciais' ({ignorar_iniciais}) >= total de épocas ({max_epochs}) para Pts={n_pts}. Ignorando o recorte.")
            corte = 0
        else:
            corte = ignorar_iniciais

        train_cortado = train_padded[:, corte:]
        val_cortado = val_padded[:, corte:]
        epochs = np.arange(corte + 1, max_epochs + 1)

        # Cálculo de Média e Desvio Padrão
        mean_train = np.nanmean(train_cortado, axis=0)
        std_train = np.nanstd(train_cortado, axis=0)
        
        mean_val = np.nanmean(val_cortado, axis=0)
        std_val = np.nanstd(val_cortado, axis=0)

        cor_base = cores[idx_cor]

        # Plot Validação (Sempre plotado como referência principal)
        ax.plot(epochs, mean_val, color=cor_base, linewidth=2.5, 
                label=f'Validação ({n_pts} pts)')
        
        if plotar_bandas:
            ax.fill_between(
                epochs, 
                np.clip(mean_val - std_val, a_min=1e-12, a_max=None), 
                mean_val + std_val, 
                color=cor_base, alpha=0.15
            )

        # Plot Treino (Opcional)
        if plotar_treino:
            ax.plot(epochs, mean_train, color=cor_base, linewidth=1.5, linestyle=':', 
                    label=f'Treino ({n_pts} pts)', alpha=0.8)
            if plotar_bandas:
                ax.fill_between(
                    epochs, 
                    np.clip(mean_train - std_train, a_min=1e-12, a_max=None), 
                    mean_train + std_train, 
                    color=cor_base, alpha=0.08
                )

    # Formatação do Gráfico
    ax.set_yscale('log')
    ax.set_xlabel('Época')
    ax.set_ylabel(r'Loss (MSE) [MPa$^2$]')
    
    texto_recorte = f" (A partir da época {ignorar_iniciais})" if ignorar_iniciais > 0 else ""
    ax.set_title(f'Convergência - {tipo_treino} | Decoder: {decoder}{texto_recorte}')
    
    ax.grid(True, which="both", ls="--", alpha=0.5)
    
    # Move a legenda para fora se houver muitas curvas
    if len(lista_n_pts) > 2:
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=True, edgecolor='black')
        plt.subplots_adjust(right=0.75) # Abre espaço para a legenda
    else:
        ax.legend(loc='upper right', frameon=True, edgecolor='black')

    plt.tight_layout()
    
    nome_figura = f"convergencia_{tipo_treino}_decoder_{decoder}_comparativo.png"
    plt.savefig(nome_figura, dpi=300)
    print(f"Gráfico salvo como: {nome_figura}")
    plt.show()

# ==========================================
# Execução
# ==========================================
if __name__ == "__main__":
    pasta = "benchmark_points"
    decoder_type=["dense", "sparse_normalized", "point", "consistent"]
    plot_comparativo_convergencia(
        pasta_dados=pasta,
        tipo_treino="GP",
        lista_n_pts=[n+1 for n in range(1, 10, 2)],            # Adicione quantos pontos quiser comparar
        decoder=decoder_type[3],
        seeds=[1, 7, 12, 24, 30, 42, 51, 68, 77, 100],
        ignorar_iniciais=30,             # Corta as 100 primeiras épocas ruidosas
        plotar_treino=True,              # Desativa a curva pontilhada de treino para limpar o gráfico
        plotar_bandas=True                # Mantém a sombra de desvio padrão
    )